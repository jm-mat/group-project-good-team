"""Train the resource-reduced FallCNN for the Zybo Z7 FPGA.

The model keeps the same residual-CNN structure as the previous network but
uses fewer channels so that the HLS implementation can fit the Zybo Z7-20:

    32x32x1
    -> 32x32x8    stem
    -> 32x32x8    block1
    -> 16x16x8    max pool
    -> 8x8x16     block2
    -> 8x8x16     block3
    -> 4x4x32     block4
    -> 4x4x32     block5
    -> 1x1x32     global average pooling
    -> 16         dense layer
    -> 3 classes

Expected dataset structure:

    src/software/data_split/
        train/irrelevant/
        train/safe/
        train/unsafe/
        validation/irrelevant/
        validation/safe/
        validation/unsafe/
        test/irrelevant/
        test/safe/
        test/unsafe/

Run from src/software:

    python train_cnn_zybo.py

The saved checkpoint remains compatible with the existing preparation and
export workflow, but the HLS source and export dimensions must be updated to
match this smaller model before FPGA synthesis.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SOFTWARE_DIR = Path(__file__).resolve().parent
DATASET_DIR = SOFTWARE_DIR / "data_split"
MODEL_DIR = SOFTWARE_DIR / "models"
BEST_MODEL_PATH = MODEL_DIR / "best_fall_cnn.pt"

IMAGE_SIZE = 32
NUM_CLASSES = 3
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 15
SEED = 42


def seed_everything(seed: int) -> None:
    """Make training as repeatable as practical."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ResidualBlock(nn.Module):
    """Two-convolution residual block with optional 1x1 projection shortcut."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(output_channels)

        self.conv2 = nn.Conv2d(
            output_channels,
            output_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(output_channels)

        self.relu = nn.ReLU(inplace=True)

        if input_channels != output_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(output_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)

        output = self.conv1(x)
        output = self.bn1(output)
        output = self.relu(output)

        output = self.conv2(output)
        output = self.bn2(output)

        output = output + residual
        output = self.relu(output)
        return output


class FallCNN(nn.Module):
    """Resource-reduced residual CNN for three fall-alert classes."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=8,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )

        self.block1 = ResidualBlock(
            input_channels=8,
            output_channels=8,
            stride=1,
        )

        self.pool1 = nn.MaxPool2d(kernel_size=2)

        self.block2 = ResidualBlock(
            input_channels=8,
            output_channels=16,
            stride=2,
        )

        self.block3 = ResidualBlock(
            input_channels=16,
            output_channels=16,
            stride=1,
        )

        self.block4 = ResidualBlock(
            input_channels=16,
            output_channels=32,
            stride=2,
        )

        self.block5 = ResidualBlock(
            input_channels=32,
            output_channels=32,
            stride=1,
        )

        self.global_average_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.global_average_pool(x)
        return self.classifier(x)


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build training augmentation and deterministic validation transforms."""
    normalization = transforms.Normalize(
        mean=(0.5,),
        std=(0.5,),
    )

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((36, 36)),
        transforms.RandomCrop((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.08, 0.08),
            scale=(0.90, 1.10),
            shear=6,
        ),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
        ),
        transforms.ToTensor(),
        normalization,
    ])

    validation_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalization,
    ])

    return train_transform, validation_transform


def calculate_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """Return inverse-frequency class weights for weighted cross entropy."""
    labels = torch.tensor([label for _path, label in dataset.samples])
    counts = torch.bincount(labels, minlength=len(dataset.classes)).float()
    weights = counts.sum() / (len(dataset.classes) * counts.clamp_min(1.0))
    return weights / weights.mean()


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, list[int], list[int]]:
    """Evaluate loss and predictions for one dataset split."""
    model.eval()
    total_loss = 0.0
    total_images = 0
    labels: list[int] = []
    predictions: list[int] = []

    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, batch_labels)
            batch_size = images.shape[0]

            total_loss += loss.item() * batch_size
            total_images += batch_size
            labels.extend(batch_labels.cpu().tolist())
            predictions.extend(torch.argmax(outputs, dim=1).cpu().tolist())

    return total_loss / max(total_images, 1), labels, predictions


def print_results(
    title: str,
    labels: list[int],
    predictions: list[int],
    class_names: list[str],
) -> None:
    """Print classification metrics and confusion matrix."""
    print(f"\n===== {title} =====")
    print(classification_report(
        labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    ))
    print("Confusion matrix:")
    print(confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(class_names))),
    ))


def main() -> None:
    seed_everything(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_transform, validation_transform = build_transforms()

    train_dataset = datasets.ImageFolder(
        DATASET_DIR / "train",
        transform=train_transform,
    )
    validation_dataset = datasets.ImageFolder(
        DATASET_DIR / "validation",
        transform=validation_transform,
    )
    test_dataset = datasets.ImageFolder(
        DATASET_DIR / "test",
        transform=validation_transform,
    )

    if train_dataset.classes != validation_dataset.classes:
        raise ValueError("Train and validation class orders do not match.")
    if train_dataset.classes != test_dataset.classes:
        raise ValueError("Train and test class orders do not match.")

    class_names = train_dataset.classes
    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(class_names)}: "
            f"{class_names}"
        )

    print(f"Classes: {class_names}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(validation_dataset)}")
    print(f"Test images: {len(test_dataset)}")

    class_weights = calculate_class_weights(train_dataset).to(device)
    print(f"Class weights: {class_weights.cpu().tolist()}")

    loader_kwargs = {
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        **loader_kwargs,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_kwargs,
    )

    model = FallCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
    )

    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        image_count = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            batch_size = images.shape[0]
            running_loss += loss.item() * batch_size
            image_count += batch_size

        train_loss = running_loss / max(image_count, 1)
        validation_loss, _labels, _predictions = evaluate(
            model,
            validation_loader,
            device,
            criterion,
        )
        scheduler.step(validation_loss)

        print(
            f"Epoch {epoch:03d}/{EPOCHS}: "
            f"train={train_loss:.6f}, "
            f"validation={validation_loss:.6f}, "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("Early stopping: validation loss stopped improving.")
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)
    test_loss, test_labels, test_predictions = evaluate(
        model,
        test_loader,
        device,
        criterion,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "class_to_idx": train_dataset.class_to_idx,
        "image_size": IMAGE_SIZE,
        "mean": (0.5,),
        "std": (0.5,),
        "model_name": "FallCNN_Zybo_Small",
        "channels": [16, 32, 64],
        "best_validation_loss": best_validation_loss,
        "test_loss": test_loss,
    }
    torch.save(checkpoint, BEST_MODEL_PATH)

    print(f"\nBest validation loss: {best_validation_loss:.6f}")
    print(f"Test loss: {test_loss:.6f}")
    print(f"Saved checkpoint to:\n{BEST_MODEL_PATH}")
    print_results(
        "Small Zybo CNN test results",
        test_labels,
        test_predictions,
        class_names,
    )


if __name__ == "__main__":
    main()
