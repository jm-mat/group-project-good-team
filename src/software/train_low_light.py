"""Train a laptop-side low-light image enhancement model.

The existing CNN dataset is expected to have this structure:

    src/software/data_split/
        train/irrelevant/*.jpg
        train/safe/*.jpg
        train/unsafe/*.jpg
        validation/irrelevant/*.jpg
        validation/safe/*.jpg
        validation/unsafe/*.jpg
        test/irrelevant/*.jpg
        test/safe/*.jpg
        test/unsafe/*.jpg

The class-folder names are intentionally ignored. Every image is treated as
an enhancement example:

    synthetic dark/noisy image -> original clean image

This is a same-resolution low-light enhancement model. It is not a true
super-resolution model because the dataset does not contain higher-resolution
ground-truth images. The enhanced output can later be resized to 32x32 and
sent to the FPGA CNN.

Run from src/software:

    python train_low_light.py

Optional example:

    python train_low_light.py --epochs 100 --image-size 64 --batch-size 16
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = SCRIPT_DIR / "data_split"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "models" / "low_light"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def seed_everything(seed: int) -> None:
    """Make dataset ordering and training as reproducible as practical."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_images(split_directory: Path) -> list[Path]:
    """Recursively collect images while ignoring class-folder names."""
    if not split_directory.exists():
        raise FileNotFoundError(
            f"Dataset split was not found:\n{split_directory}"
        )

    image_paths = sorted(
        path
        for path in split_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(
            f"No supported images were found below:\n{split_directory}"
        )

    return image_paths


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a grayscale PIL image to a [1,H,W] tensor in [0,1]."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a [1,H,W] tensor in [0,1] back to a grayscale image."""
    array = (
        tensor.detach()
        .cpu()
        .clamp(0.0, 1.0)
        .squeeze(0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(array, mode="L")


def add_gaussian_noise(image: torch.Tensor, standard_deviation: float) -> torch.Tensor:
    """Add clipped Gaussian sensor noise to a [1,H,W] image."""
    noise = torch.randn_like(image) * standard_deviation
    return (image + noise).clamp(0.0, 1.0)


def degrade_image(
    clean: torch.Tensor,
    training: bool,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Create a dark, noisy, and mildly blurred version of a clean image."""
    if training:
        brightness = float(0.20 + 0.65 * torch.rand(1, generator=generator))
        gamma = float(0.75 + 0.60 * torch.rand(1, generator=generator))
        contrast = float(0.80 + 0.35 * torch.rand(1, generator=generator))
        noise_std = float(0.005 + 0.075 * torch.rand(1, generator=generator))
        blur_probability = float(torch.rand(1, generator=generator))
        downsample_probability = float(torch.rand(1, generator=generator))
    else:
        # Fixed validation/test degradation makes comparisons repeatable.
        brightness = 0.45
        gamma = 1.10
        contrast = 0.95
        noise_std = 0.025
        blur_probability = 0.5
        downsample_probability = 0.5

    degraded = clean * brightness
    degraded = ((degraded - 0.5) * contrast + 0.5).clamp(0.0, 1.0)
    degraded = degraded.pow(gamma)

    if blur_probability > 0.40:
        degraded = F.avg_pool2d(
            degraded.unsqueeze(0),
            kernel_size=3,
            stride=1,
            padding=1,
        ).squeeze(0)

    if downsample_probability > 0.40:
        height, width = degraded.shape[-2:]
        smaller_height = max(8, height // 2)
        smaller_width = max(8, width // 2)
        degraded = F.interpolate(
            degraded.unsqueeze(0),
            size=(smaller_height, smaller_width),
            mode="bilinear",
            align_corners=False,
        )
        degraded = F.interpolate(
            degraded,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    return add_gaussian_noise(degraded, noise_std)


class LowLightDataset(Dataset):
    """Dataset that ignores class labels and creates paired examples online."""

    def __init__(
        self,
        split_directory: Path,
        image_size: int,
        training: bool,
        seed: int,
    ) -> None:
        self.image_paths = collect_images(split_directory)
        self.image_size = image_size
        self.training = training
        self.seed = seed

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.image_paths[index]).convert("L")
        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )

        clean = pil_to_tensor(image)

        if self.training:
            # Apply geometry to the target before degradation so input and
            # target remain perfectly aligned.
            if random.random() < 0.5:
                clean = torch.flip(clean, dims=[2])

            generator = None
        else:
            generator = torch.Generator().manual_seed(
                self.seed + index
            )

        degraded = degrade_image(
            clean,
            training=self.training,
            generator=generator,
        )

        return degraded, clean


class ResidualEnhancementBlock(nn.Module):
    """Small residual block used by the laptop enhancement network."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class LowLightEnhancer(nn.Module):
    """Compact residual CNN suitable for laptop preprocessing."""

    def __init__(self, channels: int = 40, blocks: int = 8) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.residual_layers = nn.Sequential(
            *(ResidualEnhancementBlock(channels) for _ in range(blocks))
        )
        self.output_layer = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.input_layer(x)
        features = self.residual_layers(features)
        residual = self.output_layer(features)

        # Predict a correction to the degraded image. The sigmoid keeps the
        # final enhanced grayscale output in the valid [0,1] range.
        return torch.sigmoid(x + residual)


def charbonnier_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    """Smooth L1-like loss that is less sensitive to outlier pixels."""
    difference = prediction - target
    return torch.sqrt(difference * difference + epsilon * epsilon).mean()


def gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Preserve image edges while correcting brightness."""
    prediction_x = prediction[:, :, :, 1:] - prediction[:, :, :, :-1]
    target_x = target[:, :, :, 1:] - target[:, :, :, :-1]
    prediction_y = prediction[:, :, 1:, :] - prediction[:, :, :-1, :]
    target_y = target[:, :, 1:, :] - target[:, :, :-1, :]

    return F.l1_loss(prediction_x, target_x) + F.l1_loss(
        prediction_y,
        target_y,
    )


def ssim_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Approximate differentiable SSIM loss using a 3x3 local window."""
    prediction_mean = F.avg_pool2d(prediction, 3, 1, 1)
    target_mean = F.avg_pool2d(target, 3, 1, 1)
    prediction_squared_mean = F.avg_pool2d(prediction * prediction, 3, 1, 1)
    target_squared_mean = F.avg_pool2d(target * target, 3, 1, 1)
    product_mean = F.avg_pool2d(prediction * target, 3, 1, 1)

    prediction_variance = (
        prediction_squared_mean - prediction_mean * prediction_mean
    ).clamp_min(0.0)
    target_variance = (
        target_squared_mean - target_mean * target_mean
    ).clamp_min(0.0)
    covariance = product_mean - prediction_mean * target_mean

    constant_one = 0.01 ** 2
    constant_two = 0.03 ** 2
    numerator = (
        (2.0 * prediction_mean * target_mean + constant_one)
        * (2.0 * covariance + constant_two)
    )
    denominator = (
        (prediction_mean * prediction_mean
         + target_mean * target_mean
         + constant_one)
        * (prediction_variance + target_variance + constant_two)
    ).clamp_min(1e-8)

    return (1.0 - numerator / denominator).mean()


def compute_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Combine pixel, edge, and structural similarity losses."""
    return (
        charbonnier_loss(prediction, target)
        + 0.15 * gradient_loss(prediction, target)
        + 0.10 * ssim_loss(prediction, target)
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    """Run one training or evaluation epoch and return mean loss."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_images = 0

    for degraded, clean in loader:
        degraded = degraded.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            enhanced = model(degraded)
            loss = compute_loss(enhanced, clean)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        batch_size = degraded.shape[0]
        total_loss += loss.item() * batch_size
        total_images += batch_size

    return total_loss / max(total_images, 1)


def save_preview(
    model: nn.Module,
    dataset: LowLightDataset,
    output_directory: Path,
    device: torch.device,
) -> None:
    """Save one degraded/enhanced/target example for visual inspection."""
    output_directory.mkdir(parents=True, exist_ok=True)
    degraded, clean = dataset[0]

    model.eval()
    with torch.no_grad():
        enhanced = model(degraded.unsqueeze(0).to(device))[0].cpu()

    tensor_to_pil(degraded).save(output_directory / "preview_input_dark.png")
    tensor_to_pil(enhanced).save(output_directory / "preview_enhanced.png")
    tensor_to_pil(clean).save(output_directory / "preview_target.png")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a laptop-side low-light enhancement model."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing train, validation, and test folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the checkpoint and previews are saved.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--channels", type=int, default=40)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Use 0 on Windows if worker startup causes problems.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    seed_everything(args.seed)

    if args.image_size < 16:
        raise ValueError("--image-size should be at least 16.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_dataset = LowLightDataset(
        args.dataset_dir / "train",
        image_size=args.image_size,
        training=True,
        seed=args.seed,
    )
    validation_dataset = LowLightDataset(
        args.dataset_dir / "validation",
        image_size=args.image_size,
        training=False,
        seed=args.seed,
    )
    test_dataset = LowLightDataset(
        args.dataset_dir / "test",
        image_size=args.image_size,
        training=False,
        seed=args.seed,
    )

    print(f"Training images:   {len(train_dataset)}")
    print(f"Validation images: {len(validation_dataset)}")
    print(f"Test images:       {len(test_dataset)}")
    print("Class-folder names are ignored.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )

    model = LowLightEnhancer(
        channels=args.channels,
        blocks=args.blocks,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
    )

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
        )
        validation_loss = run_epoch(
            model,
            validation_loader,
            device,
            optimizer=None,
        )
        scheduler.step(validation_loss)

        print(
            f"Epoch {epoch:03d}/{args.epochs}: "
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

        if epochs_without_improvement >= args.patience:
            print("Early stopping: validation loss stopped improving.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    test_loss = run_epoch(
        model,
        test_loader,
        device,
        optimizer=None,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_low_light_enhancer.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "LowLightEnhancer",
            "channels": args.channels,
            "blocks": args.blocks,
            "image_size": args.image_size,
            "input_channels": 1,
            "output_channels": 1,
            "best_validation_loss": best_validation_loss,
            "test_loss": test_loss,
            "seed": args.seed,
        },
        checkpoint_path,
    )

    save_preview(model, validation_dataset, args.output_dir, device)

    print(f"Best validation loss: {best_validation_loss:.6f}")
    print(f"Test loss:            {test_loss:.6f}")
    print(f"Saved checkpoint:     {checkpoint_path}")
    print(f"Saved previews:       {args.output_dir}")


if __name__ == "__main__":
    main()
