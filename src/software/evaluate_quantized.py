"""Evaluate a first int8-weight FPGA approximation."""

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import classification_report, confusion_matrix

from train_cnn_zybo import FallCNN, validation_transform
from prepare_model import fuse_model

SOFTWARE_DIR = Path(__file__).resolve().parent
MODEL_DIR = SOFTWARE_DIR / "models"
TEST_DIR = SOFTWARE_DIR / "data_split" / "test"
FUSED_MODEL_PATH = MODEL_DIR / "fall_cnn_fused.pt"
BATCH_SIZE = 32


def quantize_weights_in_place(model):
    """Replace weights with int8 quantize/dequantize approximations."""
    quantized_model = deepcopy(model)

    for module in quantized_model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weights = module.weight.detach()
            maximum = torch.max(torch.abs(weights)).item()
            scale = maximum / 127.0 if maximum > 0 else 1.0
            quantized = torch.round(weights / scale).clamp(-127, 127)
            module.weight.data.copy_(quantized * scale)

    quantized_model.eval()
    return quantized_model


def evaluate(model, loader, device):
    model.eval()
    labels = []
    predictions = []

    with torch.no_grad():
        for images, batch_labels in loader:
            outputs = model(images.to(device))
            batch_predictions = torch.argmax(outputs, dim=1)
            labels.extend(batch_labels.numpy())
            predictions.extend(batch_predictions.cpu().numpy())

    return labels, predictions


def print_results(title, labels, predictions, class_names):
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


def main():
    if not FUSED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing fused model:\n{FUSED_MODEL_PATH}\n"
            "Run prepare_model.py first."
        )

    checkpoint = torch.load(FUSED_MODEL_PATH, map_location="cpu")
    class_names = checkpoint["class_names"]
    model = FallCNN(num_classes=len(class_names))
    model = fuse_model(model)
    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=validation_transform,
    )
    if dataset.classes != class_names:
        raise ValueError(
            f"Class order mismatch: model={class_names}, "
            f"dataset={dataset.classes}"
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    labels, predictions = evaluate(model, loader, device)
    print_results("Fused floating-point model", labels, predictions, class_names)

    quantized_model = quantize_weights_in_place(model)
    labels, predictions = evaluate(quantized_model, loader, device)
    print_results("Int8 weight-only approximation", labels, predictions, class_names)

    print(
        "\nThis is an intermediate check: final HLS must also define "
        "activation scales and accumulator behavior."
    )


if __name__ == "__main__":
    main()
