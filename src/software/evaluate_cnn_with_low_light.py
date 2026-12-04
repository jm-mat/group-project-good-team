"""Evaluate the CNN with and without laptop-side low-light enhancement.

Default pipeline:

    test image
        -> deterministic synthetic dark/noisy input
        -> optional low-light enhancement
        -> resize to 32x32
        -> CNN classification

The script reports both paths so the enhancement effect can be measured:

    1. CNN on the degraded input
    2. CNN on the enhanced input

The class folders are used only to obtain ground-truth labels. They are not
used by the low-light enhancement model.

Run from src/software:

    python evaluate_cnn_with_low_light.py

To evaluate the original images without synthetic degradation:

    python evaluate_cnn_with_low_light.py --input-mode original
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from sklearn.metrics import classification_report, confusion_matrix

from train_cnn_zybo import FallCNN
from train_low_light import (
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    degrade_image,
    pil_to_tensor,
    tensor_to_pil,
    LowLightEnhancer,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CNN_MODEL = SCRIPT_DIR / "models" / "fall_cnn_fused.pt"
DEFAULT_LOW_LIGHT_MODEL = (
    DEFAULT_OUTPUT_DIR / "best_low_light_enhancer.pt"
)


def make_fused_model(model: nn.Module) -> nn.Module:
    """Create the BatchNorm-folded structure used by the fused CNN file."""

    def make_bias_conv(conv: nn.Conv2d) -> nn.Conv2d:
        return nn.Conv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
            padding_mode=conv.padding_mode,
        )

    model.stem[0] = make_bias_conv(model.stem[0])
    model.stem[1] = nn.Identity()

    for block in [
        model.block1,
        model.block2,
        model.block3,
        model.block4,
        model.block5,
    ]:
        block.conv1 = make_bias_conv(block.conv1)
        block.conv2 = make_bias_conv(block.conv2)
        block.bn1 = nn.Identity()
        block.bn2 = nn.Identity()

        if isinstance(block.shortcut, nn.Sequential):
            block.shortcut[0] = make_bias_conv(block.shortcut[0])
            block.shortcut[1] = nn.Identity()

    return model


def quantize_weights_in_place(model: nn.Module) -> nn.Module:
    """Use the same per-layer int8 weight-only approximation as evaluation."""
    quantized_model = copy.deepcopy(model)

    for module in quantized_model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weights = module.weight.detach()
            maximum = torch.max(torch.abs(weights)).item()
            scale = maximum / 127.0 if maximum > 0 else 1.0
            quantized = torch.round(weights / scale).clamp(-127, 127)
            module.weight.data.copy_(quantized * scale)

    quantized_model.eval()
    return quantized_model


def normalize_for_cnn(image: torch.Tensor) -> torch.Tensor:
    """Apply the CNN's validation normalization to a [1,H,W] image."""
    return (image - 0.5) / 0.5


def resize_for_cnn(image: torch.Tensor) -> torch.Tensor:
    """Resize a [1,H,W] grayscale image to the CNN's 32x32 input."""
    return F.interpolate(
        image.unsqueeze(0),
        size=(32, 32),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def load_image_tensor(path: str | Path, image_size: int) -> torch.Tensor:
    """Load an image as a grayscale [1,H,W] tensor in [0,1]."""
    image = Image.open(path).convert("L")
    image = image.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )
    return pil_to_tensor(image)


def print_report(
    title: str,
    labels: list[int],
    predictions: list[int],
    class_names: list[str],
) -> None:
    """Print classification and unsafe-class results."""
    print(f"\n===== {title} =====")
    print(classification_report(
        labels,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    ))
    print("Confusion matrix: rows=true, columns=predicted")
    print(confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(class_names))),
    ))

    unsafe_index = class_names.index("unsafe")
    unsafe_total = sum(label == unsafe_index for label in labels)
    unsafe_correct = sum(
        label == unsafe_index and prediction == unsafe_index
        for label, prediction in zip(labels, predictions)
    )
    unsafe_recall = (
        unsafe_correct / unsafe_total if unsafe_total else 0.0
    )
    print(
        f"Unsafe recall: {unsafe_correct}/{unsafe_total} "
        f"({unsafe_recall:.2%})"
    )


def save_comparison(
    degraded: torch.Tensor,
    enhanced: torch.Tensor,
    index: int,
    output_dir: Path,
) -> None:
    """Save degraded and enhanced images for visual inspection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(degraded).save(
        output_dir / f"image_{index:04d}_degraded.png"
    )
    tensor_to_pil(enhanced).save(
        output_dir / f"image_{index:04d}_enhanced.png"
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the CNN before and after low-light enhancement."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
    )
    parser.add_argument(
        "--cnn-model",
        type=Path,
        default=DEFAULT_CNN_MODEL,
    )
    parser.add_argument(
        "--low-light-model",
        type=Path,
        default=DEFAULT_LOW_LIGHT_MODEL,
    )
    parser.add_argument(
        "--input-mode",
        choices=["synthetic", "original"],
        default="synthetic",
        help="Use synthetic dark inputs or the original test images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "cnn_comparison",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save degraded and enhanced test images.",
    )
    parser.add_argument(
        "--no-quantization",
        action="store_true",
        help="Evaluate the fused floating-point CNN instead of int8 weights.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if not args.cnn_model.exists():
        raise FileNotFoundError(f"CNN checkpoint not found:\n{args.cnn_model}")
    if not args.low_light_model.exists():
        raise FileNotFoundError(
            f"Low-light checkpoint not found:\n{args.low_light_model}\n"
            "Run train_low_light.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cnn_checkpoint = torch.load(args.cnn_model, map_location="cpu")
    class_names = list(cnn_checkpoint["class_names"])
    cnn = FallCNN(num_classes=len(class_names))
    cnn = make_fused_model(cnn)
    cnn.load_state_dict(cnn_checkpoint["model_state_dict"])

    if not args.no_quantization:
        cnn = quantize_weights_in_place(cnn)

    cnn = cnn.to(device)
    cnn.eval()

    low_light_checkpoint = torch.load(
        args.low_light_model,
        map_location="cpu",
    )
    low_light_size = int(low_light_checkpoint["image_size"])
    enhancer = LowLightEnhancer(
        channels=int(low_light_checkpoint.get("channels", 40)),
        blocks=int(low_light_checkpoint.get("blocks", 8)),
    )
    enhancer.load_state_dict(low_light_checkpoint["model_state_dict"])
    enhancer = enhancer.to(device)
    enhancer.eval()

    dataset = datasets.ImageFolder(args.dataset_dir / "test")
    if dataset.classes != class_names:
        raise ValueError(
            f"Class order mismatch: dataset={dataset.classes}, "
            f"CNN={class_names}"
        )

    labels: list[int] = []
    direct_predictions: list[int] = []
    enhanced_predictions: list[int] = []

    if args.save_images:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for image_index, (image_path, true_class) in enumerate(dataset.samples):
            clean = load_image_tensor(image_path, low_light_size)

            if args.input_mode == "synthetic":
                generator = torch.Generator().manual_seed(args.seed + image_index)
                degraded = degrade_image(
                    clean,
                    training=False,
                    generator=generator,
                )
            else:
                degraded = clean

            enhanced = enhancer(degraded.unsqueeze(0).to(device))[0].cpu()

            direct_input = normalize_for_cnn(resize_for_cnn(degraded))
            enhanced_input = normalize_for_cnn(resize_for_cnn(enhanced))

            direct_output = cnn(direct_input.unsqueeze(0).to(device))
            enhanced_output = cnn(enhanced_input.unsqueeze(0).to(device))

            direct_class = int(torch.argmax(direct_output, dim=1).item())
            enhanced_class = int(
                torch.argmax(enhanced_output, dim=1).item()
            )

            labels.append(int(true_class))
            direct_predictions.append(direct_class)
            enhanced_predictions.append(enhanced_class)

            if args.save_images:
                save_comparison(
                    degraded,
                    enhanced,
                    image_index,
                    args.output_dir,
                )

    model_type = "floating-point" if args.no_quantization else "int8-weight"
    print(f"Evaluated {len(labels)} test images.")
    print(f"CNN reference: {model_type}")
    print(f"Input mode: {args.input_mode}")
    print_report(
        "CNN on input before enhancement",
        labels,
        direct_predictions,
        class_names,
    )
    print_report(
        "CNN after low-light enhancement",
        labels,
        enhanced_predictions,
        class_names,
    )

    if args.save_images:
        print(f"Saved comparison images to:\n{args.output_dir}")


if __name__ == "__main__":
    main()
