"""Export the complete test set for one batch HLS simulation.

Run from the repository root:
    py src/software/export_hls_test_set.py

The script creates:
    src/hls/fall_cnn_hls/test_vectors/batch/*.bin
    src/hls/fall_cnn_hls/test_vectors/batch/manifest.csv

The manifest stores both the real folder label and the Python model's
prediction so the HLS testbench can measure model accuracy and HLS/Python
agreement separately.
"""

from pathlib import Path
import csv
import copy

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import datasets

from train_cnn_zybo import FallCNN


SOFTWARE_DIR = Path(__file__).resolve().parent
TEST_DIR = SOFTWARE_DIR / "data_split" / "test"
FUSED_MODEL_PATH = SOFTWARE_DIR / "models" / "fall_cnn_fused.pt"

HLS_PROJECT_DIR = SOFTWARE_DIR.parent / "hls" / "fall_cnn_hls"
OUTPUT_DIR = HLS_PROJECT_DIR / "test_vectors" / "batch"

IMAGE_SIZE = (32, 32)
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def quantize_weights_in_place(model):
    """Apply the per-layer int8 weight-only approximation locally."""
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


def print_tensor_stats(name, tensor):
    """Print compact statistics for one intermediate Python tensor."""
    tensor = tensor.detach().cpu()
    flat = tensor.flatten()
    first_values = [round(value, 6) for value in flat[:5].tolist()]

    print(
        f"{name}: "
        f"min={tensor.min().item():.6f}, "
        f"max={tensor.max().item():.6f}, "
        f"mean={tensor.mean().item():.6f}, "
        f"first={first_values}"
    )


def register_debug_hooks(model):
    """Print intermediate tensors during Python inference."""
    stages = {
        "stem": model.stem,
        "block1": model.block1,
        "pool1": model.pool1,
        "block2": model.block2,
        "block3": model.block3,
        "block4": model.block4,
        "block5": model.block5,
        "global_average_pool": model.global_average_pool,
        "classifier": model.classifier,
    }

    for name, module in stages.items():
        module.register_forward_hook(
            lambda _module, _inputs, output, stage_name=name:
                print_tensor_stats(stage_name, output)
        )


def make_fused_model(model):
    """Change FallCNN into the BatchNorm-folded checkpoint structure."""

    def make_bias_conv(conv):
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

    # The fused checkpoint has a bias in every convolution and no BatchNorm
    # parameters. The original training model has bias=False convolutions and
    # BatchNorm layers, so its structure must be changed before loading.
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


def convert_to_tensor_and_bytes(image_path):
    """Apply HLS-compatible preprocessing and return tensor plus raw bytes."""
    image = Image.open(image_path).convert("L")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    pixels = np.asarray(image, dtype=np.uint8)

    if pixels.shape != IMAGE_SIZE:
        raise ValueError(
            f"Unexpected image shape for {image_path}: {pixels.shape}"
        )

    # Match the HLS preprocessing:
    # (pixel / 255 - 0.5) / 0.5
    tensor = torch.from_numpy(pixels.copy()).float() / 255.0
    tensor = (tensor - 0.5) / 0.5
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return tensor, pixels


def main():
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test dataset not found:\n{TEST_DIR}")

    if not FUSED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Fused model not found:\n{FUSED_MODEL_PATH}\n"
            "Run prepare_model.py first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        FUSED_MODEL_PATH,
        map_location="cpu",
    )

    class_names = checkpoint["class_names"]

    model = FallCNN(num_classes=len(class_names))
    model = make_fused_model(model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = quantize_weights_in_place(model)
    model.eval()
    register_debug_hooks(model)

    dataset = datasets.ImageFolder(TEST_DIR)

    if dataset.classes != class_names:
        raise ValueError(
            f"Class order mismatch. Model={class_names}, "
            f"dataset={dataset.classes}"
        )

    manifest_path = OUTPUT_DIR / "manifest.csv"

    total = 0

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "file",
            "true_class",
            "python_class",
            "class_name",
        ])

        with torch.no_grad():
            for image_index, (image_path, true_class) in enumerate(
                dataset.samples
            ):
                tensor, pixels = convert_to_tensor_and_bytes(
                    image_path
                )

                binary_name = f"image_{image_index:04d}.bin"
                outputs = model(tensor)
                python_class = int(torch.argmax(outputs, dim=1).item())

                print(
                    f"{binary_name} Python scores: "
                    f"{[round(value, 6) for value in outputs[0].tolist()]} "
                    f"prediction: {python_class}"
                )

                binary_path = OUTPUT_DIR / binary_name
                pixels.tofile(binary_path)

                writer.writerow([
                    binary_name,
                    int(true_class),
                    python_class,
                    class_names[true_class],
                ])

                total += 1

    print(f"Exported {total} test images.")
    print(f"Binary images: {OUTPUT_DIR}")
    print(f"Manifest: {manifest_path}")
    print("Python predictions were generated using the int8-weight model.")


if __name__ == "__main__":
    main()
