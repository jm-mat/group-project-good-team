"""Visually and numerically evaluate the low-light enhancement model.

The script ignores the class-folder names and uses only the test images.
For every test image it creates a deterministic synthetic degraded input,
runs the enhancement model, and saves:

    dark input | enhanced output | clean target

It also compares the degraded input and enhanced output using MAE, MSE, and
PSNR. Lower MAE/MSE and higher PSNR indicate improvement toward the clean
target.

Run from src/software:

    python evaluate_low_light.py --num-images 12
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from train_low_light import (
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    LowLightDataset,
    LowLightEnhancer,
    tensor_to_pil,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    DEFAULT_OUTPUT_DIR / "best_low_light_enhancer.pt"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate and visually inspect low-light enhancement."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the train/validation/test folders.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Trained low-light model checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "test_visuals",
        help="Directory for comparison images.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override the checkpoint image size if needed.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=12,
        help="Number of test images to save; use -1 for all images.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def calculate_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[float, float, float]:
    """Return MAE, MSE, and PSNR for tensors in [0,1]."""
    difference = prediction - target
    mae = difference.abs().mean().item()
    mse = difference.square().mean().item()
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return mae, mse, psnr


def save_comparison(
    dark_input: torch.Tensor,
    enhanced: torch.Tensor,
    target: torch.Tensor,
    index: int,
    output_dir: Path,
) -> None:
    """Save a side-by-side image and its three individual panels."""
    panels = {
        "dark_input": dark_input,
        "enhanced": enhanced,
        "clean_target": target,
    }

    for name, tensor in panels.items():
        tensor_to_pil(tensor).save(
            output_dir / f"image_{index:04d}_{name}.png"
        )

    images = [tensor_to_pil(tensor).convert("RGB") for tensor in panels.values()]
    width, height = images[0].size
    label_height = max(24, height // 8)
    comparison = Image.new(
        "RGB",
        (width * 3, height + label_height),
        "white",
    )
    draw = ImageDraw.Draw(comparison)
    labels = ["Dark input", "Enhanced", "Clean target"]

    for panel_index, (image, label) in enumerate(zip(images, labels)):
        x_offset = panel_index * width
        comparison.paste(image, (x_offset, label_height))
        draw.text((x_offset + 5, 4), label, fill="black")

    comparison.save(output_dir / f"image_{index:04d}_comparison.png")


def main() -> None:
    args = parse_arguments()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{args.checkpoint}\n"
            "Train the model first with train_low_light.py."
        )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    image_size = args.image_size or int(checkpoint["image_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = LowLightDataset(
        args.dataset_dir / "test",
        image_size=image_size,
        training=False,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = LowLightEnhancer(
        channels=int(checkpoint.get("channels", 40)),
        blocks=int(checkpoint.get("blocks", 8)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    requested_images = len(dataset) if args.num_images < 0 else args.num_images
    requested_images = min(requested_images, len(dataset))

    baseline_mae = []
    enhanced_mae = []
    baseline_mse = []
    enhanced_mse = []
    baseline_psnr = []
    enhanced_psnr = []
    processed = 0

    with torch.no_grad():
        for dark_batch, target_batch in loader:
            if processed >= requested_images:
                break

            remaining = requested_images - processed
            dark_batch = dark_batch[:remaining].to(device)
            target_batch = target_batch[:remaining].to(device)
            enhanced_batch = model(dark_batch)

            for batch_index in range(dark_batch.shape[0]):
                dark_input = dark_batch[batch_index].cpu()
                enhanced = enhanced_batch[batch_index].cpu()
                target = target_batch[batch_index].cpu()

                dark_metrics = calculate_metrics(dark_input, target)
                enhanced_metrics = calculate_metrics(enhanced, target)

                baseline_mae.append(dark_metrics[0])
                baseline_mse.append(dark_metrics[1])
                baseline_psnr.append(dark_metrics[2])
                enhanced_mae.append(enhanced_metrics[0])
                enhanced_mse.append(enhanced_metrics[1])
                enhanced_psnr.append(enhanced_metrics[2])

                save_comparison(
                    dark_input,
                    enhanced,
                    target,
                    processed,
                    args.output_dir,
                )
                processed += 1

    def average(values: list[float]) -> float:
        return sum(values) / max(len(values), 1)

    print(f"Processed test images: {processed}")
    print("\nAverage comparison against the clean target:")
    print(
        f"Dark input - MAE: {average(baseline_mae):.6f}, "
        f"MSE: {average(baseline_mse):.6f}, "
        f"PSNR: {average(baseline_psnr):.2f} dB"
    )
    print(
        f"Enhanced   - MAE: {average(enhanced_mae):.6f}, "
        f"MSE: {average(enhanced_mse):.6f}, "
        f"PSNR: {average(enhanced_psnr):.2f} dB"
    )
    print(f"Saved comparisons to:\n{args.output_dir}")


if __name__ == "__main__":
    main()
