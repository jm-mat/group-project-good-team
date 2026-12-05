from pathlib import Path
import random

import numpy as np
from PIL import Image


# -------------------------------------------------------------------
# Portable paths
# -------------------------------------------------------------------

SOFTWARE_DIR = Path(__file__).resolve().parent

# Test images created by split_dataset.py
TEST_DATASET_DIR = SOFTWARE_DIR / "data_split" / "test"

# Output vectors for the Vitis HLS project
OUTPUT_DIR = (
    SOFTWARE_DIR.parent
    / "hls"
    / "fall_cnn_hls"
    / "test_vectors"
)


# Set to None for a different random image each run.
# Set to a number such as 42 for repeatable selections.
RANDOM_SEED = None

IMAGE_SIZE = (32, 32)

CLASS_MAPPING = {
    "irrelevant": 0,
    "safe": 1,
    "unsafe": 2,
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def get_images(class_directory):
    """Return all supported images inside a class directory."""
    return sorted(
        image_path
        for image_path in class_directory.iterdir()
        if image_path.is_file()
        and image_path.suffix.lower() in IMAGE_EXTENSIONS
    )


def convert_image_to_binary(source_path, output_path):
    """
    Convert one image into the same 32x32 grayscale format expected
    by the HLS CNN.
    """
    image = Image.open(source_path).convert("L")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    pixels = np.asarray(image, dtype=np.uint8)

    if pixels.shape != IMAGE_SIZE:
        raise ValueError(
            f"Unexpected image shape for {source_path}: "
            f"{pixels.shape}"
        )

    # The HLS CNN performs normalization internally.
    # Therefore, save raw grayscale values from 0 to 255.
    pixels.tofile(output_path)


def main():
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    if not TEST_DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset was not found:\n{TEST_DATASET_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_lines = [
        "class,class_index,source_image,binary_file,golden_file"
    ]

    for class_name, class_index in CLASS_MAPPING.items():
        class_directory = TEST_DATASET_DIR / class_name

        if not class_directory.exists():
            raise FileNotFoundError(
                f"Class directory was not found:\n{class_directory}"
            )

        images = get_images(class_directory)

        if not images:
            raise ValueError(
                f"No supported images found in:\n{class_directory}"
            )

        selected_image = random.choice(images)

        class_output_directory = OUTPUT_DIR / class_name
        class_output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        binary_file = class_output_directory / "test_image.bin"
        golden_file = class_output_directory / "golden_class.txt"

        convert_image_to_binary(
            source_path=selected_image,
            output_path=binary_file
        )

        golden_file.write_text(
            f"{class_index}\n",
            encoding="utf-8"
        )

        manifest_lines.append(
            f"{class_name},"
            f"{class_index},"
            f"{selected_image},"
            f"{binary_file},"
            f"{golden_file}"
        )

        print(f"\nSelected {class_name} image:")
        print(f"  Source: {selected_image}")
        print(f"  Binary: {binary_file}")
        print(f"  Golden class: {class_index}")

    manifest_path = OUTPUT_DIR / "manifest.csv"
    manifest_path.write_text(
        "\n".join(manifest_lines) + "\n",
        encoding="utf-8"
    )

    print("\nCreated test vectors for all classes.")
    print(f"Output directory:\n{OUTPUT_DIR}")
    print(f"Manifest:\n{manifest_path}")


if __name__ == "__main__":
    main()