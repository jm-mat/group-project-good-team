from pathlib import Path
from collections import Counter
import shutil

from sklearn.model_selection import train_test_split


# -------------------------------------------------------------------
# Portable paths
# -------------------------------------------------------------------

# Directory containing this script:
# <repository>/src/software
SOFTWARE_DIR = Path(__file__).resolve().parent

# Parent directory:
# <repository>/src
SRC_DIR = SOFTWARE_DIR.parent

# Original dataset:
# <repository>/src/data
SOURCE_DIR = SRC_DIR / "data"

# Output dataset:
# <repository>/src/software/data_split
OUTPUT_DIR = SOFTWARE_DIR / "data_split"


# -------------------------------------------------------------------
# Split configuration
# -------------------------------------------------------------------

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

EXPECTED_CLASSES = {
    "irrelevant",
    "safe",
    "unsafe",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def get_image_files(class_directory):
    """Return all supported image files from a class directory."""
    return sorted(
        file_path
        for file_path in class_directory.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_images(image_files, class_name, split_name):
    """Copy images into the output split and class directory."""
    destination_directory = OUTPUT_DIR / split_name / class_name
    destination_directory.mkdir(parents=True, exist_ok=True)

    for image_file in image_files:
        destination_file = destination_directory / image_file.name

        if destination_file.exists():
            raise FileExistsError(
                f"Duplicate destination file detected:\n"
                f"{destination_file}"
            )

        shutil.copy2(image_file, destination_file)


def print_distribution(split_name, labels):
    """Print the number of images from each class in a split."""
    counts = Counter(labels)

    print(
        f"{split_name:<10} "
        f"irrelevant={counts['irrelevant']:<4} "
        f"safe={counts['safe']:<4} "
        f"unsafe={counts['unsafe']:<4} "
        f"total={len(labels)}"
    )


def main():
    # Check that the original dataset exists.
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"The source dataset was not found:\n{SOURCE_DIR}\n\n"
            "Expected the original folders to be located at:\n"
            "src/data/irrelevant\n"
            "src/data/safe\n"
            "src/data/unsafe"
        )

    # Prevent accidental overwriting of an existing split.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"The output directory already exists:\n{OUTPUT_DIR}\n\n"
            "Delete it or rename it before running this script again."
        )

    # Find the original class directories.
    class_directories = sorted(
        directory
        for directory in SOURCE_DIR.iterdir()
        if directory.is_dir()
    )

    actual_classes = {
        directory.name.lower()
        for directory in class_directories
    }

    if actual_classes != EXPECTED_CLASSES:
        raise ValueError(
            "The source dataset must contain exactly these folders:\n"
            "irrelevant, safe, unsafe\n\n"
            f"Found: {sorted(actual_classes)}"
        )

    all_images = []
    all_labels = []

    print("Reading original dataset:\n")

    for class_directory in class_directories:
        class_name = class_directory.name.lower()
        image_files = get_image_files(class_directory)

        if not image_files:
            raise ValueError(
                f"No supported images were found in:\n"
                f"{class_directory}"
            )

        print(f"{class_name}: {len(image_files)} images")

        all_images.extend(image_files)
        all_labels.extend([class_name] * len(image_files))

    print(f"\nTotal images: {len(all_images)}")

    # First split:
    # 70% training
    # 30% temporary data
    (
        train_images,
        temporary_images,
        train_labels,
        temporary_labels,
    ) = train_test_split(
        all_images,
        all_labels,
        test_size=TRAIN_RATIO.__class__(1.0 - TRAIN_RATIO),
        stratify=all_labels,
        random_state=RANDOM_SEED,
    )

    # Second split:
    # Divide the temporary 30% equally into:
    # 15% validation
    # 15% testing
    (
        validation_images,
        test_images,
        validation_labels,
        test_labels,
    ) = train_test_split(
        temporary_images,
        temporary_labels,
        test_size=0.5,
        stratify=temporary_labels,
        random_state=RANDOM_SEED,
    )

    splits = {
        "train": (train_images, train_labels),
        "validation": (validation_images, validation_labels),
        "test": (test_images, test_labels),
    }

    print("\nCreating split dataset...")

    for split_name, (images, labels) in splits.items():
        for image_file, class_name in zip(images, labels):
            copy_images(
                image_files=[image_file],
                class_name=class_name,
                split_name=split_name,
            )

    print("\nDataset split completed successfully.")
    print(f"Output location:\n{OUTPUT_DIR}\n")

    print("Class distribution:")
    for split_name, (_, labels) in splits.items():
        print_distribution(split_name, labels)


if __name__ == "__main__":
    main()