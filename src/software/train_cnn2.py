"""
Train a small image classifier for bed fall detection, sized for a Basys-3 FPGA.

Output index order (alphabetical, set by the folder names in DATA_DIR):
    0 = irrelevant, 1 = safe, 2 = unsafe

The FPGA should pick the class with the largest of the three output scores.
"""

import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IMAGE_SIZE = (32, 32)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2   # Fraction of images held out to measure real accuracy.
SEED = 42                # Fixed seed so the train/validation split is repeatable.

MAX_EPOCHS = 200         # Upper limit; early stopping normally ends training sooner.
EARLY_STOP_PATIENCE = 25  # Validation set is small and noisy; give it time.

# Random flips/rotation/zoom/brightness/contrast/noise on training images.
# False = diagnostic run to see whether the model can fit the data at all.
USE_AUGMENTATION = True
LEARNING_RATE = 1e-3

# "conv":  one small Conv2D layer (recommended, about 3.2k weights).
# "dense": no convolution, wider dense layers (about 4.3k weights, simplest hardware).
# Test run: conv. Switch back to "dense" for the Basys-3 (conv likely won't
# fit with io_parallel).
MODEL_VARIANT = "conv"

# Extra multiplier on the "unsafe" class weight. Values above 1.0 make the
# model favor catching falls over avoiding false alarms.
UNSAFE_EXTRA_WEIGHT = 1.0

# Bit width used to simulate fixed-point weights as they would be on the FPGA.
WEIGHT_BITS = 8

SOFTWARE_DIR = Path(__file__).resolve().parent
DATA_DIR = SOFTWARE_DIR.parent / "data"
# Separate file so this script never overwrites the model train_cnn.py made
# (the one currently on the FPGA). Point convert_to_hls.py / predict scripts
# here once this model is chosen.
MODEL_PATH = SOFTWARE_DIR / "cnn_bed_fall_detection_v2.h5"

EXPECTED_CLASSES = ["irrelevant", "safe", "unsafe"]
NUM_CLASSES = len(EXPECTED_CLASSES)
AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_datasets():
    """Load the images and split them into training and validation sets."""
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Training-data directory was not found: {DATA_DIR}")

    common = dict(
        directory=str(DATA_DIR),
        labels="inferred",
        # Load only the class folders, so src/data/unsorted (unreviewed
        # captures from capture_frames.py) is ignored.
        class_names=EXPECTED_CLASSES,
        label_mode="categorical",   # One-hot labels, one column per class.
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        # Average every source pixel when shrinking; matches cv2.INTER_AREA
        # in predictcamera.py.
        interpolation="area",
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        seed=SEED,
        shuffle=True,
    )
    train_ds = keras.utils.image_dataset_from_directory(subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(subset="validation", **common)

    # Folder names become class names, in alphabetical order. The FPGA code
    # relies on this exact order, so it must match.
    if list(train_ds.class_names) != EXPECTED_CLASSES:
        raise ValueError(
            "Dataset class folders are incorrect.\n"
            f"Expected: {EXPECTED_CLASSES}\n"
            f"Found:    {list(train_ds.class_names)}"
        )

    for name, ds in (("training", train_ds), ("validation", val_ds)):
        if tf.data.experimental.cardinality(ds).numpy() == 0:
            raise ValueError(f"The {name} dataset is empty.")

    return train_ds, val_ds


def count_labels(ds):
    """Count how many images of each class are in a dataset."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, labels in ds:
        counts += np.asarray(labels).sum(axis=0).astype(np.int64)
    return counts


def compute_class_weights(counts):
    """Give rarer classes more weight so the model does not ignore them."""
    if np.any(counts == 0):
        missing = [c for c, n in zip(EXPECTED_CLASSES, counts) if n == 0]
        raise ValueError(f"No training images for class(es): {missing}")

    total = counts.sum()
    weights = {i: float(total / (NUM_CLASSES * n)) for i, n in enumerate(counts)}
    weights[EXPECTED_CLASSES.index("unsafe")] *= UNSAFE_EXTRA_WEIGHT
    return weights


# ---------------------------------------------------------------------------
# Preprocessing and augmentation
# ---------------------------------------------------------------------------

# Random changes applied only to training images. They act like extra data
# and are not part of the saved model, so they cost nothing on the FPGA.
# There is no vertical flip: "on the floor" vs "in bed" depends on which way is up.
# Images are still 0-255 here (normalize() runs afterwards), hence value_range.
# Every change is small enough that the correct label stays the same.
augmenter = keras.Sequential(
    [
        # Mild set: the stronger one (rotation, zoom, 10% shift, noise) was
        # too hard to fit with ~330 training images (val 47.6% vs 59.5% off).
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomTranslation(0.05, 0.05, fill_mode="nearest", seed=SEED),
        # Lamps on/off, daylight, IR night mode.
        layers.RandomBrightness(0.2, value_range=(0, 255), seed=SEED),
        layers.RandomContrast(0.2, seed=SEED),
    ],
    name="augmentation",
)


def normalize(image, label):
    """Scale pixels from 0-255 to 0-1, the range the model is trained on."""
    image = tf.cast(image, tf.float32) / 255.0
    return tf.clip_by_value(image, 0.0, 1.0), label


# Standard deviation of added pixel noise on the 0-1 scale (about 4/255):
# sensor noise and video-compression grain.
NOISE_STDDEV = 0.0  # Off in the mild set; 0.015 is about 4/255.


def augment_and_normalize(image, label):
    image = augmenter(image, training=True)
    image, label = normalize(image, label)
    image = image + tf.random.normal(tf.shape(image), stddev=NOISE_STDDEV)
    return tf.clip_by_value(image, 0.0, 1.0), label


def build_pipelines(train_ds, val_ds):
    train_batches = int(tf.data.experimental.cardinality(train_ds).numpy())

    # Cache the decoded images, reshuffle batch order every epoch, then apply
    # fresh random augmentation each time an image is seen (if enabled).
    train_ds = (
        train_ds.cache()
        .shuffle(train_batches, seed=SEED, reshuffle_each_iteration=True)
        .map(
            augment_and_normalize if USE_AUGMENTATION else normalize,
            num_parallel_calls=AUTOTUNE,
        )
        .prefetch(AUTOTUNE)
    )
    val_ds = val_ds.map(normalize, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

    # Check one batch has the shapes the model and FPGA expect.
    images, labels = next(iter(train_ds))
    if tuple(images.shape[1:]) != (*IMAGE_SIZE, 1):
        raise ValueError(f"Expected images of shape {(*IMAGE_SIZE, 1)}, got {tuple(images.shape[1:])}.")
    if labels.shape[-1] != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} label columns, got {labels.shape[-1]}.")

    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def make_conv_model():
    """One small convolution layer learns edges and body outlines anywhere in the image."""
    return keras.Sequential(
        [
            layers.Input(shape=(*IMAGE_SIZE, 1)),
            # 8 filters (was 4): with ~690 images the 4-filter model could
            # not fit its training data (train ~65% = val ~68%).
            layers.Conv2D(8, kernel_size=3, activation="relu"),  # 32x32x1 -> 30x30x8, 80 weights
            layers.MaxPooling2D(pool_size=4),                     # -> 7x7x8 = 392 values
            layers.Flatten(),
            layers.Dense(16, activation="relu"),                  # 6,288 weights
            layers.Dense(NUM_CLASSES),                            # 51 weights, raw scores (logits)
        ],
        name="bed_fall_conv",
    )


def make_dense_model():
    """No convolution, but wider than the original 4 -> 8 network."""
    return keras.Sequential(
        [
            layers.Input(shape=(*IMAGE_SIZE, 1)),
            layers.MaxPooling2D(pool_size=2),                     # -> 16x16x1 = 256 values
            layers.Flatten(),
            layers.Dense(16, activation="relu"),                  # 4,112 weights
            layers.Dense(8, activation="relu"),                   # 136 weights
            layers.Dense(NUM_CLASSES),                            # 27 weights, raw scores (logits)
        ],
        name="bed_fall_dense",
    )


def make_model():
    if MODEL_VARIANT == "conv":
        return make_conv_model()
    if MODEL_VARIANT == "dense":
        return make_dense_model()
    raise ValueError(f"Unknown MODEL_VARIANT: {MODEL_VARIANT!r} (use 'conv' or 'dense').")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def collect_predictions(model, ds):
    """Return the true and predicted class index for every image in ds."""
    y_true, y_pred = [], []
    for images, labels in ds:
        logits = model(images, training=False)
        y_true.append(np.argmax(np.asarray(labels), axis=1))
        y_pred.append(np.argmax(np.asarray(logits), axis=1))
    return np.concatenate(y_true), np.concatenate(y_pred)


def print_report(title, y_true, y_pred):
    """Print accuracy, a confusion matrix, and recall/precision for each class."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    correct, total = int(np.trace(cm)), int(cm.sum())
    accuracy = correct / total
    width = max(len(c) for c in EXPECTED_CLASSES) + 2

    print(f"\n=== {title} ===")
    print(f"Accuracy: {accuracy:.3f}  ({correct}/{total})")
    print("Confusion matrix (rows = true class, columns = predicted class):")
    print(" " * width + "".join(f"{c:>{width}}" for c in EXPECTED_CLASSES))
    for i, c in enumerate(EXPECTED_CLASSES):
        print(f"{c:<{width}}" + "".join(f"{v:>{width}}" for v in cm[i]))

    print("Per class:")
    for i, c in enumerate(EXPECTED_CLASSES):
        support, predicted = cm[i].sum(), cm[:, i].sum()
        recall = cm[i, i] / support if support else float("nan")
        precision = cm[i, i] / predicted if predicted else float("nan")
        print(f"  {c:<{width}} recall {recall:.3f}   precision {precision:.3f}   (n={support})")

    return accuracy


def quantize_weights(model, bits):
    """
    Copy the model with every weight rounded to a signed fixed-point grid,
    to estimate accuracy after conversion for the FPGA. Uses one symmetric
    scale per weight tensor; adjust to match the scheme your FPGA code uses.
    """
    qmax = 2 ** (bits - 1) - 1
    quantized = keras.models.clone_model(model)
    new_weights = []
    for w in model.get_weights():
        max_abs = float(np.max(np.abs(w)))
        if max_abs == 0.0:
            new_weights.append(w)
            continue
        scale = max_abs / qmax
        new_weights.append((np.clip(np.round(w / scale), -qmax, qmax) * scale).astype(w.dtype))
    quantized.set_weights(new_weights)
    return quantized


def check_history(history):
    """Fail loudly if training produced NaN or infinite loss/accuracy values."""
    for name, values in history.history.items():
        if not values:
            raise ValueError(f"No values were recorded for metric '{name}'.")
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError(f"Training metric '{name}' contains NaN or infinite values.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    keras.utils.set_random_seed(SEED)

    train_raw, val_raw = load_datasets()

    counts = count_labels(train_raw)
    class_weight = compute_class_weights(counts)
    print("\nTraining images per class:")
    for i, c in enumerate(EXPECTED_CLASSES):
        print(f"  {c:<12} {counts[i]:>6}   weight {class_weight[i]:.3f}")

    train_ds, val_ds = build_pipelines(train_raw, val_raw)

    model = make_model()
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        # The last layer outputs raw scores (no softmax), so from_logits=True.
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    callbacks = [
        # Stop once validation loss stops improving and keep the best weights.
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOP_PATIENCE, restore_best_weights=True
        ),
        # Halve the learning rate when progress stalls.
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5),
        keras.callbacks.TerminateOnNaN(),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
    )
    check_history(history)

    # Report on images the model never trained on.
    y_true, y_pred = collect_predictions(model, val_ds)
    float_acc = print_report("Validation (float weights)", y_true, y_pred)

    q_model = quantize_weights(model, WEIGHT_BITS)
    y_true_q, y_pred_q = collect_predictions(q_model, val_ds)
    quant_acc = print_report(f"Validation ({WEIGHT_BITS}-bit weights, FPGA estimate)", y_true_q, y_pred_q)

    print(f"\nAccuracy change from {WEIGHT_BITS}-bit weights: {quant_acc - float_acc:+.3f}")
    if float_acc - quant_acc > 0.02:
        print("Warning: quantization costs more than 2% accuracy. Consider more bits "
              "or quantization-aware training.")

    model.save(MODEL_PATH)
    print(f"\nTraining complete. Model saved as {MODEL_PATH}")


if __name__ == "__main__":
    main()
