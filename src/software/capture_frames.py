"""
Collect labelled training images from the Tapo C200.

Shows the live camera feed next to the 32x32 grayscale image the model
actually sees.

Manual captures go straight into the training class folders:

    1  -> src/data/irrelevant/
    2  -> src/data/safe/
    3  -> src/data/unsafe/
    0  -> src/data/unsorted/
    a  -> toggle auto-capture
    d  -> toggle detect-capture (model-triggered, see below)
    q  -> quit

Auto-captures ALWAYS go into src/data/unsorted/. Training ignores that
folder, so review those images and move the ones worth keeping into the
matching class folder before re-running training.

Auto-capture saves one frame every --interval seconds and skips frames that
barely changed since the last save, so leaving it running while someone
moves around the bed does not fill the folder with duplicates.

Detect-capture runs the model (--model, default v2) on the live feed. When
it predicts UNSAFE it starts recording, saving a frame every
--detect-interval seconds, and keeps going until no UNSAFE prediction has
been seen for --stop-seconds. These frames also go to src/data/unsorted/,
named tapo_det_*.jpg, because the model may be wrong: its mistakes (false
alarms and borderline frames) are exactly the frames worth reviewing.

Examples:

    python src/software/capture_frames.py
    python src/software/capture_frames.py --auto --interval 0.5
    python src/software/capture_frames.py --detect --model v2
    python src/software/capture_frames.py --source 0      # laptop webcam
"""

from datetime import datetime
from pathlib import Path
import argparse
import time

import cv2
import numpy as np

from camera_stream import CameraStream


# Manual captures land directly in the training class folders. Auto-captures
# go to UNSORTED, which the training scripts skip until images are sorted.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNSORTED = "unsorted"
CLASSES = [UNSORTED, "irrelevant", "safe", "unsafe"]
KEY_TO_CLASS = {
    ord("0"): "unsorted",
    ord("1"): "irrelevant",
    ord("2"): "safe",
    ord("3"): "unsafe",
}
MODEL_SIZE = 32


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--source", default="tapo",
        help="'tapo' (default), a webcam index like 0, or a video path/URL."
    )
    parser.add_argument(
        "--stream", default="stream1", choices=["stream1", "stream2"],
        help="Tapo stream. stream1 is full quality (default)."
    )
    parser.add_argument(
        "--out", type=Path, default=DATA_DIR,
        help=f"Dataset folder holding the class folders (default {DATA_DIR})."
    )
    parser.add_argument(
        "--auto", action="store_true",
        help="Start with auto-capture enabled."
    )
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Seconds between auto-captured frames (default 1.0)."
    )
    parser.add_argument(
        "--min-change", type=float, default=3.0,
        help="Skip auto-captures whose 32x32 mean pixel difference from the "
             "last save is below this (0-255, default 3.0, 0 disables)."
    )
    parser.add_argument(
        "--max-width", type=int, default=640,
        help="Downscale saved images to this width to keep the dataset "
             "small (default 640, 0 keeps full resolution)."
    )
    parser.add_argument(
        "--detect", action="store_true",
        help="Start with detect-capture enabled (record while the model "
             "predicts UNSAFE)."
    )
    parser.add_argument(
        "--model", default="v2",
        help="Model for detect-capture: v1, v2, or a .h5 path (default v2)."
    )
    parser.add_argument(
        "--detect-interval", type=float, default=0.25,
        help="Seconds between frames saved while recording (default 0.25)."
    )
    parser.add_argument(
        "--stop-seconds", type=float, default=1.0,
        help="Stop recording after this many seconds without an UNSAFE "
             "prediction (default 1.0)."
    )
    return parser.parse_args()


class UnsafeDetector:
    """
    Runs the classifier on live frames and decides when to record.

    Recording starts on an UNSAFE prediction and stops once no UNSAFE
    prediction has been seen for stop_seconds, so a single misread frame
    in the middle of an event does not split it into two recordings.
    """

    def __init__(self, model_arg, stop_seconds):
        # Imported here so TensorFlow only loads when detection is used.
        import predictcamera
        from tensorflow import keras

        self._pc = predictcamera
        path = predictcamera.resolve_model(model_arg)
        print(f"Loading detection model {path.name}...")
        self.model = keras.models.load_model(path, compile=False)
        self.name = model_arg
        self.stop_seconds = stop_seconds
        self.prediction = None
        self.unsafe_prob = 0.0
        self.recording = False
        self.last_unsafe = 0.0

    def update(self, frame, now):
        """Classify one frame and update the recording state."""

        logits = self.model(self._pc.preprocess(frame), training=False)
        probs = self._pc.softmax(np.asarray(logits)[0])
        self.prediction = self._pc.CLASSES[int(np.argmax(probs))]
        self.unsafe_prob = float(probs[2])
        return self.update_state(self.prediction == "UNSAFE", now)

    def update_state(self, is_unsafe, now):
        """Returns "start", "stop" or None when the recording state changes."""

        if is_unsafe:
            self.last_unsafe = now
            if not self.recording:
                self.recording = True
                return "start"
        elif self.recording and now - self.last_unsafe >= self.stop_seconds:
            self.recording = False
            return "stop"
        return None

    def reset(self):
        self.recording = False
        self.prediction = None


def model_view(frame):
    """The exact 32x32 grayscale image train_cnn.py / predictfpga.py use."""

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (MODEL_SIZE, MODEL_SIZE))


def save_frame(frame, label, out_dir, max_width, prefix="tapo"):
    folder = out_dir / label
    folder.mkdir(parents=True, exist_ok=True)

    if max_width and frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(
            frame,
            (max_width, round(frame.shape[0] * scale)),
            interpolation=cv2.INTER_AREA
        )

    name = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S_%f.jpg")
    path = folder / name

    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise IOError(f"Could not write {path}")

    return path


def count_images(out_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return {
        label: sum(
            1 for p in (out_dir / label).glob("*") if p.suffix.lower() in exts
        ) if (out_dir / label).is_dir() else 0
        for label in CLASSES
    }


def draw_overlay(frame, small, auto, counts, flash, detector=None,
                 detect=False):
    h, w = frame.shape[:2]
    display = frame.copy()

    # Show the model's 32x32 view, upscaled, in the top-right corner.
    preview_size = max(96, h // 4)
    preview = cv2.resize(
        small, (preview_size, preview_size), interpolation=cv2.INTER_NEAREST
    )
    preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    display[10:10 + preview_size, w - preview_size - 10:w - 10] = preview

    lines = [
        "0 unsorted  1 irrelevant  2 safe  3 unsafe  a auto  d detect  q quit",
        f"auto: {'ON' if auto else 'off'} -> {UNSORTED}",
        "  ".join(f"{k}: {v}" for k, v in counts.items()),
    ]

    if detect and detector is not None:
        status = (
            f"detect ({detector.name}): {detector.prediction or '...'} "
            f"unsafe {detector.unsafe_prob:.2f}"
        )
        if detector.recording:
            status += "  ** RECORDING **"
        lines.insert(2, status)
    else:
        lines.insert(2, "detect: off")

    if flash:
        lines.append(flash)

    recording = detect and detector is not None and detector.recording
    color = (0, 0, 255) if recording else (
        (0, 165, 255) if auto else (0, 255, 0)
    )

    for i, text in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(display, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4)
        cv2.putText(display, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

    # Red border while detect-capture is recording.
    if recording:
        cv2.rectangle(display, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

    # Fit very large frames on screen.
    if w > 1280:
        scale = 1280 / w
        display = cv2.resize(display, (1280, round(h * scale)))

    return display


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    auto = args.auto
    counts = count_images(args.out)
    last_saved_small = None
    last_auto_time = 0.0
    last_detect_save = 0.0
    flash, flash_until = "", 0.0

    detect = args.detect
    detector = UnsafeDetector(args.model, args.stop_seconds) if detect else None

    with CameraStream(args.source, stream=args.stream) as cam:
        print(f"Connected to {cam.display_name}")
        print(f"Saving into {args.out}")

        last_id = None
        frame = small = None

        while cam.running:
            # Check for a new frame without blocking, so the window keeps
            # handling key presses between camera frames.
            new_id, new_frame = cam.read(last_id, timeout=0.01)

            is_new = new_frame is not None

            if is_new:
                last_id, frame = new_id, new_frame
                small = model_view(frame)

            # Give the window time to process keyboard events every loop.
            key = cv2.waitKey(15) & 0xFF

            if key != 255:
                print(f"[key] {chr(key)!r} ({key})")

            if frame is None:
                continue

            now = time.time()
            to_save = None

            if key == ord("q"):
                break
            if key == ord("a"):
                auto = not auto
                last_auto_time = 0.0
            elif key == ord("d"):
                detect = not detect
                if detect and detector is None:
                    # First use: loading TensorFlow takes a few seconds.
                    detector = UnsafeDetector(args.model, args.stop_seconds)
                if detector is not None:
                    detector.reset()
                print(f"[detect] {'ON' if detect else 'off'}")
            elif key in KEY_TO_CLASS:
                to_save = KEY_TO_CLASS[key]

            # Detect-capture: classify each new frame; while recording, save
            # one every --detect-interval seconds (skipping near-duplicates).
            det_save = False
            if detect and detector is not None and is_new:
                change = detector.update(frame, now)
                if change:
                    stamp = datetime.now().strftime("%H:%M:%S")
                    word = "started" if change == "start" else "stopped"
                    print(f"[{stamp}] [detect] recording {word}")
                if (detector.recording and to_save is None
                        and now - last_detect_save >= args.detect_interval):
                    last_detect_save = now
                    det_save = (
                        last_saved_small is None
                        or args.min_change <= 0
                        or np.mean(cv2.absdiff(small, last_saved_small))
                        >= args.min_change
                    )
                    if det_save:
                        to_save = UNSORTED

            if auto and to_save is None and now - last_auto_time >= args.interval:
                last_auto_time = now
                changed = (
                    last_saved_small is None
                    or args.min_change <= 0
                    or np.mean(cv2.absdiff(small, last_saved_small))
                    >= args.min_change
                )
                if changed:
                    to_save = UNSORTED

            if to_save:
                path = save_frame(
                    frame, to_save, args.out, args.max_width,
                    prefix="tapo_det" if det_save else "tapo",
                )
                counts[to_save] += 1
                last_saved_small = small
                flash, flash_until = f"saved {to_save}/{path.name}", now + 1.0
                print(f"[saved] {path}")

            if now > flash_until:
                flash = ""

            cv2.imshow(
                "Capture training frames",
                draw_overlay(frame, small, auto, counts, flash,
                             detector, detect)
            )

    cv2.destroyAllWindows()
    print("Images per class:", count_images(args.out))


if __name__ == "__main__":
    main()
