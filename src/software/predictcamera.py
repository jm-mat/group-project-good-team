"""
Live bed-safety detection on the Tapo C200 using the Keras model on the PC.

Runs a 32x32 grayscale model on the computer and reports SAFE or UNSAFE.
Older three-class models (v1) also work: their IRRELEVANT score counts as
SAFE.

Examples:

    python src/software/predictcamera.py
    python src/software/predictcamera.py --notify            # alert phone app
    python src/software/predictcamera.py --source 0          # laptop webcam
"""

import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from collections import deque
from datetime import datetime
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np
from tensorflow import keras

from camera_stream import CameraStream
import predictfpga


SOFTWARE_DIR = Path(__file__).resolve().parent

# Shortcuts for --model: v1 = train_cnn.py, v2 = train_cnn2.py.
MODELS = {
    "v1": SOFTWARE_DIR / "cnn_bed_fall_detection.h5",
    "v2": SOFTWARE_DIR / "cnn_bed_fall_detection_v2.h5",
}
DEFAULT_MODEL = "v2"


def resolve_model(value):
    """Accept 'v1' / 'v2' or a path to any .h5 model file."""

    path = MODELS.get(value.lower(), Path(value))

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            f"Use one of {', '.join(MODELS)} or a path to a .h5 file."
        )

    return path


# Alert when the last ALERT_SECONDS of frames were mostly UNSAFE. Time-based,
# so the alert delay is the same whatever the frame rate (camera, night
# mode, PC vs FPGA), unlike counting a fixed number of frames.
ALERT_SECONDS = 1.0
ALERT_FRACTION = 0.8   # Share of frames in the window that must be UNSAFE.
MIN_WINDOW_FRAMES = 3  # Never alert on fewer frames than this.


class UnsafeWindow:
    """Track UNSAFE predictions over a sliding time window."""

    def __init__(self, seconds=ALERT_SECONDS, fraction=ALERT_FRACTION,
                 min_frames=MIN_WINDOW_FRAMES):
        self.seconds = seconds
        self.fraction = fraction
        self.min_frames = min_frames
        self.entries = deque()  # (timestamp, is_unsafe)

    def clear(self):
        self.entries.clear()

    def add(self, is_unsafe, now=None):
        """Record one prediction. Returns True when an alert should fire."""

        now = time.monotonic() if now is None else now

        # A gap longer than the window (stream dropped, reconnecting) means
        # the old frames no longer describe what is happening now.
        if self.entries and now - self.entries[-1][0] > self.seconds:
            self.entries.clear()

        self.entries.append((now, bool(is_unsafe)))

        # Keep exactly one entry at or before the window start, so the
        # window can be checked for being fully covered.
        while len(self.entries) > 1 and self.entries[1][0] <= now - self.seconds:
            self.entries.popleft()

        return (
            self.covered_seconds(now) >= self.seconds
            and len(self.entries) >= self.min_frames
            and self.unsafe_fraction() >= self.fraction
        )

    def covered_seconds(self, now=None):
        if not self.entries:
            return 0.0
        now = time.monotonic() if now is None else now
        return now - self.entries[0][0]

    def unsafe_fraction(self):
        if not self.entries:
            return 0.0
        return sum(u for _, u in self.entries) / len(self.entries)

    def unsafe_frames(self):
        return sum(u for _, u in self.entries)


def create_alert_packet(window):
    """JSON alert for the mobile-app server (same fields as predictfpga)."""

    packet = {
        "type": "BED_ALERT",
        "class_id": 2,
        "label": "UNSAFE",
        "unsafe_count": window.unsafe_frames(),
        "window_seconds": window.seconds,
        "unsafe_fraction": round(window.unsafe_fraction(), 2),
    }
    return (json.dumps(packet) + "\n").encode("utf-8")


CLASSES = ["SAFE", "UNSAFE"]
COLORS = {"SAFE": (0, 255, 0), "UNSAFE": (0, 0, 255)}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default="tapo",
                        help="'tapo' (default), a webcam index, or a path/URL.")
    parser.add_argument("--stream", default="stream2",
                        choices=["stream1", "stream2"],
                        help="Tapo stream. stream2 (low-res) is plenty for a "
                             "32x32 model and has less lag (default).")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="v1 (train_cnn.py), v2 (train_cnn2.py), or a "
                             f"path to a .h5 file (default {DEFAULT_MODEL}).")
    parser.add_argument("--notify", action="store_true",
                        help="POST alerts to the mobile-app server.")
    parser.add_argument("--server", default=predictfpga.APP_SERVER_URL,
                        help="Mobile-app server URL "
                             f"(default {predictfpga.APP_SERVER_URL}).")
    parser.add_argument("--alert-seconds", type=float, default=ALERT_SECONDS,
                        help="Alert after this many seconds of mostly UNSAFE "
                             f"frames (default {ALERT_SECONDS}).")
    parser.add_argument("--alert-fraction", type=float, default=ALERT_FRACTION,
                        help="Share of frames in that window that must be "
                             f"UNSAFE (default {ALERT_FRACTION}).")
    return parser.parse_args()


def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # INTER_AREA averages every source pixel (less noise and aliasing).
    # Matches interpolation="area" in train_cnn2.py (v2). train_cnn.py (v1)
    # still uses bilinear, so v1 sees slightly different input here.
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    small = small.astype("float32") / 255.0
    return small[np.newaxis, :, :, np.newaxis]


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def classify(model, frame, prepare=preprocess):
    """Return the probabilities [safe, unsafe] for one frame."""

    # Call the model directly; model.predict() has large per-call overhead
    # for single frames.
    logits = np.asarray(model(prepare(frame), training=False))[0]
    probs = softmax(logits)

    if len(probs) == 3:  # irrelevant, safe, unsafe: irrelevant counts as safe
        return np.array([probs[0] + probs[1], probs[2]])
    if len(probs) == 2:  # safe, unsafe
        return probs
    raise ValueError(f"Expected a 2 or 3 class model, got {len(probs)} outputs.")


def main():
    args = parse_args()

    model_path = resolve_model(args.model)
    print(f"Loading model {model_path.name}...")
    model = keras.models.load_model(model_path, compile=False)

    # Shown on the video so it is always clear which model is running,
    # e.g. "Model: v2 (bed_fall_conv) - cnn_bed_fall_detection_v2.h5".
    version = next(
        (k for k, p in MODELS.items() if p.resolve() == model_path.resolve()),
        "custom",
    )
    model_label = f"Model: {version} ({model.name}) - {model_path.name}"
    print(model_label)

    window = UnsafeWindow(args.alert_seconds, args.alert_fraction)
    print(f"Alert rule: {window.fraction:.0%} of frames UNSAFE over "
          f"{window.seconds:g} s")

    with CameraStream(args.source, stream=args.stream) as cam:
        print(f"Connected to {cam.display_name}. Press q to quit.")
        last_id = None

        while cam.running:
            last_id, frame = cam.read(last_id)

            if frame is None:
                continue

            started = time.time()
            probs = classify(model, frame)
            prediction = CLASSES[int(np.argmax(probs))]

            should_alert = window.add(prediction == "UNSAFE")
            # Read before a possible reset so the overlay shows the window
            # that triggered the alert.
            unsafe_pct = window.unsafe_fraction()
            covered = min(window.covered_seconds(), window.seconds)

            if should_alert:
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{stamp}] [ALERT] {unsafe_pct:.0%} of frames UNSAFE "
                      f"over {window.seconds:g} s "
                      f"({window.unsafe_frames()}/{len(window.entries)} frames)")

                if args.notify:
                    packet = create_alert_packet(window)
                    try:
                        predictfpga.notify_mobile_app(packet, args.server)
                        print(f"[{stamp}] [Mobile app notified successfully]")
                    except RuntimeError as error:
                        print(f"[{stamp}] [Mobile app notification failed]",
                              error)

                # Start a fresh window so one continuous unsafe period sends
                # one alert per window, not one per frame.
                window.clear()

            infer_ms = (time.time() - started) * 1000
            text = (
                f"{prediction} | Safe:{probs[0]:.2f} "
                f"Unsafe:{probs[1]:.2f} | unsafe {unsafe_pct:.0%} of "
                f"{covered:.1f}s | {infer_ms:.0f} ms"
            )
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 4)
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, COLORS[prediction], 2)

            # Model version in the bottom-left corner.
            label_y = frame.shape[0] - 20
            cv2.putText(frame, model_label, (20, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, model_label, (20, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if not cam.connected:
                cv2.putText(frame, "RECONNECTING...", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Bed Safety Detection - Live", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
