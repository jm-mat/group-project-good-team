"""
Run the SAFE / UNSAFE model on a recorded video.

Every frame is classified, and the alert rule is the same as
predictcamera.py, timed by the video's own clock, so results do not depend
on how fast this computer plays the file. The whole video is processed and a
summary is printed at the end.

Examples:

    python src/software/predictvideo.py                      # pick a file
    python src/software/predictvideo.py clip.mp4 --no-serial
    python src/software/predictvideo.py clip.mp4 --no-serial --model v1
    python src/software/predictvideo.py clip.mp4 --no-serial --speed 0.5
"""

import os

# Disable TensorFlow CPU optimizations that can produce different numerical
# behavior on different computers.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path
import argparse
import time

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Serial port connected to the ESP32 alert.
COM_PORT = "COM5"

# This must match Serial.begin(9600) in the ESP32 sketch.
BAUD_RATE = 9600

# Used when the video file does not report its frame rate.
FALLBACK_FPS = 30.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", nargs="?", type=Path,
                        help="Video file. A file picker opens if omitted.")
    parser.add_argument("--model", default="v2",
                        help="v2 (default), v1, or a path to a .h5 file.")
    parser.add_argument("--alert-seconds", type=float, default=None,
                        help="Same meaning and default as predictcamera.py.")
    parser.add_argument("--alert-fraction", type=float, default=None,
                        help="Same meaning and default as predictcamera.py.")
    parser.add_argument("--no-serial", action="store_true",
                        help="Do not use the ESP32 (no hardware needed).")
    parser.add_argument("--no-display", action="store_true",
                        help="Process without showing the video window.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed: 1 is the video's own speed "
                             "(default), 0.5 is half speed.")
    args = parser.parse_args()

    if args.speed <= 0:
        parser.error("--speed must be greater than 0")

    return args


def pick_video():
    """Ask for a video file with a file dialog."""

    from tkinter import Tk
    from tkinter.filedialog import askopenfilename

    root = Tk()
    root.withdraw()
    path = askopenfilename(
        title="Select a video file",
        filetypes=[
            ("MP4 files", "*.mp4"),
            ("Video files", "*.avi *.mov *.mkv"),
            ("All files", "*.*")
        ]
    )
    root.destroy()

    return Path(path) if path else None


# ---------------------------------------------------------------------------
# Convert a video frame to the model input format
# ---------------------------------------------------------------------------
def preprocess_frame(frame):
    """
    Convert one OpenCV BGR frame into a model input tensor (1, 32, 32, 1).

    Matches train_cnn2.py and predictcamera.py.
    """

    if frame is None:
        raise ValueError("Received an empty video frame.")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            f"Expected a BGR frame with shape (height, width, 3), "
            f"got {frame.shape}."
        )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # INTER_AREA matches interpolation="area" in train_cnn2.py.
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0

    return np.expand_dims(normalized, axis=(0, -1))


# ---------------------------------------------------------------------------
# ESP32 alert
# ---------------------------------------------------------------------------
def open_esp32():
    """Open the serial connection to the ESP32."""

    import serial

    try:
        ser = serial.Serial(
            COM_PORT,
            BAUD_RATE,
            timeout=1,
            dsrdtr=False,  # Prevent DSR/DTR from resetting the ESP32.
            rtscts=False
        )
    except serial.SerialException as error:
        raise RuntimeError(
            f"Unable to open serial port '{COM_PORT}'. Check the port and USB "
            "connection, or run with --no-serial. "
            f"Details: {error}"
        ) from error

    ser.dtr = False
    ser.rts = False

    # Allow the ESP32 to finish initializing its serial interface.
    time.sleep(2)
    print(f"Serial connection opened on {COM_PORT} at {BAUD_RATE} baud.")

    return ser


def send_alert(ser, state: bool):
    """Send b'1' (alert ON) or b'0' (alert OFF) to the ESP32."""

    if ser.write(b"1" if state else b"0") != 1:
        raise IOError("Could not write the alert byte.")

    ser.flush()
    print(f"[Serial] Sent alert {'ON' if state else 'OFF'}")


def video_time(seconds):
    """Format a position in the video as mm:ss.s."""

    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes):02d}:{rest:04.1f}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    video_path = args.video or pick_video()

    if video_path is None:
        print("No file selected. Exiting.")
        return

    if not video_path.is_file():
        raise FileNotFoundError(f"The video does not exist: {video_path}")

    # Imported here because TensorFlow takes a few seconds to load.
    from tensorflow import keras
    import predictcamera as pc

    model_path = pc.resolve_model(args.model)
    print(f"Video: {video_path}")
    print(f"Loading model {model_path.name}...")
    model = keras.models.load_model(model_path, compile=False)

    window = pc.UnsafeWindow(
        pc.ALERT_SECONDS if args.alert_seconds is None else args.alert_seconds,
        pc.ALERT_FRACTION if args.alert_fraction is None
        else args.alert_fraction,
    )
    print(f"Alert rule: {window.fraction:.0%} of frames UNSAFE over "
          f"{window.seconds:g} s")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open the video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = FALLBACK_FPS
        print(f"Video reports no frame rate; assuming {fps:g} fps.")

    ser = None
    frames = unsafe_frames = 0
    alerts = []

    try:
        if not args.no_serial:
            ser = open_esp32()

        # When the next frame is due on screen.
        next_frame_at = time.monotonic()

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            now = frames / fps
            frames += 1

            probs = pc.classify(model, frame, preprocess_frame)
            prediction = pc.CLASSES[int(np.argmax(probs))]
            unsafe_frames += prediction == "UNSAFE"

            if window.add(prediction == "UNSAFE", now):
                alerts.append(now)
                print(f"[{video_time(now)}] [ALERT] "
                      f"{window.unsafe_fraction():.0%} of frames UNSAFE")

                # One alert command per run; later alerts are only logged.
                if ser is not None and len(alerts) == 1:
                    send_alert(ser, True)

                window.clear()

            if args.no_display:
                continue

            text = (f"{prediction} | Safe:{probs[0]:.2f} "
                    f"Unsafe:{probs[1]:.2f} | {video_time(now)}")
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 4)
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, pc.COLORS[prediction], 2)
            cv2.imshow("Bed Safety Detection", frame)

            # Wait out the rest of this frame's time so playback is not
            # faster than requested. waitKey(0) would pause, so use >= 1 ms.
            next_frame_at += 1.0 / (fps * args.speed)
            delay = next_frame_at - time.monotonic()

            if delay < 0:  # Running behind: do not rush to catch up.
                next_frame_at = time.monotonic()

            if cv2.waitKey(max(1, int(delay * 1000))) & 0xFF == ord("q"):
                print("Processing stopped by user.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        if ser is not None and ser.is_open:
            ser.close()
            print("Serial connection closed.")

    if frames == 0:
        print("No frames could be read from the video.")
        return

    print(f"\nFrames processed: {frames} ({video_time(frames / fps)} of video)")
    print(f"UNSAFE frames:    {unsafe_frames} ({unsafe_frames / frames:.0%})")
    print(f"Alerts:           {len(alerts)}"
          + (f" at {', '.join(map(video_time, alerts))}" if alerts else ""))


if __name__ == "__main__":
    main()
