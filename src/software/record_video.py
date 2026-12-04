"""
Record a video from the Tapo C200, for testing with predictvideo.py.

Frames are written at a steady --fps by the clock, so one second in the file
is one second in real life even if the camera's frame rate varies. That
keeps predictvideo.py's alert timing correct.

Press q in the preview window (or Ctrl+C in the terminal) to stop. Videos
are saved to recordings/ in the project folder, which git ignores. There is
no audio.

Examples:

    python src/software/record_video.py
    python src/software/record_video.py --seconds 60
    python src/software/record_video.py --out recordings/floor_test.mp4
"""

from datetime import datetime
from pathlib import Path
import argparse
import time

import cv2

from camera_stream import CameraStream


RECORDINGS_DIR = Path(__file__).resolve().parents[2] / "recordings"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default="tapo",
                        help="'tapo' (default), a webcam index, or a URL.")
    parser.add_argument("--stream", default="stream2",
                        choices=["stream1", "stream2"],
                        help="stream2 (low-res, default) matches "
                             "predictcamera.py; stream1 is full quality.")
    parser.add_argument("--out", type=Path,
                        help="Output .mp4 file (default: a timestamped name "
                             "in recordings/).")
    parser.add_argument("--fps", type=float, default=15.0,
                        help="Frame rate of the saved video (default 15).")
    parser.add_argument("--seconds", type=float,
                        help="Stop automatically after this many seconds.")
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be greater than 0")

    return args


def main():
    args = parse_args()

    out = args.out or RECORDINGS_DIR / datetime.now().strftime(
        "tapo_%Y%m%d_%H%M%S.mp4"
    )

    if out.exists():
        raise FileExistsError(f"Not overwriting existing file: {out}")

    out.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    written = 0

    with CameraStream(args.source, stream=args.stream) as cam:
        print(f"Connected to {cam.display_name}")

        last_id, frame = cam.read()

        if frame is None:
            raise RuntimeError("No frame received from the camera.")

        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError(f"Could not create video file: {out}")

        print(f"Recording {width}x{height} to {out}")
        print("Press q in the preview window to stop.")

        started = time.monotonic()

        try:
            while cam.running:
                elapsed = time.monotonic() - started

                if args.seconds is not None and elapsed >= args.seconds:
                    break

                # Take a newer frame if there is one; otherwise reuse the
                # last one so the video stays in step with the clock.
                new_id, new_frame = cam.read(last_id, timeout=0.01)

                if new_frame is not None:
                    last_id, frame = new_id, new_frame

                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height))

                while written < int(elapsed * args.fps) + 1:
                    writer.write(frame)
                    written += 1

                # The REC text is only on the preview, never in the file.
                preview = frame.copy()
                text = f"REC {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"

                if not cam.connected:
                    text += "  RECONNECTING..."

                cv2.putText(preview, text, (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Recording - press q to stop", preview)

                if cv2.waitKey(5) & 0xFF == ord("q"):
                    break

        except KeyboardInterrupt:
            print("Stopped.")

        finally:
            # Without release() the mp4 file would be unreadable.
            writer.release()
            cv2.destroyAllWindows()

    print(f"Saved {written / args.fps:.1f} s of video to {out}")
    print("Test it with:")
    print(f'  python src/software/predictvideo.py "{out}" --no-serial')


if __name__ == "__main__":
    main()
