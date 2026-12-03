"""Turn videos into unique labeled frames: data_staging/<label>/ for manual review.

Each video needs a CSV with the same name (clip01.mp4 -> clip01.csv), times in seconds:
    start,end,label
    0,12,safe
    13,15,unsafe
Leave unclear moments (mid-fall) out of the CSV; those frames are skipped.
Usage: python src/software/data_collection/extract_frames.py raw_videos/
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


def extract_video(video, segments, out_dir, fps=3):
    cap = cv2.VideoCapture(str(video))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / fps))
    last, index = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t, index = index / cap.get(cv2.CAP_PROP_FPS), index + 1
        label = next((l for s, e, l in segments if s <= t < e), None)
        if label is None or (index - 1) % step:
            continue
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(float)
        if label in last and np.abs(small - last[label]).mean() < 3:
            continue  # nearly identical to the last saved frame
        last[label] = small
        (out_dir / label).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / label / f"{video.stem}_{t:06.2f}s.jpg"), frame)


if __name__ == "__main__":
    for video in sorted(Path(sys.argv[1]).glob("*.mp4")):
        with open(video.with_suffix(".csv")) as f:
            rows = [(float(r["start"]), float(r["end"]), r["label"].strip()) for r in csv.DictReader(f)]
        extract_video(video, rows, Path("data_staging"))
    print("Check data_staging/, delete mislabeled frames, then copy into src/data/.")
