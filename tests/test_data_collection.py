import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "software" / "data_collection"))
from augment_data import augment  # noqa: E402
from extract_frames import extract_video  # noqa: E402


def test_extract_video_saves_unique_labeled_frames(tmp_path):
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 9, (96, 96))
    for i in range(54):  # 6 s; square moves for 3 s, then stays still
        frame = np.zeros((96, 96, 3), np.uint8)
        cv2.rectangle(frame, (min(i, 27) * 2, 30), (min(i, 27) * 2 + 30, 60), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    extract_video(video, [(0, 3, "safe"), (3, 6, "unsafe")], tmp_path, fps=3)

    assert len(list((tmp_path / "safe").iterdir())) == 9
    assert len(list((tmp_path / "unsafe").iterdir())) == 1  # still frames are duplicates


def test_augment_keeps_image_size():
    image = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    out = augment(image, np.random.default_rng(1))
    assert out.shape == image.shape and not np.array_equal(out, image)
