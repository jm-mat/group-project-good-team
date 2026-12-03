"""Write 3 randomly flipped/rotated/cropped/brightened copies of each image.

Usage: python src/software/data_collection/augment_data.py data_staging data_augmented
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def augment(image, rng):
    h, w = image.shape[:2]
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(1.0, 1.15))
    image = cv2.warpAffine(image, m, (w, h), borderMode=cv2.BORDER_REFLECT)  # rotate + zoom/crop
    return np.clip(image * rng.uniform(0.75, 1.25) + rng.uniform(-40, 40), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    src, dst, rng = Path(sys.argv[1]), Path(sys.argv[2]), np.random.default_rng(0)
    for path in sorted(src.glob("*/*.jpg")):
        (dst / path.parent.name).mkdir(parents=True, exist_ok=True)
        for k in range(3):
            cv2.imwrite(str(dst / path.parent.name / f"{path.stem}_aug{k}.jpg"), augment(cv2.imread(str(path)), rng))
