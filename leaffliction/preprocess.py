import re

import cv2
import numpy as np
from cv2.typing import MatLike

from leaffliction.transformations import (
    MIN_COVERAGE,
    build_context,
    lesion_mask,
    transform_mask,
)

cv2.setNumThreads(1)

PREPROCESS_MODES = ("none", "mask", "mask-lesion")
AUGMENTATION_SUFFIX = re.compile(
    r"_(Flip|Rotate|Skew|Shear|Crop|Distortion|Blur|Illumination)$"
)


def split_augmentation(stem: str) -> tuple[str, bool]:
    match = AUGMENTATION_SUFFIX.search(stem)
    if match is None:
        return stem, False
    return stem[:match.start()], True


def n_channels(mode: str) -> int:
    return 4 if mode == "mask-lesion" else 3


def preprocess(image: MatLike, mode: str, size: int) -> np.ndarray:
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"Unknown preprocess mode '{mode}'.")

    output = image
    lesions = np.zeros(image.shape[:2], np.uint8)
    if mode != "none":
        ctx = build_context(image)
        coverage = cv2.countNonZero(ctx.mask) / ctx.mask.size * 100
        if coverage >= MIN_COVERAGE:
            output = transform_mask(ctx)
            if mode == "mask-lesion":
                lesions = lesion_mask(ctx)

    output = cv2.resize(output, (size, size), interpolation=cv2.INTER_AREA)
    channels = [cv2.cvtColor(output, cv2.COLOR_BGR2RGB)]
    if mode == "mask-lesion":
        lesions = cv2.resize(
            lesions, (size, size), interpolation=cv2.INTER_AREA
        )
        channels.append(lesions[:, :, None])
    return np.concatenate(channels, axis=2)
