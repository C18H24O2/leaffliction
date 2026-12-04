#!/usr/bin/env python3

import argparse
import random
import shutil
import sys
from argparse import ArgumentDefaultsHelpFormatter, Namespace
from pathlib import Path

import cv2
import numpy as np
from cv2.typing import MatLike
from matplotlib import pyplot as plt
from tqdm import tqdm

from leaffliction.display import fullscreen_figsize
from leaffliction.images import (
    count_images,
    image_subfolders,
    is_image,
    list_image_files,
    read_image,
    save_image,
)

TL_DISTORTION_FACTOR = np.array([0.1, 0.3])
BL_DISTORTION_FACTOR = np.array([0.1, 0.7])
TR_DISTORTION_FACTOR = np.array([0.9, 0.15])
BR_DISTORTION_FACTOR = np.array([0.9, 0.85])


def _parse_cli() -> Namespace:
    arg = argparse.ArgumentParser(
        description="Display or generate leaf image augmentations.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    arg.add_argument(
        "path",
        help=(
            "Path to an image file or a directory. "
            "If an image is provided, transformations are displayed and saved "
            "next to the source image. If a directory is provided, augmented "
            "images are written to augmented_directory."
        ),
    )
    arg.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for reproducible random augmentation selection.",
    )

    return arg.parse_args()


def _no_augmentation(image: MatLike) -> tuple[MatLike, str]:
    return image, "Original"


def _flip(image: MatLike) -> tuple[MatLike, str]:
    flip_code = random.choice([0, 1, 2])
    if flip_code == 2:
        new_image = cv2.flip(image, 0)
        new_image = cv2.flip(new_image, 1)
        return new_image, "Flip"
    return cv2.flip(image, flip_code), "Flip"


def _rotate(image: MatLike) -> tuple[MatLike, str]:
    angle = random.choice(range(1, 360))
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    scale = 1.0

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
    rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))
    return rotated_image, "Rotate"


def _blur(image: MatLike) -> tuple[MatLike, str]:
    blurred_ksize = random.choice(range(2, 21))
    return cv2.blur(image, (blurred_ksize, blurred_ksize)), "Blur"


def _illumination(image: MatLike) -> tuple[MatLike, str]:
    illumination_alpha = random.choice(range(3, 7))
    illumination_beta = random.choice(range(1, 30))
    return cv2.convertScaleAbs(
        image,
        alpha=10 / illumination_alpha,
        beta=illumination_beta,
    ), "Illumination"


def _crop(image: MatLike) -> tuple[MatLike, str]:
    height = image.shape[0]
    width = image.shape[1]
    axis = width if width <= height else height
    factor = random.choice(range(3, axis // 10))
    width_crop = width // factor
    height_crop = height // factor

    return image[
        height_crop:height - height_crop,
        width_crop:width - width_crop,
    ], "Crop"


def _randfloat(min: float, max: float) -> float:
    return random.random() * (max - min) + min


def _distortion(image: MatLike) -> tuple[MatLike, str]:
    new_shape = (image.shape[1], image.shape[0])
    image_2d_shape = np.array(new_shape)
    width = image_2d_shape[0]
    height = image_2d_shape[1]

    factor = 0.4
    tl = image_2d_shape * (_randfloat(0, factor), _randfloat(0, factor))
    tr = image_2d_shape * (_randfloat(1 - factor, 1), _randfloat(0, factor))
    bl = image_2d_shape * (_randfloat(0, factor), _randfloat(1 - factor, 1))
    br = image_2d_shape * (_randfloat(1 - factor, 1), _randfloat(1 - factor, 1))

    pt1 = np.array([tl, bl, tr, br], dtype=np.float32)
    pt2 = np.array(
        [[0, 0], [0, height], [width, 0], [width, height]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(pt2, pt1)
    distorted_image = cv2.warpPerspective(image, matrix, new_shape)

    return distorted_image, "Distortion"


AUGMENTATION_TYPE = {
    0: _no_augmentation,
    1: _flip,
    2: _rotate,
    3: _blur,
    4: _illumination,
    5: _crop,
    6: _distortion,
}
AUGMENTERS = [
    augmenter for idx, augmenter in AUGMENTATION_TYPE.items() if idx != 0
]


def _output_path(folder: Path, image_path: Path, title: str) -> Path:
    return folder / f"{image_path.stem}_{title}{image_path.suffix}"


def _display_image_augmentation(image_path: Path) -> None:
    image = read_image(image_path)
    plt.figure(figsize=fullscreen_figsize())
    type_count = len(AUGMENTATION_TYPE)
    nrows = type_count // 2 - (type_count % 2)
    ncols = type_count // 2 + (type_count % 2)
    for idx, augmenter in AUGMENTATION_TYPE.items():
        augmented_image, title = augmenter(image)
        plt.subplot(nrows, ncols, idx + 1)
        plt.imshow(cv2.cvtColor(augmented_image, cv2.COLOR_BGR2RGB))
        plt.title(title)

    plt.show()


def _resolve_folders(path: Path) -> tuple[list[Path], list[Path]]:
    class_folders = image_subfolders(path)
    if not class_folders:
        if count_images(path) == 0:
            return [], []
        class_folders = [path]

    augmented_folders: list[Path] = []
    for folder in class_folders:
        augmented_folder = Path("augmented_directory") / folder.name
        if augmented_folder.exists():
            shutil.rmtree(augmented_folder)
        augmented_folder.mkdir(parents=True, exist_ok=True)
        augmented_folders.append(augmented_folder)

    return class_folders, augmented_folders


def _copy_files(original_folder: Path, augmented_folder: Path) -> None:
    for file in list_image_files(original_folder):
        shutil.copy2(file, augmented_folder / file.name)


def _augment_and_write_images(
    original_folder: Path,
    augmented_folder: Path,
    count_to_augment: int,
    rng: random.Random,
) -> None:
    file_paths = list_image_files(original_folder)
    if count_to_augment == 0:
        return

    max_new_images = len(file_paths) * len(AUGMENTERS)
    if count_to_augment > max_new_images:
        raise ValueError(
            f"Cannot augment '{original_folder.name}' from {len(file_paths)} "
            f"images to the requested target without reusing output names."
        )

    pairs = [
        (file_path, augmenter)
        for file_path in file_paths
        for augmenter in AUGMENTERS
    ]
    rng.shuffle(pairs)

    for file_path, augmenter in tqdm(pairs[:count_to_augment]):
        image = read_image(file_path)
        augmented_image, title = augmenter(image)
        save_image(
            _output_path(augmented_folder, file_path, title), augmented_image
        )


def _folder_augmentation(path: Path, seed: int) -> int:
    original_folders, augmented_folders = _resolve_folders(path)
    if not original_folders:
        print(f"Error: no image files found in '{path}'.", file=sys.stderr)
        return 1

    folder_image_counts = {
        folder.name: count_images(folder) for folder in original_folders
    }
    target = max(folder_image_counts.values())
    rng = random.Random(seed)

    for original_folder, augmented_folder in zip(
        original_folders, augmented_folders
    ):
        _copy_files(original_folder, augmented_folder)
        image_count = folder_image_counts[original_folder.name]
        count_to_augment = target - image_count
        try:
            _augment_and_write_images(
                original_folder,
                augmented_folder,
                count_to_augment,
                rng,
            )
        except (OSError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

    return 0


def main() -> int:
    args = _parse_cli()
    path = Path(args.path)

    if path.is_file():
        if not is_image(path):
            print(
                f"Error: '{path}' is not a supported image.",
                file=sys.stderr,
            )
            return 1
        try:
            _display_image_augmentation(path)
        except (FileNotFoundError, OSError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return 0

    if path.is_dir():
        return _folder_augmentation(path, args.seed)

    print(f"Error: '{path}' does not exist.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
