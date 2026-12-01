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

from leaffliction.utils.screen_resolution import retrieve_screen_resolution


BLURRED_KSIZE = (20, 20)
ILLUMNATION_ALPHA = 1.4
ILLUMNATION_BETA = 70
X_CROP_FACTOR = 5
Y_CROP_FACTOR = 5
TL_DISTORTION_FACTOR = np.array([0.1, 0.3])
BL_DISTORTION_FACTOR = np.array([0.1, 0.7])
TR_DISTORTION_FACTOR = np.array([0.9, 0.15])
BR_DISTORTION_FACTOR = np.array([0.9, 0.85])
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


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


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def _read_image(image_path: Path) -> MatLike:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"File '{image_path}' was not found.")
    return image


def _no_augmentation(image: MatLike) -> tuple[MatLike, str]:
    return image, "Original"


def _flip(image: MatLike) -> tuple[MatLike, str]:
    return cv2.flip(image, 0), "Flip"


def _rotate(image: MatLike) -> tuple[MatLike, str]:
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), "Rotate"


def _blur(image: MatLike) -> tuple[MatLike, str]:
    return cv2.blur(image, BLURRED_KSIZE), "Blur"


def _illumination(image: MatLike) -> tuple[MatLike, str]:
    return cv2.convertScaleAbs(
        image,
        alpha=ILLUMNATION_ALPHA,
        beta=ILLUMNATION_BETA,
    ), "Illumination"


def _crop(image: MatLike) -> tuple[MatLike, str]:
    height = image.shape[0]
    width = image.shape[1]
    width_crop = width // X_CROP_FACTOR
    height_crop = height // Y_CROP_FACTOR

    return image[
        height_crop:height - height_crop,
        width_crop:width - width_crop,
    ], "Crop"


def _distortion(image: MatLike) -> tuple[MatLike, str]:
    new_shape = (image.shape[1], image.shape[0])
    image_2d_shape = np.array(new_shape)
    width = image_2d_shape[0]
    height = image_2d_shape[1]
    tl = image_2d_shape * TL_DISTORTION_FACTOR
    bl = image_2d_shape * BL_DISTORTION_FACTOR
    tr = image_2d_shape * TR_DISTORTION_FACTOR
    br = image_2d_shape * BR_DISTORTION_FACTOR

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


def _save_image(path: Path, image: MatLike) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write '{path}'.")


def _output_path(image_path: Path, title: str) -> Path:
    return image_path.with_name(
        f"{image_path.stem}_{title}{image_path.suffix}"
    )


def _display_image_augmentation(image_path: Path) -> None:
    image = _read_image(image_path)
    screen_width, screen_height = retrieve_screen_resolution()
    px = 1 / plt.rcParams["figure.dpi"]
    plt.figure(figsize=(screen_width * px, screen_height * px))
    type_count = len(AUGMENTATION_TYPE)
    nrows = type_count // 2 - (type_count % 2)
    ncols = type_count // 2 + (type_count % 2)
    for idx, augmenter in AUGMENTATION_TYPE.items():
        augmented_image, title = augmenter(image)
        if title != "Original":
            _save_image(_output_path(image_path, title), augmented_image)
        plt.subplot(nrows, ncols, idx + 1)
        plt.imshow(cv2.cvtColor(augmented_image, cv2.COLOR_BGR2RGB))
        plt.title(title)

    plt.tight_layout()
    plt.show()


def _list_image_files(directory: Path) -> list[Path]:
    return sorted(
        [file for file in directory.iterdir() if _is_image(file)],
        key=lambda file: file.name,
    )


def _resolve_folders(path: Path) -> tuple[list[Path], list[Path]]:
    subfolders = sorted(
        [folder for folder in path.iterdir() if folder.is_dir()],
        key=lambda folder: folder.name,
    )
    class_folders = [
        folder for folder in subfolders if len(_list_image_files(folder)) > 0
    ]
    if not class_folders:
        if len(_list_image_files(path)) == 0:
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
    for file in _list_image_files(original_folder):
        shutil.copy2(file, augmented_folder / file.name)


def _augment_and_write_images(
    original_folder: Path,
    augmented_folder: Path,
    count_to_augment: int,
    rng: random.Random,
) -> None:
    file_paths = _list_image_files(original_folder)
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
        image = _read_image(file_path)
        augmented_image, title = augmenter(image)
        output_path = augmented_folder / (
            f"{file_path.stem}_{title}{file_path.suffix}"
        )
        _save_image(output_path, augmented_image)


def _folder_augmentation(path: Path, seed: int) -> int:
    original_folders, augmented_folders = _resolve_folders(path)
    if not original_folders:
        print(f"Error: no image files found in '{path}'.", file=sys.stderr)
        return 1

    folder_image_counts = {
        folder.name: len(_list_image_files(folder))
        for folder in original_folders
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
        if not _is_image(path):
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
