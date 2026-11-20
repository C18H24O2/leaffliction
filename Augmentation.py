import argparse
from pathlib import Path
import random
import sys
import cv2
import numpy as np

from argparse import ArgumentDefaultsHelpFormatter, Namespace
from cv2.typing import MatLike
from matplotlib import pyplot as plt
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


def _parse_cli() -> Namespace:
    arg = argparse.ArgumentParser(
        formatter_class=ArgumentDefaultsHelpFormatter
    )

    arg.add_argument(
        "path",
        help=(
            "Either an image file path or a directoryfolder."
            "If an image is provided, the program will display "
            "the transformations for the image."
            "If a folder is provided, the program will create "
            "a new directory containing original and augmented images."
        ),
        default="./images"
    )

    return arg.parse_args()


def _read_image(image_path: Path) -> MatLike:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"File `{image_path}` was not found.")
    return image


def _no_augmentation(image: MatLike) -> tuple[MatLike, str]:
    return (
        image,
        "Original"
    )


def _flip(image: MatLike) -> tuple[MatLike, str]:
    return (
        cv2.flip(image, 0),
        "Flipped"
    )


def _rotate(image: MatLike) -> tuple[MatLike, str]:
    return (
        cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
        "Rotated"
    )


def _blur(image: MatLike) -> tuple[MatLike, str]:
    return (
        cv2.blur(image, BLURRED_KSIZE),
        "Blurred"
    )


def _illumination(image: MatLike) -> tuple[MatLike, str]:
    return (
        cv2.convertScaleAbs(
            image,
            alpha=ILLUMNATION_ALPHA,
            beta=ILLUMNATION_BETA
        ),
        "Illuminated"
    )


def _crop(image: MatLike) -> tuple[MatLike, str]:
    height = image.shape[0]
    width = image.shape[1]
    width_crop = width // X_CROP_FACTOR
    height_crop = height // Y_CROP_FACTOR

    return image[
        height_crop:height - height_crop,
        width_crop:width - width_crop
    ], "Cropped"


def _distortion(image: MatLike) -> tuple[MatLike, str]:
    new_shape = (image.shape[1], image.shape[0])
    image_2d_shape = np.array(new_shape)
    width = image_2d_shape[0]
    height = image_2d_shape[1]
    tl = image_2d_shape * TL_DISTORTION_FACTOR
    bl = image_2d_shape * BL_DISTORTION_FACTOR
    tr = image_2d_shape * TR_DISTORTION_FACTOR
    br = image_2d_shape * BR_DISTORTION_FACTOR

    pt1 = np.array(
        [tl, bl, tr, br],
        dtype=np.float32
    )
    pt2 = np.array(
        [[0, 0], [0, height], [width, 0], [width, height]],
        dtype=np.float32
    )

    matrix = cv2.getPerspectiveTransform(pt2, pt1)
    distorted_image = cv2.warpPerspective(image, matrix, new_shape)

    return distorted_image, "Distorted"


AUGMENTATION_TYPE = {
    0: _no_augmentation,
    1: _flip,
    2: _rotate,
    3: _blur,
    4: _illumination,
    5: _crop,
    6: _distortion
}


def _display_image_augmentation(image_path: Path):
    image = _read_image(image_path)
    screen_width, screen_height = retrieve_screen_resolution()
    px = 1/plt.rcParams['figure.dpi']
    plt.figure(figsize=(screen_width*px, screen_height*px))
    type_count = len(AUGMENTATION_TYPE)
    nrows = type_count // 2 - (type_count % 2)
    ncols = type_count // 2 + (type_count % 2)
    for idx, augmenter in AUGMENTATION_TYPE.items():
        augmented_image, title = augmenter(image)
        plt.subplot(nrows, ncols, idx + 1)
        plt.imshow(augmented_image)
        plt.title(title)

    plt.show()


def _create_augmented_folder(path: Path) -> tuple[list[Path], list[Path]]:
    original_folders: list[Path] = []
    augmented_folders: list[Path] = []
    for folder in path.iterdir():
        if folder.is_dir():
            augmented_folder = Path("augmented_directory") / folder.name
            augmented_folders.append(augmented_folder)
            augmented_folder.mkdir(parents=True, exist_ok=True)
            original_folders.append(folder)

    if len(original_folders) == 0:
        original_folders = [path]
    if len(augmented_folders) == 0:
        augmented_folders = [Path("augmented_directory") / path.name]
        augmented_folders[0].mkdir(parents=True, exist_ok=True)

    return (original_folders, augmented_folders)


def _get_folder_image_counts(original_folders: list[Path]) -> dict[str, int]:
    folder_image_counts: dict[str, int] = {}
    for folder in original_folders:
        count = sum(1 for file in folder.iterdir() if file.is_file())
        folder_image_counts[folder.name] = count
    return folder_image_counts


def _copy_files(original_folder: Path, augmented_folder: Path):
    for file in original_folder.iterdir():
        if file.is_file():
            file.copy_into(augmented_folder)


def _augment_and_write_images(
    original_folder: Path,
    augmented_folder: Path,
    random_indexes: list[int]
):
    file_paths = [
        file for file in original_folder.iterdir() if file.is_file()
    ]
    for random_idx in random_indexes:
        for augmenter_idx, augmenter in AUGMENTATION_TYPE.items():
            if augmenter_idx == 0:
                continue
            image = _read_image(file_paths[random_idx])
            augmented_image, type = augmenter(image)
            augmented_filepath = (
                augmented_folder
                / f"{type.lower()}_{file_paths[random_idx].name}"
            )
            cv2.imwrite(augmented_filepath, augmented_image)


def _folder_augmentation(path: Path):
    original_folders, augmented_folders = _create_augmented_folder(path)
    folder_image_counts = _get_folder_image_counts(original_folders)
    augmented_lower_bound = min(folder_image_counts.values()) * 7

    for original_folder, augmented_folder in zip(
        original_folders, augmented_folders
    ):
        _copy_files(original_folder, augmented_folder)
        image_counts = folder_image_counts[original_folder.name]
        if image_counts > augmented_lower_bound:
            count_to_augment = 0
        else:
            count_to_augment = (augmented_lower_bound - image_counts) // 6
        random_indexes = random.sample(
            range(image_counts),
            k=count_to_augment
        )
        _augment_and_write_images(
            original_folder, augmented_folder,
            random_indexes
        )


def main():
    args = _parse_cli()

    path = Path(args.path)
    if path.is_file():
        _display_image_augmentation(path)
    elif path.is_dir():
        _folder_augmentation(path)
        pass


if __name__ == "__main__":
    main()
