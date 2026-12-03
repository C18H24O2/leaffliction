from pathlib import Path

import cv2
from cv2.typing import MatLike
from plantcv import plantcv as pcv

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_image(path: str):
    img, _, _ = pcv.readimage(filename=path)
    return img


def save_image(path: Path, image: MatLike) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write '{path}'.")


def read_image(image_path: Path) -> MatLike:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"File '{image_path}' was not found.")
    return image


def image_subfolders(directory: Path) -> list[Path]:
    return sorted(
        [
            folder
            for folder in directory.iterdir()
            if folder.is_dir() and count_images(folder) > 0
        ],
        key=lambda folder: folder.name,
    )


def list_image_files(directory: Path) -> list[Path]:
    return sorted(
        [file for file in directory.iterdir() if is_image(file)],
        key=lambda file: file.name,
    )


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def count_images(directory: Path) -> int:
    return sum(1 for file in directory.iterdir() if is_image(file))
