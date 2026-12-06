#!/usr/bin/env python3

import argparse
import sys
from argparse import ArgumentDefaultsHelpFormatter, Namespace
from collections.abc import Callable
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from cv2.typing import MatLike
from plantcv import plantcv as pcv
from tqdm import tqdm

from leaffliction.display import fullscreen_figsize
from leaffliction.images import (
    save_image,
    read_image,
    is_image,
    list_image_files
)
from leaffliction.transformations import (
    transform_analyze,
    transform_blur,
    transform_histogram,
    transform_landmarks,
    transform_mask,
    transform_original,
    transform_roi,
    build_context,
    Context
)

MAX_DISPLAY_SIZE = 1024
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DISPLAY_TITLES = {
    "Original": "Original",
    "Blur": "Gaussian blur",
    "Mask": "Mask",
    "Roi": "Roi objects",
    "Analyze": "Analyze object",
    "Landmarks": "Pseudolandmarks",
    "Histogram": "Color histogram",
}
FLAG_TO_NAME = {
    "blur": "Blur",
    "mask": "Mask",
    "roi": "Roi",
    "analyze": "Analyze",
    "landmarks": "Landmarks",
    "hist": "Histogram",
}


def _fail(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


TRANSFORMATIONS: dict[str, Callable[[Context], MatLike]] = {
    "Blur": transform_blur,
    "Mask": transform_mask,
    "Roi": transform_roi,
    "Analyze": transform_analyze,
    "Landmarks": transform_landmarks,
    "Histogram": transform_histogram,
}
PANELS: dict[str, Callable[[Context], MatLike]] = {
    "Original": transform_original,
    **TRANSFORMATIONS,
}


class _HelpFormatter(
    ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Display leaf image transformations or save them for a folder."
        ),
        formatter_class=_HelpFormatter,
        allow_abbrev=False,
        epilog=(
            "Examples:\n"
            "  Transformation.py 'image (1).JPG'\n"
            "  Transformation.py --src images --dst output\n"
            "  Transformation.py --src images --dst output --mask\n"
            "  Transformation.py 'image (1).JPG' --hist --landmarks"
        ),
    )
    parser.add_argument(
        "image", nargs="?", help="Path to a single leaf image to display."
    )
    parser.add_argument(
        "--src",
        type=Path,
        help="Source directory of leaf images (batch mode).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        help="Destination directory for saved transformations.",
    )
    for flag, name in FLAG_TO_NAME.items():
        parser.add_argument(
            f"--{flag}",
            action="store_true",
            help=f"Select the {DISPLAY_TITLES[name]} transformation.",
        )
    return parser


def _parse_cli() -> Namespace:
    return _build_parser().parse_args()


def _selected_names(args: Namespace) -> list[str]:
    selected = [
        name for flag, name in FLAG_TO_NAME.items() if getattr(args, flag)
    ]
    return selected or list(TRANSFORMATIONS)


def _fit_for_display(image: MatLike) -> MatLike:
    height, width = image.shape[:2]
    scale = min(1.0, MAX_DISPLAY_SIZE / max(height, width))
    if scale >= 1.0:
        return image
    return cv2.resize(
        image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )


def _display_panels(image_path: Path, names: list[str]) -> int:
    ctx = build_context(read_image(image_path))
    figure, axes = plt.subplots(
        2, 4, figsize=fullscreen_figsize(), squeeze=False
    )
    for axis in axes.ravel():
        axis.set_axis_off()
    for axis, name in zip(axes.ravel(), ["Original", *names]):
        panel = _fit_for_display(PANELS[name](ctx))
        if panel.ndim == 2:
            axis.imshow(panel, cmap="gray")
        else:
            axis.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        axis.set_title(DISPLAY_TITLES[name])
    plt.show()
    plt.close(figure)
    return 0


def _process_image(
    source: Path,
    relative: Path,
    destination: Path,
    names: list[str],
) -> None:
    try:
        ctx = build_context(read_image(source))
        folder = destination / relative
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = folder / f"{source.stem}_{name}{source.suffix}"
            save_image(path, TRANSFORMATIONS[name](ctx))
    finally:
        pcv.outputs.clear()


def _collect_images(source: Path) -> list[tuple[Path, Path]]:
    direct = list_image_files(source)
    if direct:
        return [(path, Path(".")) for path in direct]
    return [
        (path, Path(folder.name))
        for folder in sorted(source.iterdir(), key=lambda item: item.name)
        if folder.is_dir()
        for path in list_image_files(folder)
    ]


def _source_images(source: Path) -> list[tuple[Path, Path]] | None:
    if not source.exists():
        _fail(f"'{source}' does not exist.")
        return None
    if not source.is_dir():
        _fail(f"'{source}' is not a directory.")
        return None
    try:
        images = _collect_images(source)
    except OSError as error:
        _fail(str(error))
        return None
    if not images:
        _fail(f"no image files found in '{source}'.")
        return None
    return images


def _prepare_destination(destination: Path) -> bool:
    try:
        destination.mkdir(parents=True, exist_ok=True)
        return True
    except OSError as error:
        _fail(str(error))
        return False


def _batch_mode(source: Path, destination: Path, names: list[str]) -> int:
    images = _source_images(source)
    if images is None:
        return 1
    if not _prepare_destination(destination):
        return 1

    # plt.switch_backend("Agg")
    failed = False
    for source_path, relative in tqdm(images):
        try:
            _process_image(source_path, relative, destination, names)
        except Exception as error:
            failed = True
            print(f"Error: {source_path}: {error}", file=sys.stderr)
    return int(failed)


def _run_single(image: str, args: Namespace, names: list[str]) -> int:
    path = Path(image)
    if not path.exists():
        return _fail(f"'{path}' does not exist.")
    if path.is_dir():
        return _fail(
            f"'{path}' is a directory; use --src/--dst for directories."
        )
    if not is_image(path):
        return _fail(f"'{path}' is not a supported image.")
    if args.src is not None or args.dst is not None:
        return _fail("do not combine an image with --src/--dst.")
    try:
        return _display_panels(path, names)
    except Exception as error:
        return _fail(f"{path}: {error}")


def main() -> int:
    args = _parse_cli()
    pcv.params.debug = None
    names = _selected_names(args)

    if args.image is not None:
        return _run_single(args.image, args, names)
    if args.src is not None:
        if args.dst is None:
            return _fail("--src requires --dst.")
        return _batch_mode(args.src, args.dst, names)

    _build_parser().print_usage(sys.stderr)
    return _fail("provide an image or --src/--dst.")


if __name__ == "__main__":
    sys.exit(main())
