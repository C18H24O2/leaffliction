#!/usr/bin/env python3

import argparse
import sys
from argparse import ArgumentDefaultsHelpFormatter, Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import matplotlib.pyplot as plt
import numpy as np
from cv2.typing import MatLike
from plantcv import plantcv as pcv
from tqdm import tqdm

from leaffliction.utils.screen_resolution import retrieve_screen_resolution


BLUR_KSIZE = (5, 5)
BLUR_THRESHOLD = 128
MIN_COVERAGE = 5.0
MAX_COVERAGE = 95.0
MIN_OBJECT_FRACTION = 0.002
LANDMARK_COUNT = 20
LANDMARK_RADIUS = 3
CONTOUR_THICKNESS = 2
ROI_THICKNESS = 2
MAX_DISPLAY_SIZE = 1024
BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
MAGENTA = (255, 0, 255)
ORANGE = (0, 165, 255)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
GREEN_HUE_MIN = 35
GREEN_HUE_MAX = 85
DARK_VALUE_MAX = 25
LESION_MIN_AREA = 20
RED = (0, 0, 255)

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
HISTOGRAM_CHANNELS = (
    ("blue", "blue", "blue"),
    ("blue-yellow", "blue_yellow", "yellow"),
    ("green", "green", "green"),
    ("green-magenta", "green_magenta", "magenta"),
    ("hue", "hue", "blueviolet"),
    ("lightness", "lightness", "dimgray"),
    ("red", "red", "red"),
    ("saturation", "saturation", "cyan"),
    ("value", "value", "orange"),
)


@dataclass
class Context:
    image: MatLike
    blurred: MatLike
    mask: MatLike


def _fail(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def _list_image_files(directory: Path) -> list[Path]:
    return sorted(
        (file for file in directory.iterdir() if _is_image(file)),
        key=lambda file: file.name,
    )


def _load_image(path: Path) -> MatLike:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not read image")
    return image


def _remove_small_objects(mask: MatLike) -> MatLike:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    min_area = max(1, int(mask.size * MIN_OBJECT_FRACTION))
    cleaned = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == index] = 255
    return cleaned


def _otsu_mask(channel: MatLike) -> MatLike:
    _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return pcv.fill_holes(_remove_small_objects(mask))


def _usable(mask: MatLike) -> bool:
    coverage = cv2.countNonZero(mask) / mask.size * 100
    return MIN_COVERAGE <= coverage <= MAX_COVERAGE


def _binary_mask(image: MatLike) -> MatLike:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    masks = (_otsu_mask(lab[:, :, 2]), _otsu_mask(hsv[:, :, 1]))
    return next((mask for mask in masks if _usable(mask)), masks[0])


def _build_context(image: MatLike) -> Context:
    binary = _binary_mask(image)
    blurred = pcv.gaussian_blur(binary, ksize=BLUR_KSIZE)
    _, mask = cv2.threshold(blurred, BLUR_THRESHOLD, 255, cv2.THRESH_BINARY)
    return Context(image=image, blurred=blurred, mask=mask)


def _mask_bbox(mask: MatLike) -> tuple[int, int, int, int]:
    points = cv2.findNonZero(mask)
    if points is None:
        return 0, 0, mask.shape[1], mask.shape[0]
    return cv2.boundingRect(points)


def _transform_original(ctx: Context) -> MatLike:
    return ctx.image


def _transform_blur(ctx: Context) -> MatLike:
    return ctx.blurred


def _transform_mask(ctx: Context) -> MatLike:
    return pcv.apply_mask(ctx.image, ctx.mask, mask_color="white")


def _lesion_mask(ctx: Context) -> MatLike:
    hsv = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2HSV)
    hue, _, value = cv2.split(hsv)

    leaf = cv2.erode(ctx.mask, np.ones((5, 5), np.uint8), iterations=2)

    not_green = (hue < GREEN_HUE_MIN) | (hue > GREEN_HUE_MAX)
    dark = value < DARK_VALUE_MAX
    lesions = (((not_green | dark) & (leaf > 0)) * 255).astype(np.uint8)

    lesions = cv2.morphologyEx(lesions, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lesions = cv2.morphologyEx(lesions, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(lesions, 8)
    cleaned = np.zeros_like(lesions)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= LESION_MIN_AREA:
            cleaned[labels == i] = 255
    return cleaned


def _transform_roi(ctx: Context) -> MatLike:
    output = ctx.image.copy()
    lesions = _lesion_mask(ctx)

    healthy = cv2.bitwise_and(ctx.mask, cv2.bitwise_not(lesions))
    output[healthy > 0] = GREEN
    output[lesions > 0] = RED

    left, top, width, height = _mask_bbox(ctx.mask)
    cv2.rectangle(
        output,
        (left, top),
        (left + width - 1, top + height - 1),
        BLUE,
        ROI_THICKNESS,
    )
    return output


def _transform_analyze(ctx: Context) -> MatLike:
    output = ctx.image.copy()
    contours, _ = cv2.findContours(ctx.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return output
    cv2.drawContours(output, contours, -1, BLUE, CONTOUR_THICKNESS)
    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(output, [cv2.convexHull(largest)], -1, MAGENTA, 1)
    left, top, width, height = cv2.boundingRect(largest)
    cv2.rectangle(output, (left, top), (left + width, top + height), MAGENTA, 1)
    moments = cv2.moments(largest)
    if moments["m00"]:
        center = (
            int(moments["m10"] / moments["m00"]),
            int(moments["m01"] / moments["m00"]),
        )
        cv2.circle(output, center, 4, MAGENTA, -1)
        cv2.drawMarker(output, center, MAGENTA, cv2.MARKER_CROSS, 16, 1)
    return output


def _transform_landmarks(ctx: Context) -> MatLike:
    output = ctx.image.copy()
    if cv2.countNonZero(ctx.mask) == 0:
        return output
    left, top, width, height = _mask_bbox(ctx.mask)
    columns = np.unique(np.linspace(left, left + width - 1, LANDMARK_COUNT).astype(int))
    for column in columns:
        rows = np.flatnonzero(ctx.mask[:, column])
        if rows.size == 0:
            continue
        for row, color in zip(
            (rows[0], rows[rows.size // 2], rows[-1]),
            (BLUE, ORANGE, MAGENTA),
        ):
            point = (int(column), int(row))
            cv2.circle(output, point, LANDMARK_RADIUS, color, -1)
    return output


def _histogram_series(ctx: Context) -> list[tuple[str, str, np.ndarray]]:
    selected = ctx.mask > 0
    if not selected.any():
        return [
            (label, color, np.empty(0, np.uint8))
            for label, _, color in HISTOGRAM_CHANNELS
        ]
    blue, green, red = cv2.split(ctx.image)
    hsv = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2LAB)
    hue = (hsv[:, :, 0].astype(np.uint16) * 255 // 179).astype(np.uint8)
    channels = {
        "blue": blue,
        "green": green,
        "red": red,
        "lightness": lab[:, :, 0],
        "green_magenta": lab[:, :, 1],
        "blue_yellow": lab[:, :, 2],
        "hue": hue,
        "saturation": hsv[:, :, 1],
        "value": hsv[:, :, 2],
    }
    return [
        (label, color, channels[key][selected])
        for label, key, color in HISTOGRAM_CHANNELS
    ]


def _histogram_figure(ctx: Context) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6, 4), dpi=100)
    for label, color, data in _histogram_series(ctx):
        counts = np.bincount(data, minlength=256)
        proportions = counts / data.size * 100 if data.size else counts
        axis.plot(
            np.arange(256),
            proportions,
            color=color,
            label=label,
            linewidth=1,
        )
    axis.set_xlim(0, 255)
    axis.set_xlabel("Pixel intensity")
    axis.set_ylabel("Proportion of pixels (%)")
    axis.set_title("Color histogram")
    axis.legend(loc="upper right", fontsize="small")
    figure.tight_layout()
    return figure


def _transform_histogram(ctx: Context) -> MatLike:
    figure = _histogram_figure(ctx)
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(figure)
    return cv2.cvtColor(rgba, cv2.COLOR_RGB2BGR)


TRANSFORMATIONS: dict[str, Callable[[Context], MatLike]] = {
    "Blur": _transform_blur,
    "Mask": _transform_mask,
    "Roi": _transform_roi,
    "Analyze": _transform_analyze,
    "Landmarks": _transform_landmarks,
    "Histogram": _transform_histogram,
}
PANELS: dict[str, Callable[[Context], MatLike]] = {
    "Original": _transform_original,
    **TRANSFORMATIONS,
}


class _HelpFormatter(
    ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Display leaf image transformations or save them for a folder."),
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
    selected = [name for flag, name in FLAG_TO_NAME.items() if getattr(args, flag)]
    return selected or list(TRANSFORMATIONS)


def _screen_figsize() -> tuple[float, float]:
    width, height = retrieve_screen_resolution()
    pixels_per_inch = 1 / plt.rcParams["figure.dpi"]
    return width * pixels_per_inch, height * pixels_per_inch


def _fit_for_display(image: MatLike) -> MatLike:
    height, width = image.shape[:2]
    scale = min(1.0, MAX_DISPLAY_SIZE / max(height, width))
    if scale >= 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _display_panels(image_path: Path, names: list[str]) -> int:
    ctx = _build_context(_load_image(image_path))
    figure, axes = plt.subplots(2, 4, figsize=_screen_figsize(), squeeze=False)
    for axis in axes.ravel():
        axis.set_axis_off()
    for axis, name in zip(axes.ravel(), ["Original", *names]):
        panel = _fit_for_display(PANELS[name](ctx))
        if panel.ndim == 2:
            axis.imshow(panel, cmap="gray")
        else:
            axis.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        axis.set_title(DISPLAY_TITLES[name])
    figure.tight_layout()
    plt.show()
    plt.close(figure)
    return 0


def _save_image(path: Path, image: MatLike) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write '{path}'.")


def _process_image(
    source: Path,
    relative: Path,
    destination: Path,
    names: list[str],
) -> None:
    try:
        ctx = _build_context(_load_image(source))
        folder = destination / relative
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = folder / f"{source.stem}_{name}{source.suffix}"
            _save_image(path, TRANSFORMATIONS[name](ctx))
    finally:
        pcv.outputs.clear()


def _collect_images(source: Path) -> list[tuple[Path, Path]]:
    direct = _list_image_files(source)
    if direct:
        return [(path, Path(".")) for path in direct]
    return [
        (path, Path(folder.name))
        for folder in sorted(source.iterdir(), key=lambda item: item.name)
        if folder.is_dir()
        for path in _list_image_files(folder)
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
        return _fail(f"'{path}' is a directory; use --src/--dst for directories.")
    if not _is_image(path):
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
