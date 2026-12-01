#!/usr/bin/env python3

import argparse
import sys

from argparse import ArgumentDefaultsHelpFormatter, Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from leaffliction.utils.screen_resolution import retrieve_screen_resolution


COLORS = [
    "darkred",
    "slategrey",
    "olive",
    "darkgoldenrod",
    "steelblue",
    "forestgreen",
    "darkorange",
    "mediumpurple",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _parse_cli() -> Namespace:
    arg = argparse.ArgumentParser(
        description="Display class distribution charts for leaf images.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    arg.add_argument(
        "directory",
        help="Path to a plant directory or a directory containing plants.",
    )

    return arg.parse_args()


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def _count_images(directory: Path) -> int:
    return sum(1 for file in directory.iterdir() if _is_image(file))


def _image_subfolders(directory: Path) -> list[Path]:
    return sorted(
        [
            folder
            for folder in directory.iterdir()
            if folder.is_dir() and _count_images(folder) > 0
        ],
        key=lambda folder: folder.name,
    )


def _extract_plant_subfolders(directory: Path) -> dict[str, list[Path]]:
    subfolders = sorted(
        [folder for folder in directory.iterdir() if folder.is_dir()],
        key=lambda folder: folder.name,
    )
    if not subfolders:
        return {}

    class_folders = [
        folder for folder in subfolders if _count_images(folder) > 0
    ]
    if class_folders:
        plant_subfolders: dict[str, list[Path]] = {}
        for folder in class_folders:
            category = folder.name.split("_")[0]
            plant_subfolders.setdefault(category, []).append(folder)
        return dict(sorted(plant_subfolders.items()))

    nested_subfolders: dict[str, list[Path]] = {}
    for folder in subfolders:
        image_folders = _image_subfolders(folder)
        if image_folders:
            nested_subfolders[folder.name] = image_folders
    return dict(sorted(nested_subfolders.items()))


def _create_figure(plant_category_count: int) -> np.ndarray:
    screen_width, screen_height = retrieve_screen_resolution()
    px = 1 / plt.rcParams["figure.dpi"]

    _, axes = plt.subplots(
        nrows=plant_category_count,
        ncols=2,
        figsize=(screen_width * px, screen_height * px),
        squeeze=False,
    )

    return axes


def _display_pie_chart(ax: Axes, distribution: list[int], labels: list[str],
                       plant_category: str):
    ax.set_title(f"{plant_category} class distribution")
    ax.pie(distribution, labels=labels, autopct="%1.1f%%", colors=COLORS)


def _display_bar_chart(ax: Axes, distribution: list[int], labels: list[str],
                       plant_category: str):
    ax.set_title(f"{plant_category} class distribution")
    ax.bar(labels, distribution, color=COLORS)
    ax.tick_params(axis="x", rotation=20)


def _display_charts(plant_subfolders: dict[str, list[Path]]):
    axes = _create_figure(len(plant_subfolders))
    for idx, (plant_category, subfolders) in enumerate(
        plant_subfolders.items()
    ):
        labels = [subfolder.name for subfolder in subfolders]
        distribution = [_count_images(subfolder) for subfolder in subfolders]
        _display_pie_chart(axes[idx, 0], distribution, labels, plant_category)
        _display_bar_chart(axes[idx, 1], distribution, labels, plant_category)
    plt.tight_layout()
    plt.show()


def main() -> int:
    args = _parse_cli()
    directory = Path(args.directory)

    if not directory.exists():
        print(f"Error: '{directory}' does not exist.", file=sys.stderr)
        return 1
    if not directory.is_dir():
        print(f"Error: '{directory}' is not a directory.", file=sys.stderr)
        return 1

    plant_subfolders = _extract_plant_subfolders(directory)
    if not plant_subfolders:
        print(
            f"Error: no image subfolders found in '{directory}'.",
            file=sys.stderr,
        )
        return 1

    _display_charts(plant_subfolders)
    return 0


if __name__ == "__main__":
    sys.exit(main())
