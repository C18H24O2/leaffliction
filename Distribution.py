import matplotlib.pyplot as plt
import numpy as np
import argparse

from argparse import ArgumentDefaultsHelpFormatter, Namespace
from matplotlib.axes import Axes
from pathlib import Path
from leaffliction.utils.screen_resolution import retrieve_screen_resolution


COLORS = [
    "darkred",
    "slategrey",
    "olive",
    "darkgoldenrod"
]


def _parse_cli() -> Namespace:
    arg = argparse.ArgumentParser(
        formatter_class=ArgumentDefaultsHelpFormatter
    )

    arg.add_argument(
        "--images-dir",
        help="Path to the directory containing leaf images.",
        default="./images"
    )

    return arg.parse_args()


def _extract_plant_subfolders(images_dir: str) -> dict[str, list[Path]]:
    plant_subfolders: dict[str, list[Path]] = {}

    for folder in Path(images_dir).iterdir():
        if not folder.is_dir():
            continue
        category = folder.name.split("_")[0]
        plant_subfolders.setdefault(category, []).append(folder)

    return plant_subfolders


def _create_figure(plant_category_count: int) -> np.ndarray:
    screen_width, screen_height = retrieve_screen_resolution()
    px = 1/plt.rcParams['figure.dpi']

    _, axes = plt.subplots(
        nrows=plant_category_count, ncols=2,
        figsize=(screen_width*px, screen_height*px)
    )

    return axes


def _display_pie_chart(ax: Axes, distribution: list[int], plant_category: str):
    ax.set_title(f"{plant_category} Pie Chart")
    ax.pie(
        distribution, autopct="%1.1f%%",
        colors=COLORS
    )


def _display_bar_chart(
    ax: Axes, distribution: list[int],
    subfolders: list[Path], plant_category: str
):
    ax.set_title(f"{plant_category} Bar Chart")
    ax.bar(
        [subfolder.name for subfolder in subfolders if subfolder.is_dir()],
        distribution,
        color=COLORS
    )


def _display_charts(plant_subfolders: dict[str, list[Path]]):
    axes: np.ndarray = _create_figure(len(plant_subfolders))
    for idx, (plant_category, subfolders) in enumerate(
        plant_subfolders.items()
    ):
        distribution: list[int] = [
            sum(
                1
                for file in subfolder.iterdir() if file.is_file()
            ) for subfolder in subfolders if subfolder.is_dir()
        ]
        _display_pie_chart(
            axes[idx][0], distribution, plant_category
        )
        _display_bar_chart(
            axes[idx][1], distribution, subfolders, plant_category
        )
    plt.tight_layout()
    plt.show()


def main():
    args = _parse_cli()

    plant_subfolders: dict[str, list[Path]] = _extract_plant_subfolders(
        args.images_dir
    )
    _display_charts(plant_subfolders)


if __name__ == "__main__":
    main()
