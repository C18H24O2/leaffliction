import matplotlib.pyplot as plt

from tkinter import Tk
from matplotlib.axes import Axes
from pathlib import Path

import numpy as np
from src.parsing.parse_cli import parse_cli


COLORS = [
    "darkred",
    "slategrey",
    "olive",
    "darkgoldenrod"
]


def _extract_plant_subfolders(images_dir: str) -> dict[str, list[Path]]:
    plant_subfolders: dict[str, list[Path]] = {}

    for folder in Path(images_dir).iterdir():
        if not folder.is_dir():
            continue
        category = folder.name.split("_")[0]
        plant_subfolders.setdefault(category, []).append(folder)

    return plant_subfolders


def _create_figure(plant_category_count: int) -> np.ndarray:
    win = Tk()
    screen_width = win.winfo_screenwidth()
    screen_height = win.winfo_screenheight()
    win.destroy()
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
    plt.show()


def main():
    args = parse_cli()

    plant_subfolders: dict[str, list[Path]] = _extract_plant_subfolders(
        args.images_dir
    )
    _display_charts(plant_subfolders)


if __name__ == "__main__":
    main()
