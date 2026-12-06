from tkinter import Tk

from matplotlib import pyplot as plt


def fullscreen_figsize() -> tuple[float, float]:
    win = Tk()
    screen_width = win.winfo_screenwidth()
    screen_height = win.winfo_screenheight()
    win.destroy()
    px = 1 / plt.rcParams["figure.dpi"]

    return (screen_width * px, screen_height * px)
