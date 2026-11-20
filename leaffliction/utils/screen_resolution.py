from tkinter import Tk


def retrieve_screen_resolution() -> tuple[int, int]:
    win = Tk()
    screen_width = win.winfo_screenwidth()
    screen_height = win.winfo_screenheight()
    win.destroy()

    return screen_width, screen_height
