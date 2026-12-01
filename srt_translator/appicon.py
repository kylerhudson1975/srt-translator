"""App icon files, for the window and the packaged EXE."""
from __future__ import annotations

import os
import sys


def asset_path(name: str) -> str:
    """Path to a file in srt_translator/assets, including inside a frozen EXE."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = os.path.join(sys._MEIPASS, "srt_translator", "assets")
    else:
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    return os.path.join(base, name)


def apply_window_icon(root) -> None:
    """Set the Tk window icon. Keeps a PhotoImage on root so it is not garbage-collected."""
    ico = asset_path("srt_translator.ico")
    png = asset_path("srt_translator.png")
    try:
        if sys.platform == "win32" and os.path.isfile(ico):
            root.iconbitmap(ico)
        if os.path.isfile(png):
            import tkinter as tk
            root._srt_icon_img = tk.PhotoImage(file=png)
            root.iconphoto(True, root._srt_icon_img)
    except Exception:
        pass
