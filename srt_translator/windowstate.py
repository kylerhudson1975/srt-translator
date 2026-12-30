
"""Remember and restore the main window's position, size and maximized state."""
import ctypes
import re
import sys

from .config import save_window

_GEOM = re.compile(r"^(\d+)x(\d+)([+-]-?\d+)([+-]-?\d+)$")


def parse_geometry(text):
    m = _GEOM.match(text or "")
    if not m:
        return None

    def coord(s):
        return -int(s[1:]) if s.startswith("-") else int(s[1:])

    w, h, x, y = m.groups()
    return {"width": int(w), "height": int(h), "x": coord(x), "y": coord(y)}


def format_geometry(width, height, x, y):
    # "+-100" is an absolute negative coordinate in Tk; "-100" is relative to the right edge.
    return f"{int(width)}x{int(height)}+{int(x)}+{int(y)}"


def monitor_rects(root):
    """Return (left, top, right, bottom) for every connected monitor."""
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes
            rects = []
            proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                                           ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

            def callback(hmon, hdc, rect, data):
                r = rect.contents
                rects.append((r.left, r.top, r.right, r.bottom))
                return 1

            user32 = ctypes.windll.user32
            fn = user32.EnumDisplayMonitors
            fn.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), proc_type, wintypes.LPARAM]
            fn.restype = wintypes.BOOL
            cb = proc_type(callback)
            fn(None, None, cb, 0)
            if rects:
                return rects
        except Exception:
            pass
    return [(0, 0, root.winfo_screenwidth(), root.winfo_screenheight())]


def valid_window(saved):
    if not isinstance(saved, dict):
        return False
    for k in ("width", "height", "x", "y"):
        v = saved.get(k)
        if not isinstance(v, int) or isinstance(v, bool):
            return False
    return saved["width"] > 0 and saved["height"] > 0


def on_any_monitor(saved, monitors):
    left, top = saved["x"], saved["y"]
    right, bottom = left + saved["width"], top + saved["height"]
    for ml, mt, mr, mb in monitors:
        if min(right, mr) > max(left, ml) and min(bottom, mb) > max(top, mt):
            return True
    return False


class WindowMemory:
    def __init__(self, root, app):
        self.root = root
        self.app = app
        self.normal = None
        self.maximized = False
        saved = app.cfg.get("window")
        root.update_idletasks()
        if saved is not None:
            if valid_window(saved) and on_any_monitor(saved, monitor_rects(root)):
                width = max(740, saved["width"])
                height = max(640, saved["height"])
                root.geometry(format_geometry(width, height, saved["x"], saved["y"]))
                self.normal = {"width": width, "height": height, "x": saved["x"], "y": saved["y"]}
                if saved.get("maximized"):
                    try:
                        root.state("zoomed")
                        self.maximized = True
                    except Exception:
                        pass
            else:
                width = min(max(740, root.winfo_reqwidth()), max(740, root.winfo_screenwidth()))
                height = min(max(640, root.winfo_reqheight()), max(640, root.winfo_screenheight()))
                x = max(0, (root.winfo_screenwidth() - width) // 2)
                y = max(0, (root.winfo_screenheight() - height) // 2)
                root.geometry(format_geometry(width, height, x, y))
        root.bind("<Configure>", self._configure, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _capture(self):
        state = self.root.state()
        if state == "normal":
            g = parse_geometry(self.root.wm_geometry())
            if g and self.root.winfo_ismapped():
                self.normal = g
            self.maximized = False
        elif state == "zoomed":
            self.maximized = True

    def _configure(self, event):
        if event.widget is self.root:
            try:
                self._capture()
            except Exception:
                pass

    def save(self):
        try:
            self._capture()
            if self.normal is None:
                return
            data = dict(self.normal)
            data["maximized"] = bool(self.maximized)
            save_window(data)
            self.app.cfg["window"] = data
        except Exception:
            pass

    def close(self):
        self.save()
        self.root.destroy()
