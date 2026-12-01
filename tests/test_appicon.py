"""App icon assets and helper."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt_translator.appicon import asset_path


def ico_sizes(path):
    """Return the (width, height) list from an ICO directory (0 means 256)."""
    with open(path, "rb") as f:
        reserved, kind, count = struct.unpack("<HHH", f.read(6))
        if reserved != 0 or kind != 1 or count < 1:
            raise ValueError("not an ICO file")
        sizes = []
        for _ in range(count):
            w, h = f.read(2)
            f.read(14)  # rest of the directory entry
            sizes.append((256 if w == 0 else w, 256 if h == 0 else h))
        return sizes


class AppIconTests(unittest.TestCase):
    def test_ico_exists_and_has_small_and_large_sizes(self):
        path = asset_path("srt_translator.ico")
        self.assertTrue(os.path.isfile(path), path)
        sizes = set(ico_sizes(path))
        for needed in ((16, 16), (32, 32), (48, 48), (256, 256)):
            self.assertIn(needed, sizes)

    def test_png_is_present(self):
        path = asset_path("srt_translator.png")
        self.assertTrue(os.path.isfile(path), path)
        with open(path, "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

    def test_gui_applies_the_icon(self):
        gui = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "srt_translator", "gui.py")
        with open(gui, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("apply_window_icon(root)", src)


if __name__ == "__main__":
    unittest.main()
