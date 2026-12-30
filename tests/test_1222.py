
"""Window position memory added in 1.2.22."""
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from srt_translator import config, windowstate


class FakeRoot:
    def __init__(self, geom="800x700+100+80", state="normal"):
        self.geom = geom
        self.st = state
        self.protocol_handler = None
        self.destroyed = False

    def update_idletasks(self): pass
    def geometry(self, value=None):
        if value is not None:
            self.geom = value
        return self.geom
    def wm_geometry(self): return self.geom
    def state(self, value=None):
        if value is not None:
            self.st = value
        return self.st
    def winfo_screenwidth(self): return 1920
    def winfo_screenheight(self): return 1080
    def winfo_reqwidth(self): return 800
    def winfo_reqheight(self): return 700
    def winfo_ismapped(self): return self.st != "iconic"
    def bind(self, *args, **kwargs): pass
    def protocol(self, name, fn): self.protocol_handler = fn
    def destroy(self): self.destroyed = True


class WindowMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "config.json")
        self.patches = [
            mock.patch.object(config, "config_dir", return_value=self.tmp.name),
            mock.patch.object(config, "config_path", return_value=self.path),
            mock.patch.object(windowstate, "monitor_rects",
                              return_value=[(0, 0, 1920, 1080), (-1280, 0, 0, 1024)]),
        ]
        for p in self.patches:
            p.start()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"last_language": "ja", "ollama_batch_size": 12}, f)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def launch(self):
        root = FakeRoot()
        app = types.SimpleNamespace(cfg=config.load_config())
        return root, windowstate.WindowMemory(root, app)

    def test_save_on_close_and_restore(self):
        root, mem = self.launch()
        root.geom = "900x720+240+130"
        root.protocol_handler()
        self.assertTrue(root.destroyed)
        cfg = config.load_config()
        self.assertEqual(cfg["window"], {"width": 900, "height": 720, "x": 240, "y": 130, "maximized": False})
        self.assertEqual(cfg["last_language"], "ja")
        config.save_config(cfg)
        again, _ = self.launch()
        self.assertEqual(again.geom, "900x720+240+130")
        self.assertEqual(again.st, "normal")

    def test_maximized_keeps_normal_size(self):
        root, mem = self.launch()
        root.geom = "900x720+240+130"
        mem._configure(types.SimpleNamespace(widget=root))
        root.st = "zoomed"
        root.geom = "1920x1040+0+0"
        mem.close()
        cfg = config.load_config()
        self.assertTrue(cfg["window"]["maximized"])
        self.assertEqual(cfg["window"]["width"], 900)
        again, _ = self.launch()
        self.assertEqual(again.st, "zoomed")
        self.assertEqual(again.geom, "900x720+240+130")

    def test_negative_coordinates_on_secondary_monitor(self):
        root, mem = self.launch()
        root.geom = "800x700+-1200+40"
        mem.close()
        again, _ = self.launch()
        self.assertEqual(again.geom, "800x700+-1200+40")

    def test_offscreen_falls_back_to_center(self):
        config.save_window({"width": 900, "height": 720, "x": 5000, "y": 4000, "maximized": True})
        root, _ = self.launch()
        self.assertEqual(root.geom, "800x700+560+190")
        self.assertEqual(root.st, "normal")

    def test_first_launch_keeps_existing_placement(self):
        root, _ = self.launch()
        self.assertEqual(root.geom, "800x700+100+80")

    def test_invalid_saved_data_falls_back(self):
        config.save_window({"width": "bad"})
        root, _ = self.launch()
        self.assertEqual(root.geom, "800x700+560+190")


if __name__ == "__main__":
    unittest.main()
