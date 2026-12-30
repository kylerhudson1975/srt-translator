"""1.2.14: 2-line wrapping, gentle condensing, condensed-output artifacts, glossary."""
import unittest

from srt_translator import __version__
from srt_translator.engine import find_model_artifacts, strip_model_artifacts, Translator
from srt_translator.srtfile import fits_two_lines, reflow_two_lines, vlen


class WrapTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "1.2.22")

    def test_balanced_break_when_one_exists(self):
        text = "Please like and subscribe to support the channel and share this video today."
        laid = reflow_two_lines(text)
        lines = laid.split("\n")
        self.assertLessEqual(len(lines), 2)
        self.assertTrue(all(vlen(l) <= 42 for l in lines), laid)
        self.assertTrue(fits_two_lines(text))

    def test_unwrappable_84_char_cue_is_not_treated_as_fitting(self):
        text = "Take a look at this chart showing how\ninformation decays across communication types."
        self.assertFalse(fits_two_lines(text))


class ArtifactTests(unittest.TestCase):
    def test_filler_enough(self):
        for s in [
            "Face-to-face communication conveys more, including language, gestures, and enough.",
            "Her control must be steady, and enough balance too.",
            "Nora can blend or joint together with history and enough perfection.",
            "today's or even these last enough scenarios",
        ]:
            self.assertTrue(find_model_artifacts("", s), s)

    def test_legitimate_enough(self):
        for s in [
            "This humanoid joint system must pack high force and precision into a small enough volume.",
            "Her control must be steady enough,",
            "She's capable enough to host, perform, and interact even.",
        ]:
            self.assertEqual(find_model_artifacts("", s), [], s)

    def test_dollar_artifact(self):
        s = "She's capable enough to host, perform,$and$interact even."
        self.assertTrue(find_model_artifacts("", s))
        cleaned = strip_model_artifacts(s)
        self.assertNotIn("$", cleaned)
        self.assertIn("and", cleaned)


class NameDropTests(unittest.TestCase):
    def test_dropped_channel_names(self):
        t = Translator.__new__(Translator)
        old = "Please like, subscribe, share, and support Mingjing and Diandian."
        new = "Please like, subscribe, share, and donate to support our program."
        self.assertTrue(t._dropped_names(old, new))
        kept = "Please like, subscribe and support Mingjing and Diandian."
        self.assertFalse(t._dropped_names(old, kept))


if __name__ == "__main__":
    unittest.main()
