"""1.2.14: model chatter, garbled filler, key recovery, 2-line layout, CJK batches."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srt_translator import __version__
from srt_translator.engine import (
    Options, Translator, find_model_artifacts, recover_reply_keys, split_long_cues,
    strip_model_artifacts,
)
from srt_translator.prompts import language_clause
from srt_translator.providers import MockProvider
from srt_translator.srtfile import Cue, reflow_two_lines, timing_line

CUE149 = ('Under the waym an end-to-end training of a single large enough model can understands '
          'users eyes contact or looks? let me check. "full duplex" () refers to twoway '
          'interaction like talking back and forth directly.')


class TestArtifacts(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "1.2.22")

    def test_meta_commentary_detected(self):
        self.assertTrue(find_model_artifacts("", CUE149))
        self.assertTrue(find_model_artifacts("", "The answer is simple. Let me refine this while keeping context."))
        self.assertTrue(find_model_artifacts("", "Nora even able ors enough to (implied) maybe remembering you"))

    def test_enough_artifacts_detected(self):
        for s in [
            "there isn't a single able enough robot on the market...",
            "to provide us enough way or mimic face-to-face communication.",
            "or thick enough lattices, and its face is made of skin.",
            "understanding way enoughs certain semantics,",
            "the wayto first wayto our first giant idol Nora's global tour has officially begun.",
        ]:
            self.assertTrue(find_model_artifacts("", s), s)

    def test_legitimate_enough_not_flagged(self):
        for s in [
            "Her control must be steady enough,",
            "and her balance enough too.",
            "a robot would either fail to bend enough, or",
            "I've had enough.",
            "Let's see how she performed.",
            "Is that enough? Let me know.",
            "Next, let me introduce Nora.",
            "The rope is thick enough to hold.",
        ]:
            self.assertEqual(find_model_artifacts("", s), [], s)

    def test_fallback_removes_chatter(self):
        out = strip_model_artifacts(CUE149)
        self.assertNotIn("let me check", out)
        self.assertNotIn("refers to", out)
        self.assertNotIn("()", out)
        self.assertNotIn("waym", out)

    def test_key_recovery(self):
        group = list(range(144, 156))
        got = recover_reply_keys({"14serf": "x", "145": "a", "150": "b"}, group)
        self.assertEqual(got.get("145"), "a")
        self.assertNotIn("14serf", got)
        echoed = recover_reply_keys({"revise": {"145": {"src": "a", "draft": "b"}}}, group)
        self.assertFalse(echoed.get("145"))
        # Ambiguous prefix is not guessed.
        self.assertEqual(recover_reply_keys({"14und_to_end": "x"}, group), {})


class TestLayout(unittest.TestCase):
    def test_long_cue_is_two_lines(self):
        s = ("Please like, subscribe, share, and support Mingjing and Diandian. We also hope these "
             "productivity gains will lead to higher incomes and a lighter workload, making "
             "everyone's material lives even more prosperous.")
        out = reflow_two_lines(s)
        self.assertLessEqual(len(out.split("\n")), 2)
        self.assertEqual(" ".join(out.split()), s)

    def test_short_and_dialogue_unchanged(self):
        self.assertEqual(reflow_two_lines("Short line"), "Short line")
        self.assertEqual(reflow_two_lines("- Do you love me?\n- Of course, silly."), "- Do you love me?\n- Of course, silly.")

    def test_build_cues_never_exceeds_two_lines(self):
        tr = Translator(MockProvider(), Options(refine=False, split_long_cues=False))
        long = " ".join(["word"] * 60)
        tr._cues = [Cue("1", timing_line(0, 8000), "source", 0, 8000)]
        tr.results = {0: long}
        out = tr.build_cues()
        self.assertEqual(len(out), 1)
        self.assertLessEqual(len(out[0].text.split("\n")), 2)
        self.assertEqual(out[0].timing, timing_line(0, 8000))
        self.assertEqual(out[0].number, "1")

    def test_split_is_opt_in(self):
        self.assertTrue(Options().split_long_cues)
        cues = [Cue("1", timing_line(0, 8000), " ".join(["word"] * 40), 0, 8000),
                Cue("2", timing_line(8000, 9000), "Short.", 8000, 9000)]
        out = split_long_cues(cues)
        self.assertGreater(len(out), 2)
        self.assertEqual([c.number for c in out], [str(i) for i in range(1, len(out) + 1)])
        self.assertEqual(out[0].start_ms, 0)
        self.assertEqual(out[-2].end_ms, 8000)


class TestBatches(unittest.TestCase):
    def test_cjk_batches_respect_character_budget(self):
        tr = Translator(MockProvider(), Options(batch_size=12))
        tr._cues = [Cue(str(i + 1), timing_line(0, 1000), "字" * 60, 0, 1000) for i in range(24)]
        tr._lang = "zh"
        groups = tr._make_groups(list(range(24)), 12)
        self.assertTrue(all(len(g) <= 12 for g in groups))
        self.assertTrue(any(len(g) < 12 for g in groups))
        self.assertEqual(sum(len(g) for g in groups), 24)
        tr._lang = "fr"
        tr._cues = [Cue(str(i + 1), timing_line(0, 1000), "mot " * 30, 0, 1000) for i in range(24)]
        groups = tr._make_groups(list(range(24)), 12)
        self.assertEqual([len(g) for g in groups], [12, 12])

    def test_chinese_glossary_in_prompt(self):
        g = language_clause("zh")
        self.assertIn("具身智能", g)
        self.assertIn("全双工", g)
        self.assertIn("灵动", g)
        self.assertEqual(language_clause("fr"), "")


if __name__ == "__main__":
    unittest.main()
