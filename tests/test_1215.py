"""1.2.16: cue splitting (sentence/clause boundaries, proportional timing, >=1s, <=42 chars),
number guard (Arabic & Chinese numerals, corrupted tokens, retry/fallback),
and stronger self-talk / filler detection."""
import json
import unittest

from srt_translator import __version__
from srt_translator.cli import _build_parser
from srt_translator.engine import (
    Options,
    Translator,
    find_model_artifacts,
    find_number_problems,
    split_long_cues,
    strip_model_artifacts,
)
from srt_translator.providers import MockProvider
from srt_translator.srtfile import Cue, timing_line, vlen


class VersionAndOptionsTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "1.2.22")

    def test_split_long_cues_enabled_by_default(self):
        opts = Options()
        self.assertTrue(opts.split_long_cues)
        self.assertEqual(opts.max_cps, 20.0)
        self.assertEqual(opts.min_split_ms, 1000)

    def test_cli_no_split_flag(self):
        ap = _build_parser()
        a_default = ap.parse_args(["--cli", "in.srt", "--lang", "zh"])
        self.assertIsNone(a_default.split_long_cues)
        a_off = ap.parse_args(["--cli", "in.srt", "--lang", "zh", "--no-split-long-cues"])
        self.assertFalse(a_off.split_long_cues)
        a_on = ap.parse_args(["--cli", "in.srt", "--lang", "zh", "--split-long-cues"])
        self.assertTrue(a_on.split_long_cues)


class CueSplittingTests(unittest.TestCase):
    def test_splits_at_sentence_boundary_and_divides_time_proportionally(self):
        c1 = Cue("1", timing_line(0, 10000),
                 "Information decays with different contact methods. "
                 "Face-to-face is best, but no embodied AI robot on the market yet.",
                 0, 10000)
        c2 = Cue("2", timing_line(10500, 12500), "Short cue.", 10500, 12500)
        out = split_long_cues([c1, c2], max_chars=42, max_cps=20.0, min_ms=1000)
        self.assertEqual(len(out), 3)
        # Renumbered sequentially
        self.assertEqual([c.number for c in out], ["1", "2", "3"])
        # Split happened cleanly at the sentence boundary
        self.assertTrue(out[0].text.endswith("contact methods."), out[0].text)
        self.assertTrue(out[1].text.startswith("Face-to-face"), out[1].text)
        # Contiguous timing spanning exact original [0, 10000]
        self.assertEqual(out[0].start_ms, 0)
        self.assertEqual(out[0].end_ms, out[1].start_ms)
        self.assertEqual(out[1].end_ms, 10000)
        # Proportional: second cue is longer than first
        self.assertGreater(out[1].end_ms - out[1].start_ms, out[0].end_ms - out[0].start_ms)
        self.assertGreaterEqual(out[0].end_ms - out[0].start_ms, 1000)
        # Unsplit cue keeps identical timestamp
        self.assertEqual(out[2].timing, c2.timing)
        self.assertEqual(out[2].start_ms, 10500)
        self.assertEqual(out[2].end_ms, 12500)

    def test_minimum_one_second_display_time_enforced(self):
        # Asymmetric split inside a 2500ms window: both parts must get >= 1000ms.
        c = Cue("1", timing_line(1000, 3500),
                "Short intro sentence. "
                "This second part is much longer and has many more characters to read on screen.",
                1000, 3500)
        out = split_long_cues([c], max_chars=42, max_cps=20.0, min_ms=1000)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].start_ms, 1000)
        self.assertEqual(out[-1].end_ms, 3500)
        for sub in out:
            self.assertGreaterEqual(sub.end_ms - sub.start_ms, 1000)

    def test_splits_high_cps_cue_even_if_it_fits_two_lines(self):
        # 1.2.16: reading speed alone must not split a cue that fits in 2 lines.
        c = Cue("1", timing_line(0, 2500),
                "Therefore, we expect to launch the commercial version in 2027.",
                0, 2500)
        out = split_long_cues([c], max_chars=42, max_cps=20.0, min_ms=1000)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].start_ms, 0)
        self.assertEqual(out[0].end_ms, 2500)
        for sub in out:
            self.assertGreaterEqual(sub.end_ms - sub.start_ms, 1000)
            self.assertLessEqual(len(sub.text.split("\n")), 2)
            self.assertTrue(all(vlen(l) <= 42 for l in sub.text.split("\n")))

    def test_very_long_cue_wraps_into_three_or_more_cues_never_exceeding_42_chars(self):
        huge = ("We want this robot to learn losslessly from our subtle expressions, movements, "
                "language, and even emotions. Ultimately, it should provide us with advanced, "
                "warm, and natural services that are available everywhere in daily life.")
        c = Cue("1", timing_line(0, 9000), huge, 0, 9000)
        out = split_long_cues([c], max_chars=42, max_cps=20.0, min_ms=1000)
        self.assertGreaterEqual(len(out), 3)
        self.assertEqual(out[0].start_ms, 0)
        self.assertEqual(out[-1].end_ms, 9000)
        for sub in out:
            lines = sub.text.split("\n")
            self.assertLessEqual(len(lines), 2, sub.text)
            self.assertTrue(all(vlen(l) <= 42 for l in lines), sub.text)

    def test_oversized_single_token_never_exceeds_42_chars(self):
        c = Cue("1", timing_line(0, 4000), "Visit " + "a" * 95 + " now.", 0, 4000)
        out = split_long_cues([c], max_chars=42)
        for sub in out:
            lines = sub.text.split("\n")
            self.assertLessEqual(len(lines), 2)
            self.assertTrue(all(vlen(l) <= 42 for l in lines), sub.text)


class NumberGuardTests(unittest.TestCase):
    def test_detects_corrupted_and_missing_year(self):
        probs = find_number_problems("所以，我们商用版预计会在2027年推出。",
                                     "Therefore, we expect to launch the commercial version in 202on.")
        self.assertTrue(any("202on" in p for p in probs), probs)
        self.assertTrue(any("2027" in p for p in probs), probs)

    def test_exact_numbers_and_valid_equivalents_pass(self):
        self.assertEqual(find_number_problems("预计会在2027年推出。", "Expected to launch in 2027."), [])
        self.assertEqual(find_number_problems("Nora还有6路的摄像头。", "Nora has six cameras."), [])
        self.assertEqual(find_number_problems("12月份在珠海举办。", "In December, held in Zhuhai."), [])
        self.assertEqual(find_number_problems("学习了三十多种舞蹈。", "Learned over 30 dances."), [])
        self.assertEqual(find_number_problems("支持3D视觉和4K输出，24小时直播。", "Supports 3D vision, 4K output, 24h livestreams."), [])

    def test_chinese_numerals_and_idioms(self):
        # Clear quantitative Chinese numeral dropped -> flagged
        probs = find_number_problems("我们人类是几百万年来进化的奇迹。", "Humans are a miracle of evolution.")
        self.assertTrue(probs)
        # Kept as English word -> clean
        self.assertEqual(find_number_problems("我们人类是几百万年来进化的奇迹。",
                                              "Humans are a miracle of millions of years of evolution."), [])
        # Idioms must NOT be falsely flagged
        self.assertEqual(find_number_problems("这十分重要，千万别忘记，万一失败呢？",
                                              "This is very important, never forget, what if it fails?"), [])

    def test_refine_and_condense_reject_number_corruption(self):
        class CorruptingProvider:
            def __init__(self):
                self.calls = 0

            def chat(self, system, user):
                self.calls += 1
                data = json.loads(user)
                if "translate" in data:
                    return json.dumps({"1": "We expect to launch the commercial version in 2027."}), {}
                # Refine tries to corrupt 2027 -> 202on
                return json.dumps({"1": "We expect to launch the commercial version in 202on."}), {}

        tr = Translator(CorruptingProvider(), Options(refine=True, batch_size=12))
        cues = [Cue("1", timing_line(0, 4000), "所以我们商用版预计会在2027年推出。", 0, 4000)]
        res = tr.run(cues, "zh")
        self.assertIn("2027", res[0])
        self.assertNotIn("202on", res[0])


class StrongerFillerTests(unittest.TestCase):
    def test_all_1214_filler_patterns_detected(self):
        bad_samples = [
            "Besides any certaintly enough; besides way beyond or aside from simple expressions, another vital part is actually eye contact.",
            "Good eye contact enough even or maybe better said: able to tell a story.",
            "are actually even lighter and or personified than regular robots.",
            "Ultimately, it should provide us with advanced, way-to-be, and warm services.",
            "Physical AI cannot yet replicate or reproduce any way human facial expressions.",
            "Moving on—besides the joints, we also have enough to be proud of: our ballet waist.",
            "Besides existing certain modalities, it also supports native facial expressions.",
            "Twisting even able to move so gracefully, as if she were a swan.",
            "In fact, having only two or three degrees of freedom makes way too difficult",
            "Current digital AI enough lets us record human expressions.",
            "It really is an entirely new wayless type.",
            "So, when or even if wearing our own clothing,",
            "Key here is our way we invest in facial micro-joints.",
            "We have been to many cities, and each one has its own certain character.",
            "This is the the real problem.",
        ]
        for s in bad_samples:
            self.assertTrue(find_model_artifacts("", s), f"Expected artifact flag for: {s}")

    def test_clean_uses_not_flagged(self):
        clean_samples = [
            "Her control and balance must be stable enough.",
            "It will certainly be a completely new and exciting experience.",
            "Because it featured a certain famous scene: the Light Waist-Bend.",
            "We will need more spiritual satisfaction for a sustainable way of life.",
            "By the way, remember that famous dance from the Gala?",
            "In fact, even more cities are on the way.",
            "Maybe even the next stop will be yours.",
            "I believe we will all be able to experience this in the future.",
            "Additionally, we want Nora to have a better way to recharge.",
            "As embodied AI advances, in what way should it approach humanity?",
        ]
        for s in clean_samples:
            self.assertEqual(find_model_artifacts("", s), [], f"Unexpected flag for clean cue: {s}")

    def test_strip_model_artifacts_cleans_new_patterns(self):
        cleaned = strip_model_artifacts("even lighter and or personified, the the certaintly way-to-be")
        self.assertNotIn("and or", cleaned)
        self.assertNotIn("the the", cleaned)
        self.assertNotIn("certaintly", cleaned)
        self.assertNotIn("way-to-be", cleaned)


if __name__ == "__main__":
    unittest.main()
