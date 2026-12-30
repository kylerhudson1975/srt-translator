"""1.2.16: split only when a cue cannot fit 2x42, sanity checks, titles, regressions."""
import unittest

from srt_translator import __version__
from srt_translator.engine import (
    Options,
    find_model_artifacts,
    find_number_problems,
    split_long_cues,
)
from srt_translator.sanity import find_sanity_problems, local_sanity_fix
from srt_translator.srtfile import Cue, fits_two_lines, timing_line, vlen


class VersionTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "1.2.22")
        self.assertTrue(Options().split_long_cues)


class SplitOnlyWhenTooLongTests(unittest.TestCase):
    def _cue(self, text, start=0, end=2500):
        return Cue("1", timing_line(start, end), text, start, end)

    def test_fast_but_fitting_cue_is_not_split(self):
        text = "Therefore, we expect to launch the commercial version in 2027."
        self.assertTrue(fits_two_lines(text))
        out = split_long_cues([self._cue(text, 0, 1800)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0].start_ms, out[0].end_ms), (0, 1800))

    def test_unnecessary_nora_style_split_is_not_done(self):
        text = "The second use case is hosting and acting."
        self.assertTrue(fits_two_lines(text))
        out = split_long_cues([self._cue(text, 0, 1600)])
        self.assertEqual(len(out), 1)
        self.assertIn("and acting.", out[0].text.replace("\n", " "))

    def test_tomlinson_and_tonight_is_not_split(self):
        text = "And tonight, I'm filming my third Netflix special."
        self.assertTrue(fits_two_lines(text))
        out = split_long_cues([self._cue(text, 0, 2085)])
        self.assertEqual(len(out), 1)

    def test_tomlinson_short_fragments_stay_together(self):
        samples = [
            "I am so ashamed of myself for even coming up with that.",
            "But we were already too late when we arrived,",
            "Why? Because my married friends made me do it.",
            "Your single friends. We're still out here making mistakes in the trenches.",
        ]
        for text in samples:
            self.assertTrue(fits_two_lines(text), text)
            out = split_long_cues([self._cue(text, 0, 2200)])
            self.assertEqual(len(out), 1, text)

    def test_too_long_cue_still_splits_at_sentence_boundary(self):
        text = (
            "Information decays with different contact methods. "
            "Face-to-face is best, but no embodied AI robot on the market yet."
        )
        self.assertFalse(fits_two_lines(text))
        out = split_long_cues([self._cue(text, 0, 10000)])
        self.assertGreaterEqual(len(out), 2)
        self.assertTrue(out[0].text.endswith("contact methods."), out[0].text)
        self.assertEqual(out[0].start_ms, 0)
        self.assertEqual(out[-1].end_ms, 10000)
        self.assertEqual(out[0].end_ms, out[1].start_ms)
        for sub in out:
            lines = sub.text.split("\n")
            self.assertLessEqual(len(lines), 2, sub.text)
            self.assertTrue(all(vlen(line) <= 42 for line in lines), sub.text)
            flat = " ".join(lines)
            self.assertGreater(len(flat.split()), 2, flat)

    def test_split_parts_do_not_become_much_faster_than_original(self):
        text = (
            "We want this robot to learn losslessly from our subtle expressions, movements, "
            "language, and even emotions. Ultimately, it should provide us with advanced, "
            "warm, and natural services that are available everywhere in daily life."
        )
        start, end = 0, 9000
        out = split_long_cues([self._cue(text, start, end)])
        self.assertGreaterEqual(len(out), 2)
        orig = vlen(" ".join(text.split())) / ((end - start) / 1000.0)
        for sub in out:
            dur = max(1, sub.end_ms - sub.start_ms) / 1000.0
            cps = vlen(" ".join(sub.text.split())) / dur
            self.assertLessEqual(cps, orig * 1.45 + 4, sub.text)


class SanityRegressionTests(unittest.TestCase):
    def test_believethiss(self):
        probs = find_sanity_problems(
            "相信这是我们每个人未来都能够体验到的。",
            "I believethiss is something we shall all able to experience.",
        )
        self.assertTrue(any("believethiss" in p for p in probs), probs)

    def test_waraits(self):
        probs = find_sanity_problems(
            "我们感谢每一个 为她创造, 等待她,相信她的人。",
            "We thank everyone who creates for her, waraits for her, and believes in her.",
        )
        self.assertTrue(any("waraits" in p for p in probs), probs)

    def test_qinglv_waistget_and_thisgetup(self):
        a = find_sanity_problems(
            "因为这个里面有一个名场面叫轻律腰。",
            'scene called the "Qinglv Waistget."',
        )
        b = find_sanity_problems(
            "对了,大家还记得在春晚上有一个著名的舞蹈,叫《只此轻律》吗?",
            '"Just Thisgetup (Qinglv Waist)"?',
        )
        self.assertTrue(any("Waistget" in p for p in a), a)
        self.assertTrue(any("Thisgetup" in p for p in b), b)

    def test_evens_enough(self):
        probs = find_sanity_problems(
            "我向已婚人士道个歉 我知道你们坐前排 双收入家庭嘛",
            "I know evens enough with your double income.",
        )
        self.assertTrue(any("evens" in p or "前排" in p or "front row" in p for p in probs), probs)

    def test_title_have_it_all(self):
        probs = find_sanity_problems(
            "《泰勒·汤姆林森:我全都要》",
            "Taylor Tomlinson:\n(I'm gonna die)",
        )
        self.assertTrue(any("title" in p for p in probs), probs)
        fixed = local_sanity_fix("《泰勒·汤姆林森:我全都要》", "Taylor Tomlinson:\n(I'm gonna die)")
        self.assertIn("Have It All", fixed)
        self.assertNotIn("die", fixed.lower())

    def test_grammar_and_way_too(self):
        self.assertTrue(find_sanity_problems("刚才的开场多蠢啊?", "Was that opening any stupid?"))
        self.assertTrue(find_sanity_problems(
            "而且人家操作得很顺滑", "And they operated it way too smoothly, too."))
        self.assertTrue(find_sanity_problems(
            "另外,Nora还有6路的摄像头组成的高精度的隐藏式视觉的架构。",
            "concealed visual architecture composed or 6 camera feeds.",
        ))

    def test_clean_lines_are_not_flagged(self):
        clean = [
            ("女士们 先生们", "Ladies and gentlemen,"),
            ("有请泰勒·汤姆林森!", "Please welcome Taylor Tomlinson!"),
            ("来不及换了 因为工作人员已经把它搭好了", "and there wasn't enough time to change"),
            ("上次咱们还是在浦东见的呢。", "The last time we met was in Pudong."),
            ("接下来呢,我们会在上海、成都亮相。", "Next, we will be appearing in Shanghai and Chengdu."),
            ("随后呢,我们让Nora上来给大家做个自拍。", "After that, we'll have Nora come up to take a selfie."),
        ]
        for src, en in clean:
            self.assertEqual(find_sanity_problems(src, en), [], en)

    def test_number_guard_and_filler_detection_still_work(self):
        self.assertTrue(find_number_problems("我们将在2027年推出。", "We will launch in 202on."))
        self.assertEqual(find_number_problems("我们将在2027年推出。", "We will launch in 2027."), [])
        self.assertTrue(find_model_artifacts("", "even lighter and or personified"))
        laid = split_long_cues([
            Cue("1", timing_line(0, 4000),
                "This line is short enough to stay on one cue.", 0, 4000)
        ])
        self.assertEqual(len(laid), 1)
        self.assertTrue(all(vlen(line) <= 42 for line in laid[0].text.split("\n")))


if __name__ == "__main__":
    unittest.main()
