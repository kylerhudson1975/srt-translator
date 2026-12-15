import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srt_translator import srtfile
from srt_translator.engine import (Options, Translator, clean_output_text,
                                   find_output_problems)
from srt_translator.prompts import RECHECK_PROMPT, REFINE_PROMPT, SYSTEM_PROMPT
from srt_translator.providers import MockProvider


def cues_of(*texts):
    return [srtfile.Cue(str(i + 1), f"00:00:{i:02d},000 --> 00:00:{i:02d},900", t, 0, 0)
            for i, t in enumerate(texts)]


class OutputCheck(unittest.TestCase):
    def test_flags_bracketed_alternatives(self):
        self.assertTrue(find_output_problems("J'avais tout fait pour toi.", "I had made [it/everything] for you."))
        self.assertTrue(find_output_problems("Et prendre soin de toi.", "And [take care] of you."))
        self.assertTrue(find_output_problems("Il faut y aller.", "We have to go / we must go."))
        self.assertTrue(find_output_problems("Il faut y aller.", "We have to go it/everything now"))

    def test_flags_run_together_words(self):
        self.assertTrue(find_output_problems("On organise une fête.", "We'll arrange aget-together."))
        self.assertTrue(find_output_problems("Dans la maison.", "She is inthe house."))
        self.assertTrue(find_output_problems("Merci.", "Thank you ofcourse"))  # not in lists: must not crash
        self.assertTrue(find_output_problems("Merci.", "I did it for toyou."))

    def test_clean_text_not_flagged(self):
        for en in ["Make yourself comfortable.", "We'll throw a get-together.", "I'm in-laws and/or friends.",
                   "Be a sport!", "- Everything?\n- Everything.", "He went onto the stage today.",
                   "It's a take-out, a bypass, an online thing.", "Tonight's the theme.", "24/7 service?",
                   "Hehe, some are soon back.", "It's inside-out and a so-called to-do list.",
                   "<i>Come in.</i>", "Oh, ♪ la la ♪", "Heather took Tom's income into account."]:
            self.assertEqual(find_output_problems("x", en), [], en)

    def test_source_brackets_and_slashes_are_left_alone(self):
        self.assertEqual(find_output_problems("[Musique]", "[Music]"), [])
        self.assertEqual(find_output_problems("[Il rit]\nOui.", "[He laughs]\nYes."), [])
        self.assertEqual(find_output_problems("Oui / non", "Yes / no"), [])
        self.assertEqual(find_output_problems("Il a 24/7", "He has it 24/7"), [])
        self.assertEqual(clean_output_text("[Musique]", "[Music]"), "[Music]")

    def test_fallback_cleanup_keeps_text(self):
        self.assertEqual(clean_output_text("x", "I had made [it/everything] for you."),
                         "I had made it for you.")
        self.assertEqual(clean_output_text("x", "And [take care] of you."), "And take care of you.")
        self.assertEqual(clean_output_text("x", "We'll arrange aget-together."),
                         "We'll arrange a get-together.")
        self.assertEqual(clean_output_text("x", "She is inthe house."), "She is in the house.")
        self.assertEqual(clean_output_text("x", "Go now / right away"), "Go now, right away")

    def test_prompts_contain_new_rules(self):
        for needle in ["aget-together", "[it/everything]", "faim de loup", "à l'aise", "pas", "family jewels",
                       "Be a sport", "Everything.", "NEVER invent", "dropped"]:
            self.assertTrue(needle.lower() in SYSTEM_PROMPT.lower() or needle in SYSTEM_PROMPT, needle)
        self.assertIn("Never output square brackets", SYSTEM_PROMPT)
        self.assertIn("problem", RECHECK_PROMPT)
        self.assertIn("one reading", REFINE_PROMPT.lower().replace("one reading", "one reading"))


class BadThenGood(MockProvider):
    """Translate pass returns bracketed/glued output; the re-check request fixes it."""
    def __init__(self, fix=True):
        super().__init__()
        self.fix = fix

    def chat(self, system, user, **kw):
        req = json.loads(user)
        if "translate" in req:
            self.calls += 1
            self.requests.append(req)
            out = {}
            for k, v in req["translate"].items():
                out[k] = {"1": "I had made [it/everything] for you.",
                          "2": "We'll arrange aget-together.",
                          "3": "Fine line here."}.get(k, "Clean " + v)
            return json.dumps(out), {}
        if any("problem" in v for v in req["revise"].values()):
            self.calls += 1
            self.requests.append(req)
            out = {}
            for k, v in req["revise"].items():
                out[k] = ({"1": "I made everything for you.", "2": "We'll arrange a get-together."}[k]
                          if self.fix else v["draft"])
            return json.dumps(out), {}
        return super().chat(system, user, **kw)


class EngineIntegration(unittest.TestCase):
    def run_engine(self, provider, texts, refine=False):
        t = Translator(provider, Options(min_interval=0, batch_size=10, refine=refine), sleep=lambda s: None)
        logs = []
        t.log = logs.append
        res = t.run(cues_of(*texts), "fr")
        return t, res, logs

    def test_recheck_fixes_flagged_cues_only_with_context(self):
        p = BadThenGood(True)
        t, res, logs = self.run_engine(p, ["a", "b", "c", "d"])
        self.assertEqual(res[0], "I made everything for you.")
        self.assertEqual(res[1], "We'll arrange a get-together.")
        self.assertEqual(res[2], "Fine line here.")
        rechecks = [r for r in p.requests if "revise" in r]
        self.assertEqual(len(rechecks), 1)  # cues 1 and 2 are neighbours: one request
        rc = rechecks[0]
        self.assertEqual(sorted(rc["revise"]), ["1", "2"])
        self.assertIn("problem", rc["revise"]["1"])
        self.assertEqual(len(rc["upcoming_cues"]), 2)   # context after
        self.assertTrue(any("Output check" in m for m in logs))

    def test_stubborn_cues_are_cleaned_in_code(self):
        p = BadThenGood(False)
        t, res, logs = self.run_engine(p, ["a", "b", "c"])
        self.assertEqual(res[0], "I had made it for you.")
        self.assertEqual(res[1], "We'll arrange a get-together.")
        self.assertEqual([r for r in p.requests if "revise" in r].__len__(), 1)  # asked only once
        self.assertEqual(t.failed, [])

    def test_clean_run_makes_no_extra_calls(self):
        p = MockProvider()
        t, res, logs = self.run_engine(p, ["a", "b", "c"])
        self.assertEqual(p.calls, 1)

    def test_structure_untouched(self):
        p = BadThenGood(True)
        t, res, logs = self.run_engine(p, ["a", "b", "c"])
        out = t.build_cues()
        self.assertEqual([c.number for c in out], ["1", "2", "3"])
        self.assertEqual([c.timing for c in out], [f"00:00:{i:02d},000 --> 00:00:{i:02d},900" for i in range(3)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
