import os
import tempfile
import unittest

from srt_translator.engine import Options, Translator
from srt_translator.names import (
    collect_counts,
    correct_character_names,
    correct_translations,
    film_folder_key,
    is_near_miss,
    load_names_for,
    parse_character_names,
    save_names_for,
)
from srt_translator.prompts import names_clause
from srt_translator.providers import MockProvider
from srt_translator.srtfile import Cue


NOSLEEP = lambda s: None


class ParseNames(unittest.TestCase):
    def test_comma_separated(self):
        self.assertEqual(
            parse_character_names("Doriana, Siro, Dr. Orloff"),
            ["Doriana", "Siro", "Dr. Orloff"],
        )

    def test_whitespace_and_blanks(self):
        self.assertEqual(parse_character_names("  Doriana ,  , Siro  "), ["Doriana", "Siro"])
        self.assertEqual(parse_character_names(""), [])
        self.assertEqual(parse_character_names(None or ""), [])

    def test_dedupes_case_insensitively(self):
        self.assertEqual(parse_character_names("Doriana, doriana, DORIANA"), ["Doriana"])


class NearMissShape(unittest.TestCase):
    def test_rihanna_is_near_miss_of_doriana(self):
        self.assertTrue(is_near_miss("Rihanna", "Doriana"))
        self.assertTrue(is_near_miss("Rihanna's", "Doriana"))

    def test_protects_prefix_and_suffix(self):
        self.assertFalse(is_near_miss("Dorian", "Doriana"))
        self.assertFalse(is_near_miss("Oriana", "Doriana"))

    def test_ignores_common_or_short_words(self):
        self.assertFalse(is_near_miss("Actually", "Doriana"))
        self.assertFalse(is_near_miss("Siri", "Siro"))  # too short for near-miss
        self.assertFalse(is_near_miss("hello", "Doriana"))  # not capitalized


class CorrectNames(unittest.TestCase):
    def test_exact_canonicalization(self):
        self.assertEqual(correct_character_names("Come here, doriana.", ["Doriana"]),
                         "Come here, Doriana.")
        self.assertEqual(correct_character_names("SIRO is mute.", ["Siro"]),
                         "SIRO is mute.")  # all-caps token stays caps of canonical... wait
        # "SIRO" is all caps -> "SIRO" (Siro.upper())
        self.assertEqual(correct_character_names("Hello, dr. orloff.", ["Dr. Orloff"]),
                         "Hello, Dr. Orloff.")

    def test_possessive(self):
        self.assertEqual(correct_character_names("doriana's portrait", ["Doriana"]),
                         "Doriana's portrait")

    def test_isolated_rihanna_not_changed_without_counts(self):
        # Conservative: one line, no film-wide counts, leave it (the model prompt handles this).
        self.assertEqual(
            correct_character_names("You look sad, Rihanna.", ["Doriana"]),
            "You look sad, Rihanna.",
        )

    def test_film_wide_rihanna_to_doriana(self):
        cues = {
            0: "Doriana, where have you been?",
            1: "You look sad, Rihanna.",
            2: "Come here, Doriana.",
            3: "Doriana, I love you.",
        }
        out, reps = correct_translations(cues, ["Doriana", "Siro", "Dr. Orloff"])
        self.assertEqual(out[1], "You look sad, Doriana.")
        self.assertEqual(out[0], cues[0])
        self.assertTrue(any(old.lower() == "rihanna" and new == "Doriana" for old, new in reps))

    def test_oriana_and_dorian_left_alone(self):
        cues = {
            0: "Doriana walked in.",
            1: "In every generation, one encounters the name Oriana.",
            2: "Dorian, I knew you would come.",
            3: "Stay, Doriana.",
        }
        out, reps = correct_translations(cues, ["Doriana"])
        self.assertEqual(out[1], cues[1])
        self.assertEqual(out[2], cues[2])
        self.assertFalse(reps)

    def test_siro_untouched(self):
        cues = {0: "Siro cannot answer you.", 1: "Thank you, Siro."}
        out, _ = correct_translations(cues, ["Doriana", "Siro"])
        self.assertEqual(out[0], cues[0])
        self.assertEqual(out[1], cues[1])


class NamesStore(unittest.TestCase):
    def test_roundtrip_per_folder(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            film = os.path.join(tmp, "Example Film (1976)")
            subs = os.path.join(film, "Subs")
            os.makedirs(subs)
            srt = os.path.join(film, "FRENCH.srt")
            other = os.path.join(subs, "FRENCH.srt")
            open(srt, "w").close()
            open(other, "w").close()
            cfg = os.path.join(tmp, "appcfg")
            os.makedirs(cfg)
            with patch("srt_translator.names.config_dir", return_value=cfg):
                save_names_for(srt, "Doriana, Siro, Dr. Orloff")
                self.assertEqual(load_names_for(other), "Doriana, Siro, Dr. Orloff")
                self.assertEqual(film_folder_key(srt), film_folder_key(other))


class EngineWiresNames(unittest.TestCase):
    def test_payload_and_prompt_include_names(self):
        class Rec(MockProvider):
            def __init__(self):
                super().__init__(prefix="")
                self.systems = []

            def chat(self, system, user, **kw):
                self.systems.append(system)
                return super().chat(system, user, **kw)

        p = Rec()
        cues = [
            Cue("1", "00:00:01,000 --> 00:00:02,000", "Bonjour, Doriana.", 0, 0),
            Cue("2", "00:00:03,000 --> 00:00:04,000", "Tu es triste, Rihanna.", 0, 0),
            Cue("3", "00:00:05,000 --> 00:00:06,000", "Viens, Doriana.", 0, 0),
        ]
        t = Translator(
            p,
            Options(min_interval=0, refine=False, batch_size=12,
                    character_names="Doriana, Siro, Dr. Orloff"),
            sleep=NOSLEEP,
        )
        res = t.run(cues, "fr")
        self.assertEqual(p.requests[0]["character_names"], ["Doriana", "Siro", "Dr. Orloff"])
        self.assertIn("character_names", p.requests[0])
        self.assertTrue(any("Doriana, Siro, Dr. Orloff" in s for s in p.systems))
        self.assertTrue(any("CHARACTER NAMES" in s for s in p.systems))
        # Mock echoes the source (prefix=""); film-wide pass should fix Rihanna.
        self.assertEqual(res[1], "Tu es triste, Doriana.")
        self.assertIn("Doriana", res[0])

    def test_names_clause_empty(self):
        self.assertEqual(names_clause([]), "")
        self.assertIn("Doriana", names_clause(["Doriana"]))


class GuiMentionsField(unittest.TestCase):
    def test_gui_has_character_names_field(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "srt_translator", "gui.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("Character names", src)
        self.assertIn("char_names", src)
        self.assertIn("_hover_tip", src)
        self.assertIn("make_options(self.cfg, self._notes_text(), self._names_text())", src)


if __name__ == "__main__":
    unittest.main()
