import json
import os
import re
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srt_translator import srtfile
from srt_translator.engine import Cancelled, Options, Translator, has_junk, notes_from_path, parse_json_object, strip_junk, translate_file
from srt_translator.providers import BatchTimeout, FatalError, MockProvider
from srt_translator.srtfile import SrtError, parse_srt, reflow, write_srt

GOOD = ("1\r\n00:00:01,000 --> 00:00:03,500\r\nBonjour, chérie.\r\n\r\n"
        "2\r\n00:00:04,000 --> 00:00:06,250\r\n<i>Tu es très belle ce soir.</i>\r\nViens ici.\r\n\r\n"
        "3\r\n00:00:07,000 --> 00:00:08,000\r\n♪♪\r\n\r\n"
        "4\r\n01:02:03,004 --> 01:02:05,999 X1:100 X2:200\r\n- Où vas-tu ?\r\n- Au diable !\r\n\r\n")
NOSLEEP = lambda s: None


def make_cues(n):
    return [srtfile.Cue(str(i + 1), f"00:00:{i % 60:02d},000 --> 00:00:{i % 60:02d},900", f"Texte numéro {i + 1}",
                        0, 0) for i in range(n)]


def tr(provider, **kw):
    kw.setdefault("refine", False)
    o = Options(min_interval=0, **kw)
    return Translator(provider, o, sleep=NOSLEEP)


class ParseWrite(unittest.TestCase):
    def test_roundtrip_byte_exact(self):
        cues, w = parse_srt(GOOD)
        self.assertEqual(w, [])
        self.assertEqual(len(cues), 4)
        self.assertEqual(write_srt(cues, "\r\n"), GOOD)

    def test_timestamps_preserved_exactly(self):
        cues, _ = parse_srt(GOOD)
        self.assertEqual(cues[3].timing, "01:02:03,004 --> 01:02:05,999 X1:100 X2:200")
        self.assertEqual((cues[3].start_ms, cues[3].end_ms), (3723004, 3725999))

    def test_lf_newlines(self):
        lf = GOOD.replace("\r\n", "\n")
        cues, _ = parse_srt(lf)
        self.assertEqual(write_srt(cues, "\n"), lf)

    def test_missing_numbers_and_bad_timestamps_repaired(self):
        bad = ("00:00:01.5 --> 00:00:03.5\nHello\n\n"
               "2\n0:0:5,000 --> 0:0:6,000\nWorld\n\n"
               "3\n00:00:07,000 -> 00:00:08,000\nThird\n\n"
               "4\n00:00:xx,000 --> 00:00:09,000\nBroken\n")
        cues, w = parse_srt(bad)
        self.assertEqual([c.timing[:12] for c in cues[:3]],
                         ["00:00:01,500", "00:00:05,000", "00:00:07,000"])
        self.assertEqual(cues[0].number, "1")
        self.assertEqual(len(cues), 3)
        joined = " ".join(w)
        self.assertIn("missing cue number", joined)
        self.assertIn("repaired timestamp", joined)
        self.assertIn("unreadable timestamp", joined)
        self.assertNotIn("Broken", "".join(c.text for c in cues))

    def test_not_an_srt(self):
        with self.assertRaises(SrtError):
            parse_srt("just some prose\nwith no timestamps\n")

    def test_garbage_before_first_cue_warns(self):
        cues, w = parse_srt("WEBVTT-ish header\n\n" + GOOD)
        self.assertEqual(len(cues), 4)
        self.assertTrue(any("Ignored" in x for x in w))

    def test_encodings(self):
        body = "1\n00:00:01,000 --> 00:00:02,000\nÇa va très bien, ça\n"
        t, enc, w = srtfile.decode_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
        self.assertEqual((t, enc), (body, "utf-8 (BOM)"))
        t, enc, w = srtfile.decode_bytes(body.encode("utf-8"))
        self.assertEqual(enc, "utf-8")
        t, enc, w = srtfile.decode_bytes(body.encode("cp1252"))
        self.assertEqual((t, enc), (body, "cp1252"))
        self.assertTrue(w)
        t, enc, w = srtfile.decode_bytes(b"1\n00:00:01,000 --> 00:00:02,000\nx\x81y\n")
        self.assertEqual(enc, "latin-1")
        with self.assertRaises(SrtError):
            srtfile.decode_bytes(b"\x00\x01\x02binary")

    def test_empty_and_unreadable_file(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "e.srt")
        open(p, "wb").close()
        with self.assertRaises(SrtError):
            srtfile.read_srt_file(p)
        with self.assertRaises(SrtError):
            srtfile.read_srt_file(os.path.join(d, "nope.srt"))

    def test_reflow(self):
        self.assertEqual(reflow("Short line"), "Short line")
        long = "I never thought you would come back to me after everything that happened between us"
        out = reflow(long).split("\n")
        self.assertEqual(len(out), 2)
        self.assertTrue(all(srtfile.vlen(l) <= 42 for l in out))
        self.assertEqual(" ".join(out), long)
        self.assertEqual(reflow("- Where are you going?\n- To hell!"), "- Where are you going?\n- To hell!")
        self.assertEqual(len(reflow("<i>" + long + "</i>").split("\n")), 2)


class Engine(unittest.TestCase):
    def test_json_parsing(self):
        self.assertEqual(parse_json_object('```json\n{"1":"a"}\n```'), {"1": "a"})
        self.assertEqual(parse_json_object('Sure! {"1":"a"} done'), {"1": "a"})
        with self.assertRaises(ValueError):
            parse_json_object("sorry, no")

    def test_batches_context_and_all_keys(self):
        cues = make_cues(100)
        p = MockProvider()
        t = tr(p, batch_size=40, context_cues=3, lookahead_cues=3)
        res = t.run(cues, "fr")
        self.assertEqual(len(res), 100)
        self.assertEqual(p.calls, 3)
        self.assertEqual(len(p.requests[0]["translate"]), 40)
        self.assertEqual(p.requests[0]["previous_cues"], [])
        r1 = p.requests[1]
        self.assertEqual(len(r1["previous_cues"]), 3)
        self.assertTrue(r1["previous_cues"][-1]["en"].startswith("EN: Texte numéro 40"))
        self.assertEqual(len(r1["upcoming_cues"]), 3)
        self.assertEqual(r1["source_language"], "French")

    def test_no_timestamps_ever_sent_to_model(self):
        cues, _ = parse_srt(GOOD)
        p = MockProvider()
        tr(p).run(cues, "fr")
        blob = json.dumps(p.requests)
        self.assertNotIn("-->", blob)
        self.assertIsNone(re.search(r"\d\d:\d\d:\d\d", blob))

    def test_symbol_only_cues_not_sent(self):
        cues, _ = parse_srt(GOOD)
        p = MockProvider()
        t = tr(p)
        t.run(cues, "fr")
        self.assertNotIn("3", p.requests[0]["translate"])  # cue 3 is the music-note cue
        self.assertEqual(t.build_cues()[2].text, "♪♪")

    def test_missing_keys_retried_then_filled(self):
        p = MockProvider(["drop"])
        t = tr(p, batch_size=10)
        res = t.run(make_cues(10), "it")
        self.assertEqual(len(res), 10)
        self.assertEqual(t.failed, [])
        self.assertEqual(list(p.requests[1]["translate"]), ["10"])

    def test_garbage_and_fences_and_rate_limit(self):
        p = MockProvider(["garbage", "rate", "fence"])
        t = tr(p, batch_size=5)
        res = t.run(make_cues(5), "de")
        self.assertEqual(len(res), 5)
        self.assertEqual(t.failed, [])

    def test_split_and_fallback_to_source(self):
        # Always drop last key -> forces splitting; the single-cue group always "drops"? no: len==1 isn't dropped.
        p = MockProvider(["garbage"] * 40)  # every attempt refused
        t = tr(p, batch_size=4, max_attempts=2)
        res = t.run(make_cues(4), "fr")
        self.assertEqual(sorted(t.failed), [0, 1, 2, 3])
        self.assertEqual(res[0], "Texte numéro 1")  # original kept so the SRT stays complete

    def test_fatal_aborts(self):
        t = tr(MockProvider(["fatal"]))
        with self.assertRaises(FatalError):
            t.run(make_cues(3), "fr")

    def test_too_many_network_errors_abort(self):
        t = tr(MockProvider(["rate"] * 20), max_net_retries=3)
        with self.assertRaises(FatalError):
            t.run(make_cues(3), "fr")

    def test_batch_timeout_retries_as_smaller_batches(self):
        class TimeoutThenOk:
            def __init__(self):
                self.calls = 0
                self.sizes = []

            def chat(self, system, user, **kw):
                self.calls += 1
                req = json.loads(user)
                n = len(req.get("translate") or {})
                self.sizes.append(n)
                if n > 2:
                    raise BatchTimeout("too long")
                out = {k: "EN: " + v for k, v in req["translate"].items()}
                return json.dumps(out), {}

        p = TimeoutThenOk()
        t = tr(p, batch_size=4)
        res = t.run(make_cues(4), "fr")
        self.assertEqual(len(res), 4)
        self.assertEqual(t.failed, [])
        self.assertGreater(p.calls, 1)
        self.assertIn(4, p.sizes)
        self.assertTrue(any(n <= 2 for n in p.sizes))

    def test_cancel(self):
        ev = threading.Event()
        p = MockProvider()
        t = Translator(p, Options(min_interval=0, batch_size=2), cancel=ev, sleep=NOSLEEP,
                       progress=lambda d, n: ev.set() if d > 0 else None)
        with self.assertRaises(Cancelled):
            t.run(make_cues(10), "fr")
        self.assertEqual(p.calls, 1)


class EndToEnd(unittest.TestCase):
    def _write(self, d, name, content_bytes):
        p = os.path.join(d, name)
        with open(p, "wb") as f:
            f.write(content_bytes)
        return p

    def test_full_file_cp1252_with_mock(self):
        d = tempfile.mkdtemp()
        src = self._write(d, "film.srt", GOOD.replace("♪♪", "...").encode("cp1252"))
        out = os.path.join(d, "film.en.srt")
        logs = []
        res = translate_file(src, "fr", out, MockProvider(), Options(min_interval=0, refine=False), log=logs.append, sleep=NOSLEEP)
        self.assertEqual(res["failed"], 0)
        self.assertTrue(any("cp1252" in l for l in logs))
        with open(out, "rb") as f:
            raw = f.read()
        txt = raw.decode("utf-8")
        # byte-for-byte timing/number lines
        def skeleton(s):
            return [l for l in s.split("\r\n") if re.fullmatch(r"\d+", l) or "-->" in l]
        self.assertEqual(skeleton(txt), skeleton(GOOD))
        self.assertIn("\r\n", txt)  # newline style preserved
        self.assertIn("EN: Bonjour, chérie.", txt)
        self.assertIn("...", txt)
        self.assertFalse(os.path.exists(out + ".progress.json"))
        cues, w = parse_srt(txt)
        self.assertEqual((len(cues), w), (4, []))

    def test_same_input_output_refused(self):
        d = tempfile.mkdtemp()
        src = self._write(d, "a.srt", GOOD.encode())
        with self.assertRaises(SrtError):
            translate_file(src, "fr", src, MockProvider(), Options(min_interval=0, refine=False))

    def test_resume_after_failure(self):
        d = tempfile.mkdtemp()
        body = "".join(f"{i}\r\n00:00:{i:02d},000 --> 00:00:{i:02d},500\r\nLigne {i}\r\n\r\n" for i in range(1, 11))
        src = self._write(d, "x.srt", body.encode("utf-8"))
        out = os.path.join(d, "x.en.srt")
        p1 = MockProvider(["ok", "fatal"])
        with self.assertRaises(FatalError):
            translate_file(src, "it", out, p1, Options(min_interval=0, refine=False, batch_size=5), sleep=NOSLEEP)
        self.assertFalse(os.path.exists(out))
        self.assertTrue(os.path.exists(out + ".progress.json"))
        part = open(os.path.join(d, "x.en.partial.srt"), encoding="utf-8").read()
        self.assertEqual(len(parse_srt(part)[0]), 5)
        p2 = MockProvider()
        res = translate_file(src, "it", out, p2, Options(min_interval=0, refine=False, batch_size=5), sleep=NOSLEEP)
        self.assertEqual(p2.calls, 1)  # only the second half was requested
        self.assertEqual(res["translated"], 10)
        self.assertFalse(os.path.exists(out + ".progress.json"))
        self.assertFalse(os.path.exists(os.path.join(d, "x.en.partial.srt")))


class QualityImprovements(unittest.TestCase):
    def test_notes_from_path(self):
        self.assertEqual(notes_from_path(r"D:\\Films\\Night Watch (1987)\\FRENCH.srt"),
                         "Night Watch (1987)")
        self.assertEqual(notes_from_path(r"D:\\Films\\Night Train (1976)\\Subs\\Forced.fre.srt"),
                         "Night Train (1976)")
        self.assertEqual(notes_from_path(r"/tmp/film/FRENCH.srt"), "film")

    def test_junk_detect_and_strip(self):
        self.assertTrue(has_junk("It's나 extraordinary."))
        self.assertFalse(has_junk("It's extraordinary."))
        self.assertFalse(has_junk("Agnès went to the café with the Société."))
        self.assertFalse(has_junk("♪♪"))
        self.assertEqual(strip_junk("It's나 extraordinary."), "It's extraordinary.")

    def test_refine_sends_drafts_and_neighbours(self):
        p = MockProvider()
        t = tr(p, batch_size=10, refine=True, context_cues=12, lookahead_cues=6)
        res = t.run(make_cues(40), "fr")
        self.assertEqual(len(res), 40)
        self.assertEqual(p.calls, 8)  # 4 batches x (translate + refine)
        self.assertIn("translate", p.requests[0])
        self.assertIn("revise", p.requests[1])
        rev = p.requests[1]["revise"]
        self.assertEqual(set(rev), set(p.requests[0]["translate"]))
        self.assertEqual(rev["1"]["src"], "Texte numéro 1")
        self.assertTrue(rev["1"]["draft"].startswith("EN: "))
        self.assertEqual(res[0], "EN: Texte numéro 1")  # refine returns draft unchanged
        # third translate batch (cues 21-30) should see 12 previous drafts and 6 upcoming
        t2 = p.requests[4]
        self.assertIn("translate", t2)
        self.assertEqual(len(t2["previous_cues"]), 12)
        self.assertEqual(len(t2["upcoming_cues"]), 6)
        self.assertTrue(t2["previous_cues"][-1]["en"].startswith("EN: "))

    def test_no_refine_single_pass(self):
        p = MockProvider()
        t = tr(p, batch_size=10, refine=False)
        t.run(make_cues(10), "fr")
        self.assertEqual(p.calls, 1)
        self.assertNotIn("revise", p.requests[0])

    def test_junk_is_retried_then_clean(self):
        p = MockProvider(["junk"])  # first reply has Hangul; retry is ok
        t = tr(p, batch_size=3, refine=False)
        logs = []
        t.log = logs.append
        res = t.run(make_cues(3), "fr")
        self.assertEqual(len(res), 3)
        self.assertTrue(all(not has_junk(v) for v in res.values()))
        self.assertEqual(p.calls, 2)
        self.assertTrue(any("junk" in m.lower() or "non-Latin" in m for m in logs))

    def test_junk_stripped_if_retry_keeps_failing(self):
        p = MockProvider(["junk", "junk", "junk", "junk"])
        t = tr(p, batch_size=1, refine=False, max_attempts=2)
        res = t.run(make_cues(1), "fr")
        self.assertEqual(res[0], "EN: Texte numéro 1")  # prefix + text, Hangul stripped
        self.assertFalse(has_junk(res[0]))

    def test_film_notes_go_to_model(self):
        p = MockProvider()
        t = tr(p, batch_size=2, film_notes="Night Watch (1987); Anna, Louis")
        t.run(make_cues(2), "fr")
        self.assertEqual(p.requests[0]["film_notes"], "Night Watch (1987); Anna, Louis")



if __name__ == "__main__":
    unittest.main(verbosity=2)
