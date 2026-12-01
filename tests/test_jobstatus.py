import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from srt_translator.engine import Options, Translator, translate_file
from srt_translator.jobstatus import (
    HEARTBEAT,
    build_status_text,
    format_elapsed,
    format_eta,
    words_in,
)
from srt_translator.providers import MockProvider, read_ollama_chat_stream


class FormatTests(unittest.TestCase):
    def test_elapsed_clock(self):
        self.assertEqual(format_elapsed(0), "0:00")
        self.assertEqual(format_elapsed(7), "0:07")
        self.assertEqual(format_elapsed(125), "2:05")
        self.assertEqual(format_elapsed(3722), "1:02:02")

    def test_eta_plain_english(self):
        self.assertIsNone(format_eta(None))
        self.assertEqual(format_eta(20), "less than a minute left")
        self.assertEqual(format_eta(60), "about 1 minute left")
        self.assertEqual(format_eta(25 * 60), "about 25 minutes left")
        self.assertIn("hour", format_eta(60 * 60))
        self.assertIn("hours", format_eta(3 * 3600 + 20 * 60))

    def test_status_has_timer_heartbeat_and_stage(self):
        text = build_status_text(
            {"phase": "loading", "message": "Loading translation model…"},
            elapsed=47, tick=0,
        )
        self.assertIn("Loading translation model…", text)
        self.assertIn("Running for 0:47", text)
        self.assertIn(HEARTBEAT[0], text)
        later = build_status_text(
            {"phase": "loading", "message": "Loading translation model…"},
            elapsed=47, tick=3,
        )
        self.assertNotEqual(text, later)

    def test_status_includes_words_batch_and_eta(self):
        text = build_status_text(
            {
                "phase": "translate",
                "message": "Translating cues 1–12 of 449…",
                "words_so_far": 80,
                "batch_seconds": 232,
                "eta_seconds": 28 * 60,
            },
            elapsed=4 * 60 + 12, tick=2,
        )
        self.assertIn("Translating cues 1–12 of 449…", text)
        self.assertIn("about 80 words so far", text)
        self.assertIn("Running for 4:12", text)
        self.assertIn("Last batch 3:52", text)
        self.assertIn("about 28 minutes left", text)

    def test_words_in(self):
        self.assertEqual(words_in(""), 0)
        self.assertEqual(words_in("Hello there, friend."), 3)


class OllamaStreamTests(unittest.TestCase):
    def test_reads_ndjson_and_reports_deltas(self):
        lines = [
            json.dumps({"message": {"content": "Hello "}, "done": False}),
            json.dumps({"message": {"content": "world."}, "done": False}),
            json.dumps({
                "message": {"content": ""},
                "done": True,
                "prompt_eval_count": 10,
                "eval_count": 4,
            }),
        ]
        seen = []
        text, usage = read_ollama_chat_stream(lines, on_delta=seen.append, throttle_s=0)
        self.assertEqual(text, "Hello world.")
        self.assertGreaterEqual(len(seen), 1)
        self.assertEqual(seen[-1], "Hello world.")
        self.assertEqual(usage["prompt_tokens"], 10)
        self.assertEqual(usage["completion_tokens"], 4)

    def test_midstream_prompt_eval_does_not_end_the_stream(self):
        lines = [
            json.dumps({"message": {"content": '{"1":'}, "prompt_eval_count": 50}),
            json.dumps({"message": {"content": '"hi"}'}, "done": True,
                        "eval_count": 8, "prompt_eval_count": 50}),
        ]
        text, usage = read_ollama_chat_stream(lines, throttle_s=0)
        self.assertEqual(text, '{"1":"hi"}')
        self.assertEqual(usage["completion_tokens"], 8)
        self.assertEqual(usage["prompt_tokens"], 50)

    def test_single_object_without_done_still_reads(self):
        # Non-stream fallback: one JSON object, no done flag, no further lines.
        lines = [json.dumps({"message": {"content": '{"1":"hi"}'},
                             "prompt_eval_count": 11, "eval_count": 4})]
        text, usage = read_ollama_chat_stream(lines, throttle_s=0)
        self.assertEqual(text, '{"1":"hi"}')
        self.assertEqual(usage["completion_tokens"], 4)

    def test_ignores_non_object_stream_lines(self):

        lines = [
            "0",
            '{"message":{"content":"Hi"},"done":false}',
            "12",
            '{"message":{"content":" there"},"done":true,"eval_count":2,"prompt_eval_count":3}',
        ]
        text, usage = read_ollama_chat_stream(lines, throttle_s=0)
        self.assertEqual(text, "Hi there")
        self.assertEqual(usage["completion_tokens"], 2)

    def test_accepts_bytes_lines_like_urlopen(self):

        buf = io.BytesIO(
            b'{"message":{"content":"Ok"},"done":false}\n'
            b'{"message":{"content":""},"done":true,"eval_count":1}\n'
        )
        text, usage = read_ollama_chat_stream(buf, throttle_s=0)
        self.assertEqual(text, "Ok")
        self.assertEqual(usage["completion_tokens"], 1)


class StatusCallbackTests(unittest.TestCase):
    def _srt(self, folder, name="in.srt", n=4):
        body = "".join(
            f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},800\nBonjour {i}.\n\n"
            for i in range(1, n + 1)
        )
        path = os.path.join(folder, name)
        Path(path).write_text(body, encoding="utf-8")
        return path

    def test_emits_loading_translate_and_refine_stages(self):
        events = []

        def status(info):
            events.append(dict(info))

        with tempfile.TemporaryDirectory() as d:
            src = self._srt(d, n=4)
            out = os.path.join(d, "out.srt")
            translate_file(
                src, "fr", out, MockProvider(),
                Options(min_interval=0, refine=True, batch_size=2),
                status=status, sleep=lambda *_: None,
            )
        phases = [e.get("phase") for e in events]
        self.assertIn("loading", phases)
        self.assertIn("translate", phases)
        self.assertIn("refine", phases)
        self.assertTrue(any("Loading translation model" in (e.get("message") or "") for e in events))
        self.assertTrue(any("Second pass (refine)" in (e.get("message") or "") for e in events))
        self.assertTrue(any(e.get("batch_seconds") for e in events))
        # Cue counts are the real number of cues, not doubled by the refine pass.
        totals = [e.get("cues_total") for e in events if e.get("cues_total")]
        self.assertTrue(totals)
        self.assertEqual(totals[-1], 4)

    def test_legacy_progress_still_receives_done_and_total(self):
        seen = []
        with tempfile.TemporaryDirectory() as d:
            src = self._srt(d, n=3)
            out = os.path.join(d, "out.srt")
            translate_file(
                src, "fr", out, MockProvider(),
                Options(min_interval=0, refine=False, batch_size=3),
                progress=lambda d, t: seen.append((d, t)),
                sleep=lambda *_: None,
            )
        self.assertTrue(seen)
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertGreater(seen[-1][1], 0)


if __name__ == "__main__":
    unittest.main()
