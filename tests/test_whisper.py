import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from srt_translator.cli import _build_parser, main
from srt_translator.engine import default_output_path
from srt_translator.outpath import (
    keep_both_path,
    source_lang_filename,
    source_language_sidecar,
    strip_lang_suffix,
)
from srt_translator.engine import Cancelled
from srt_translator.srtfile import format_ms, parse_srt
from srt_translator.whisper import (
    AUDIO_TRACK_HELP,
    DEFAULT_MODEL_ID,
    ENGINE_HELP,
    LANGUAGE_HELP,
    MODEL_HELP,
    WHISPER_MODELS,
    AudioTrack,
    WhisperError,
    default_whisper_output,
    format_track_label,
    lang_code_from_name,
    parse_detected_language,
    parse_progress_line,
    pick_default_audio,
    audio_tracks_for_path,
    cleanup_whisper_cues,
    polish_cues,
    tracks_from_ffprobe_json,
    transcribe_file,
    whisper_cli_args,
    CHOOSE_VIDEO_FIRST,
    TRACKS_UNREADABLE,
)


class HelpTextTests(unittest.TestCase):
    def test_help_is_plain_english_and_stable(self):
        self.assertIn("GPU uses your graphics card and is much faster", ENGINE_HELP)
        self.assertIn("CPU uses only the processor, so it is slower", ENGINE_HELP)
        self.assertIn("always works", ENGINE_HELP)
        self.assertIn("700 MB", ENGINE_HELP)
        self.assertIn("A bigger model hears speech more accurately", MODEL_HELP)
        self.assertIn("Large Turbo", MODEL_HELP)
        self.assertIn("4 GB graphics card", MODEL_HELP)
        self.assertIn("more accurate than Auto-detect", LANGUAGE_HELP)
        self.assertIn("can get the language wrong", LANGUAGE_HELP)
        self.assertIn("more than one soundtrack", AUDIO_TRACK_HELP)
        self.assertIn("commentary", AUDIO_TRACK_HELP)

    def test_recommended_default_fits_4gb(self):
        self.assertEqual(DEFAULT_MODEL_ID, "large-v3-turbo-q5_0")
        ids = [m["id"] for m in WHISPER_MODELS]
        self.assertEqual(ids, ["tiny", "base", "small", "medium", "large-v3-turbo-q5_0", "large-v3"])
        rec = next(m for m in WHISPER_MODELS if m["id"] == DEFAULT_MODEL_ID)
        self.assertIn("recommended", rec["label"].lower())
        self.assertIn("4 GB", rec["label"])


class OutputPathTests(unittest.TestCase):
    def test_whisper_output_uses_language_name_caps(self):
        self.assertEqual(source_lang_filename("fr"), "FRENCH")
        self.assertEqual(source_lang_filename("it"), "ITALIAN")
        self.assertEqual(source_lang_filename("de"), "GERMAN")
        self.assertEqual(source_lang_filename("auto"), "SUBTITLES")
        self.assertEqual(default_whisper_output("/films/Title (1987).mp4", "fr"),
                         os.path.join("/films", "FRENCH.srt"))
        self.assertEqual(default_whisper_output("/films/Title (1987).mp4", "it"),
                         os.path.join("/films", "ITALIAN.srt"))
        self.assertEqual(default_whisper_output("/films/Title (1987).mp4", "de"),
                         os.path.join("/films", "GERMAN.srt"))
        self.assertEqual(default_whisper_output("/films/Title (1987).mp4", "auto"),
                         os.path.join("/films", "SUBTITLES.srt"))

    def test_english_translation_uses_exact_video_basename(self):
        self.assertEqual(default_output_path("/films/Title (1987).mkv"),
                         "/films/Title (1987).srt")

    def test_srt_follows_companion_video_and_strips_lang_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            video = os.path.join(d, "Example Film (1976).mkv")
            Path(video).write_bytes(b"x")
            french = os.path.join(d, "FRENCH.srt")
            Path(french).write_text("x")
            self.assertEqual(default_output_path(french),
                             os.path.join(d, "Example Film (1976).srt"))
            lang_sfx = os.path.join(d, "Example Film (1976).fr.srt")
            Path(lang_sfx).write_text("x")
            self.assertEqual(default_output_path(lang_sfx),
                             os.path.join(d, "Example Film (1976).srt"))

    def test_no_video_strips_suffix_and_keeps_folder(self):
        with tempfile.TemporaryDirectory() as d:
            srt = os.path.join(d, "Title (1976).en.srt")
            Path(srt).write_text("x")
            self.assertEqual(default_output_path(srt),
                             os.path.join(d, "Title (1976).srt"))
            self.assertEqual(strip_lang_suffix("Title (1976).fr"), "Title (1976)")
            self.assertEqual(strip_lang_suffix("Title (1976).whisper"), "Title (1976)")

    def test_keep_both_and_source_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "Title (1976).srt")
            Path(path).write_text("a")
            both = keep_both_path(path)
            self.assertEqual(both, os.path.join(d, "Title (1976) (2).srt"))
            Path(both).write_text("b")
            self.assertEqual(keep_both_path(path), os.path.join(d, "Title (1976) (3).srt"))
            self.assertEqual(source_language_sidecar(os.path.join(d, "Title (1976).mkv")),
                             os.path.join(d, "Title (1976) (source).srt"))

    def test_lang_codes(self):
        self.assertEqual(lang_code_from_name("French"), "fr")
        self.assertEqual(lang_code_from_name("Auto-detect"), "auto")
        self.assertEqual(lang_code_from_name("sv"), "sv")


class ParseTests(unittest.TestCase):
    def test_progress_and_language(self):
        self.assertEqual(parse_progress_line("whisper_print_progress_callback: progress =  42%"), 42)
        self.assertEqual(parse_progress_line("progress: 7%"), 7)
        self.assertIsNone(parse_progress_line("hello"))
        self.assertEqual(
            parse_detected_language("whisper_full: auto-detected language: fr (p = 0.98)"),
            "fr",
        )

    def test_polish_splits_long_cues_and_reflows(self):
        from srt_translator.srtfile import Cue, timing_line
        long = ("Bonjour tout le monde. " * 8).strip()
        cues, _ = parse_srt(
            "1\n00:00:00,000 --> 00:00:20,000\n" + long + "\n"
        )
        out = polish_cues(cues, max_chars=42, max_ms=7000)
        self.assertGreater(len(out), 1)
        self.assertTrue(all(c.end_ms > c.start_ms for c in out))
        self.assertEqual(out[0].start_ms, 0)
        self.assertEqual(out[-1].end_ms, 20000)
        for c in out:
            for line in c.text.split("\n"):
                # allow a little slack for a long word, but most lines should be short
                self.assertLessEqual(len(line), 60)



    def test_strips_leaked_cue_numbers_and_keeps_short_long_cues(self):
        from srt_translator.srtfile import parse_srt
        # A blank line between the next index and its timestamp leaks "2" into cue 1
        raw = (
            "1\n00:00:00,000 --> 00:00:11,000\nSous-titrage\n\n"
            "2\n\n00:00:11,000 --> 00:00:20,000\nSociété Radio-Canada\n\n"
            "3\n00:04:20,000 --> 00:04:50,000\nC'est bon.\n\n"
        )
        cues, _ = parse_srt(raw)
        out = polish_cues(cues, max_chars=42, max_ms=7000)
        texts = [c.text for c in out]
        self.assertTrue(all(not any(line.strip().isdigit() for line in t.split("\n")) for t in texts))
        self.assertIn("Sous-titrage", texts[0])
        self.assertNotIn("2", texts[0].split())
        # short phrase must not be mid-split across a long pause
        last = [c for c in out if "bon" in c.text.lower() or "C'est" in c.text]
        self.assertEqual(len(last), 1)
        self.assertIn("bon", last[0].text.lower())


class TranscribePipelineTests(unittest.TestCase):
    def test_mock_ffmpeg_and_whisper_write_srt(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "clip.mp4")
            Path(src).write_bytes(b"fake-video")
            out = os.path.join(td, "clip.fr.srt")
            work = os.path.join(td, "work")
            os.makedirs(work)
            ffmpeg = os.path.join(td, "ffmpeg.exe")
            whisper = os.path.join(td, "whisper-cli.exe")
            model = os.path.join(td, "model.bin")
            Path(ffmpeg).write_text("")
            Path(whisper).write_text("")
            Path(model).write_bytes(b"x" * 2_000_000)

            def run(args, cancel=None, log=None, on_output=None, cwd=None, env=None):
                # ffmpeg: last arg is wav; whisper-cli: -of out_base
                if args and "ffmpeg" in os.path.basename(args[0]):
                    wav = args[-1]
                    Path(wav).write_bytes(b"RIFF" + b"\x00" * 200)
                    if on_output:
                        on_output("Duration: 00:00:10.00")
                        on_output("time=00:00:10.00")
                    return "ok"
                # whisper
                of = None
                for i, a in enumerate(args):
                    if a == "-of":
                        of = args[i + 1]
                Path(of + ".srt").write_text(
                    "1\n00:00:01,000 --> 00:00:03,200\nBonjour, mon ami.\n\n"
                    "2\n00:00:04,000 --> 00:00:06,000\nComment allez-vous aujourd'hui mon cher ami?\n\n",
                    encoding="utf-8",
                )
                if on_output:
                    on_output("whisper_full: auto-detected language: fr (p = 0.99)")
                    on_output("whisper_print_progress_callback: progress = 100%")
                return "ok"

            logs = []
            res = transcribe_file(
                src, out, engine="cpu", model_id=DEFAULT_MODEL_ID, language="fr",
                log=logs.append, hooks={
                    "ffmpeg": ffmpeg,
                    "whisper_exe": whisper,
                    "model_path": model,
                    "run_proc": run,
                    "work_dir": work,
                },
            )
            self.assertTrue(os.path.isfile(out))
            self.assertEqual(res.cues, 2)
            self.assertEqual(res.language, "fr")
            body = Path(out).read_text(encoding="utf-8")
            self.assertIn("Bonjour, mon ami.", body)
            self.assertIn("00:00:01,000 --> 00:00:03,200", body)

    def test_cancel_during_run(self):
        ev = threading.Event()
        ev.set()

        def run(*a, **k):
            raise AssertionError("should have cancelled before starting a process")

        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "clip.mp4")
            Path(src).write_bytes(b"x")
            with self.assertRaises(Cancelled):
                transcribe_file(
                    src, os.path.join(td, "out.srt"),
                    hooks={
                        "ffmpeg": os.path.join(td, "ffmpeg"),
                        "whisper_exe": os.path.join(td, "w"),
                        "model_path": os.path.join(td, "m.bin"),
                        "run_proc": run,
                        "work_dir": td,
                    },
                    cancel=ev,
                )
            # hooks provided ffmpeg path but file may not exist; find happens first.
            # If it errors on missing ffmpeg before cancel, that's ok too — we create dummy paths:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "clip.mp4")
            Path(src).write_bytes(b"x")
            ff = os.path.join(td, "ffmpeg")
            Path(ff).write_text("")
            ev = threading.Event()
            ev.set()
            with self.assertRaises(Cancelled):
                transcribe_file(
                    src, os.path.join(td, "out.srt"),
                    hooks={
                        "ffmpeg": ff,
                        "whisper_exe": os.path.join(td, "w"),
                        "model_path": os.path.join(td, "m.bin"),
                        "run_proc": run,
                        "work_dir": td,
                    },
                    cancel=ev,
                )


class CliTests(unittest.TestCase):
    def test_requires_cli_or_whisper(self):
        with self.assertRaises(SystemExit):
            main([])

    def test_whisper_args(self):
        a = _build_parser().parse_args(
            ["--whisper", "film.mp4", "--lang", "fr", "--whisper-engine", "gpu",
             "--whisper-model", "tiny", "--duration", "300"]
        )
        self.assertEqual(a.whisper, "film.mp4")
        self.assertEqual(a.lang, "fr")
        self.assertEqual(a.duration, 300)

    def test_mock_translate_still_works(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.srt")
            out = os.path.join(td, "out.en.srt")
            Path(src).write_text("1\n00:00:01,000 --> 00:00:02,000\nBonjour.\n\n", encoding="utf-8")
            rc = main(["--cli", src, "--lang", "fr", "--out", out, "--mock"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))


class AudioTrackTests(unittest.TestCase):
    def _tracks(self):
        # A typical European disc: French original 5.1, English stereo dub, commentary
        return tracks_from_ffprobe_json({"streams": [
            {"index": 1, "codec_type": "audio", "codec_name": "ac3", "channels": 6,
             "channel_layout": "5.1", "tags": {"language": "fre", "title": "Original"},
             "disposition": {"default": 1}},
            {"index": 2, "codec_type": "audio", "codec_name": "aac", "channels": 2,
             "channel_layout": "stereo", "tags": {"language": "eng", "title": "English Dolby"},
             "disposition": {"default": 0}},
            {"index": 3, "codec_type": "audio", "codec_name": "ac3", "channels": 2,
             "channel_layout": "stereo", "tags": {"language": "eng", "title": "Director Commentary"},
             "disposition": {"default": 0, "comment": 1}},
        ]})

    def test_labels_are_plain_english(self):
        tracks = self._tracks()
        self.assertEqual(format_track_label(tracks[0]), 'Track 1: French, AC3 5.1, "Original"')
        self.assertEqual(format_track_label(tracks[1]), 'Track 2: English, AAC stereo, "English Dolby"')
        self.assertIn("Commentary", format_track_label(tracks[2]))
        untagged = AudioTrack(0, 0, "", "aac", 2, "stereo", "", False, False)
        self.assertEqual(format_track_label(untagged), "Track 1: language not tagged, AAC stereo")

    def test_pick_matches_language_and_skips_commentary(self):
        tracks = self._tracks()
        self.assertEqual(pick_default_audio(tracks, "fr"), 0)
        self.assertEqual(pick_default_audio(tracks, "en"), 1)  # English Dolby, not commentary
        # Auto: prefer original / non-English, never commentary
        self.assertEqual(pick_default_audio(tracks, "auto"), 0)

    def test_auto_prefers_default_then_non_english(self):
        # Default English vs Italian dub: Auto keeps the disc default (usually the original).
        tracks = tracks_from_ffprobe_json({"streams": [
            {"index": 1, "codec_name": "aac", "channels": 2,
             "tags": {"language": "eng"}, "disposition": {"default": 1}},
            {"index": 2, "codec_name": "ac3", "channels": 6,
             "tags": {"language": "ita"}, "disposition": {"default": 0}},
        ]})
        self.assertEqual(pick_default_audio(tracks, "auto"), 0)
        self.assertEqual(pick_default_audio(tracks, "it"), 1)
        # No default flag: prefer the non-English track over English.
        tracks2 = tracks_from_ffprobe_json({"streams": [
            {"index": 1, "codec_name": "aac", "channels": 2,
             "tags": {"language": "eng"}, "disposition": {"default": 0}},
            {"index": 2, "codec_name": "ac3", "channels": 6,
             "tags": {"language": "ita"}, "disposition": {"default": 0}},
        ]})
        self.assertEqual(pick_default_audio(tracks2, "auto"), 1)

    def test_untagged_files_use_default_or_first_non_commentary(self):
        tracks = tracks_from_ffprobe_json({"streams": [
            {"index": 1, "codec_name": "aac", "channels": 2, "tags": {"title": "Commentary track"},
             "disposition": {"comment": 1}},
            {"index": 2, "codec_name": "aac", "channels": 2, "tags": {},
             "disposition": {"default": 1}},
        ]})
        self.assertEqual(pick_default_audio(tracks, "auto"), 1)
        self.assertEqual(pick_default_audio(tracks, "fr"), 1)

    def test_extract_maps_chosen_audio_index(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "clip.mkv")
            Path(src).write_bytes(b"fake")
            out = os.path.join(td, "clip.fr.srt")
            work = os.path.join(td, "work")
            os.makedirs(work)
            ffmpeg = os.path.join(td, "ffmpeg.exe")
            whisper = os.path.join(td, "whisper-cli.exe")
            model = os.path.join(td, "model.bin")
            Path(ffmpeg).write_text("")
            Path(whisper).write_text("")
            Path(model).write_bytes(b"x" * 2_000_000)
            seen = {}

            def run(args, cancel=None, log=None, on_output=None, cwd=None, env=None):
                if args and "ffmpeg" in os.path.basename(args[0]):
                    seen["ffmpeg"] = list(args)
                    Path(args[-1]).write_bytes(b"RIFF" + b"\x00" * 200)
                    return "ok"
                of = None
                for i, a in enumerate(args):
                    if a == "-of":
                        of = args[i + 1]
                Path(of + ".srt").write_text(
                    "1\n00:00:01,000 --> 00:00:02,000\nBonjour.\n\n", encoding="utf-8")
                return "ok"

            transcribe_file(
                src, out, engine="cpu", language="fr", audio_index=2,
                hooks={
                    "ffmpeg": ffmpeg, "whisper_exe": whisper, "model_path": model,
                    "run_proc": run, "work_dir": work,
                    "tracks": self._tracks(),
                },
            )
            args = seen["ffmpeg"]
            self.assertIn("-map", args)
            self.assertEqual(args[args.index("-map") + 1], "0:a:2")

    def test_cli_audio_track_is_one_based(self):
        a = _build_parser().parse_args(["--whisper", "film.mkv", "--lang", "fr", "--audio-track", "2"])
        self.assertEqual(a.audio_track, 2)



class CleanupTests(unittest.TestCase):
    def _cues(self, raw: str):
        cues, warns = parse_srt(raw)
        self.assertFalse(warns)
        return cues

    def test_cli_disables_text_context_and_nonspeech(self):
        args = whisper_cli_args("whisper-cli", "m.bin", "a.wav", "out", "fr", threads=4)
        self.assertEqual(args[args.index("--max-context") + 1], "0")
        self.assertIn("--suppress-nst", args)
        self.assertEqual(args[args.index("--no-speech-thold") + 1], "0.5")
        self.assertIn("--split-on-word", args)

    def test_drops_credits_and_collapses_ab_loop(self):
        # A short sample: credits, a little real talk, then a 2-line loop
        # that runs for "the rest of the film", plus a mid-loop split of the same sentence.
        parts = [
            "1\n00:00:00,000 --> 00:00:29,980\nSous-titrage Société Radio-Canada\n",
            "2\n00:00:30,020 --> 00:00:32,000\nBonjour à tous, et bienvenue ce\n",
            "3\n00:00:32,000 --> 00:00:32,490\nsoir.\n",
            "4\n00:00:40,000 --> 00:00:42,000\nJe suis vraiment désolée. Je ne peux pas rester\n",
            "5\n00:00:42,000 --> 00:00:42,600\nici plus longtemps.\n",
        ]
        # 20 more alternating copies (40 cues)
        n = 6
        t = 42600
        for i in range(20):
            parts.append(f"{n}\n{self._ts(t)} --> {self._ts(t+1400)}\nJe suis vraiment désolée. Je ne peux pas rester\n")
            n += 1
            t += 1400
            parts.append(f"{n}\n{self._ts(t)} --> {self._ts(t+600)}\nici plus longtemps.\n")
            n += 1
            t += 600
        # Mid-film split of the same loop sentence
        parts.append(f"{n}\n00:14:44,380 --> 00:14:47,268\nJe suis vraiment désolée.\n")
        n += 1
        parts.append(f"{n}\n00:14:47,268 --> 00:14:51,600\nJe ne peux pas rester\n")
        n += 1
        parts.append(f"{n}\n00:14:51,600 --> 00:14:54,380\nici plus longtemps.\n")
        n += 1
        parts.append(f"{n}\n01:18:54,380 --> 01:18:58,220\nSous-titrage Société Radio-Canada\n")
        raw = "\n".join(parts) + "\n"
        cues = self._cues(raw)
        self.assertGreater(len(cues), 40)
        out = cleanup_whisper_cues(cues)
        texts = [c.text.replace("\n", " ") for c in out]
        self.assertTrue(all("Sous-titrage" not in t and "Radio-Canada" not in t for t in texts))
        # Real opening + the first occurrence of the apology, not the hundreds of repeats.
        self.assertLessEqual(len(out), 5)
        self.assertGreaterEqual(len(out), 2)
        joined = " ".join(texts).lower()
        self.assertIn("bonjour", joined)
        self.assertIn("désolée", joined)
        self.assertIn("plus longtemps", joined)
        # The apology may stay as two cues or be merged into one sentence; never repeated.
        self.assertEqual(sum(1 for t in texts if "désolée" in t.lower() or "plus longtemps" in t.lower()), 1)
        # First apology pair keeps its original short timings, not the hour-long loop.
        sorry = [c for c in out if "désolée" in c.text.lower() or "plus longtemps" in c.text.lower()]
        self.assertTrue(all((c.end_ms - c.start_ms) < 5000 for c in sorry))
        self.assertLess(sorry[-1].end_ms, 60_000)

    def test_collapses_consecutive_duplicates_and_stretched_replay(self):
        raw = (
            "1\n00:01:10,460 --> 00:01:14,530\nUn étrange sentiment m'avait envahi\n\n"
            "2\n00:01:14,530 --> 00:01:18,560\ndepuis le jour où cette histoire a commencé,\n\n"
            "3\n00:01:19,340 --> 00:01:21,920\net je ne savais plus comment m'en sortir,\n\n"
            "4\n00:01:21,920 --> 00:01:23,960\nalors j'ai décidé de partir au matin.\n\n"
            # Same monologue replayed and stretched over silence:
            "5\n00:01:27,460 --> 00:01:42,560\nUn étrange sentiment m'avait envahi\n\n"
            "6\n00:01:42,560 --> 00:01:49,093\ndepuis le jour où\n\n"
            "7\n00:01:49,093 --> 00:01:57,440\ncette histoire a commencé,\n\n"
            "8\n00:01:57,440 --> 00:02:27,420\nalors j'ai décidé de partir au matin.\n\n"
            # 30-second repeats of a short 2-second line:
            "9\n00:03:15,880 --> 00:03:17,820\nTu n'auras pas le dernier mot.\n\n"
            "10\n00:03:27,400 --> 00:03:57,380\nTu n'auras pas le dernier mot.\n\n"
            "11\n00:03:57,380 --> 00:04:27,360\nTu n'auras pas le dernier mot.\n\n"
        )
        out = cleanup_whisper_cues(self._cues(raw))
        texts = [c.text.replace("\n", " ") for c in out]
        self.assertEqual(sum(1 for t in texts if "étrange sentiment" in t.lower()), 1)
        self.assertEqual(sum(1 for t in texts if "partir au matin" in t.lower()), 1)
        self.assertEqual(sum(1 for t in texts if "dernier mot" in t.lower()), 1)
        # Adjacent unfinished clauses may be merged; the replayed copies must be gone.
        self.assertGreaterEqual(len(out), 3)
        self.assertLessEqual(len(out), 5)
        self.assertTrue(any("histoire" in t or "sortir" in t for t in texts))

    def test_merges_tiny_sentence_fragment(self):
        raw = (
            "1\n00:00:31,970 --> 00:00:34,090\njardin après une longue journée de\n\n"
            "2\n00:00:34,090 --> 00:00:34,580\ntravail,\n\n"
            "3\n00:00:35,580 --> 00:00:38,160\nje n'entends plus aucune voix autour,\n\n"
        )
        out = cleanup_whisper_cues(self._cues(raw))
        self.assertEqual(len(out), 2)
        self.assertIn("travail", out[0].text)
        self.assertIn("journée", out[0].text)
        self.assertIn("voix", out[1].text)

    def test_keeps_ordinary_dialogue(self):
        raw = (
            "1\n00:00:01,000 --> 00:00:03,000\nBonjour, mon ami.\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\nComment allez-vous aujourd'hui ?\n\n"
            "3\n00:00:08,000 --> 00:00:09,000\nTrès bien, merci.\n\n"
        )
        out = cleanup_whisper_cues(self._cues(raw))
        self.assertEqual([c.text for c in out], [
            "Bonjour, mon ami.",
            "Comment allez-vous aujourd'hui ?",
            "Très bien, merci.",
        ])

    @staticmethod
    def _ts(ms: int) -> str:
        h, rem = divmod(ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"



class AudioTrackRefreshTests(unittest.TestCase):
    def test_missing_path_keeps_choose_a_video_first(self):
        tracks, err = audio_tracks_for_path("")
        self.assertEqual(tracks, [])
        self.assertEqual(err, CHOOSE_VIDEO_FIRST)
        tracks, err = audio_tracks_for_path("/no/such/file.mkv")
        self.assertEqual(tracks, [])
        self.assertEqual(err, CHOOSE_VIDEO_FIRST)

    def test_unexpected_probe_error_does_not_look_like_no_video(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "film.mkv")
            Path(path).write_bytes(b"x")
            with mock.patch("srt_translator.whisper.list_audio_tracks", side_effect=RuntimeError("boom")):
                tracks, err = audio_tracks_for_path(path)
            self.assertEqual(tracks, [])
            self.assertEqual(err, TRACKS_UNREADABLE)
            self.assertNotEqual(err, CHOOSE_VIDEO_FIRST)

    def test_successful_probe_returns_tracks(self):
        from srt_translator.whisper import AudioTrack
        fake = [AudioTrack(
            audio_index=0, stream_index=1, language_tag="fre", codec="ac3",
            channels=2, channel_layout="stereo", title="Original", is_default=True,
        )]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "film.mkv")
            Path(path).write_bytes(b"x")
            with mock.patch("srt_translator.whisper.list_audio_tracks", return_value=fake):
                tracks, err = audio_tracks_for_path(path)
            self.assertIsNone(err)
            self.assertEqual(len(tracks), 1)
            self.assertIn("French", format_track_label(tracks[0]))


class GuiImportTests(unittest.TestCase):
    def test_gui_imports_default_whisper_output(self):
        # v1.2.2 moved this to outpath.py and left it out of gui.py, so Browse
        # raised NameError after setting the video path and never filled the
        # audio-track dropdown. Check the source (tkinter may be missing in
        # some test Pythons) and import the GUI when tkinter is available.
        src = Path(__file__).resolve().parents[1] / "srt_translator" / "gui.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("default_whisper_output", text)
        # It must be imported, not only mentioned in a call.
        self.assertRegex(
            text,
            r"from \.outpath import \([^)]*default_whisper_output",
        )
        try:
            import tkinter  # noqa: F401
        except ImportError:
            return
        from srt_translator import gui
        self.assertTrue(callable(gui.default_whisper_output))
        self.assertEqual(
            gui.default_whisper_output("/films/Title (1976).mkv", "fr"),
            os.path.join("/films", "FRENCH.srt"),
        )
