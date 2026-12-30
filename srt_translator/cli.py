"""Headless entry point (also used for smoke-testing the packaged EXE with --mock)."""
import argparse
import os
import sys
import threading

from .config import load_config
from .engine import Cancelled, Options, translate_file
from .providers import FatalError, MockProvider, OllamaProvider, OpenAICompatProvider
from .srtfile import SrtError
from .outpath import default_output_path, default_whisper_output, source_language_sidecar
from .prompts import TRANSLATE_LANGS
from .whisper import (
    DEFAULT_MODEL_ID,
    WhisperError,
    transcribe_file,
)


def make_provider(cfg: dict, mock: bool = False, log=print, cancel=None):
    if mock:
        return MockProvider()
    if cfg.get("engine", "ollama") == "ollama":
        return OllamaProvider(cfg["ollama_model"], cfg["ollama_url"], cancel=cancel)
    return OpenAICompatProvider(cfg["api_key"], cfg["base_url"], cfg["model"], cfg.get("temperature"), log=log)


def make_options(cfg: dict, notes: str = "", character_names: str = "") -> Options:
    ctx = int(cfg.get("context_cues") or 12)
    look = int(cfg.get("lookahead_cues") or 6)
    refine = bool(cfg.get("refine", True))
    names = character_names or ""
    if cfg.get("engine", "ollama") == "ollama":
        return Options(batch_size=int(cfg["ollama_batch_size"]), context_cues=ctx,
                       lookahead_cues=look, film_notes=notes, character_names=names, refine=refine)
    return Options(batch_size=int(cfg["batch_size"]), context_cues=ctx,
                   lookahead_cues=look, film_notes=notes, character_names=names, refine=refine)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="SRT Translator")
    ap.add_argument("--cli", metavar="IN.srt", help="translate an existing SRT file")
    ap.add_argument("--whisper", metavar="VIDEO", help="make a timed SRT from a video or audio file")
    ap.add_argument("--lang", help="source language (fr/it/de/zh/yue/ja for translate; for Whisper also auto, es, sv, da, ...)")
    ap.add_argument("--out")
    ap.add_argument("--mock", action="store_true", help="use the offline mock provider (no network)")
    ap.add_argument("--engine", choices=["ollama", "online"], help="override the saved translation engine")
    ap.add_argument("--model", help="override the Ollama model name")
    ap.add_argument("--batch", type=int, help="override cues per request")
    ap.add_argument("--notes", default="")
    ap.add_argument("--names", default="", help="comma-separated character names to keep exactly")
    ap.add_argument("--refine", dest="refine", action="store_true", default=None)
    ap.add_argument("--no-refine", dest="refine", action="store_false")
    ap.add_argument("--log", help="also write the log to this file (the EXE has no console)")
    ap.add_argument("--whisper-engine", choices=["gpu", "cpu"], help="Whisper engine: gpu (fast) or cpu")
    ap.add_argument("--whisper-model", help="Whisper model id (default: large-v3-turbo-q5_0)")
    ap.add_argument("--duration", type=float, help="only transcribe the first N seconds")
    ap.add_argument("--audio-track", type=int, metavar="N",
                    help="1-based audio track number (e.g. 2 for Track 2). Default: auto-pick from --lang")
    ap.add_argument("--split-long-cues", dest="split_long_cues", action="store_true", default=None,
                    help="split cues that cannot fit 2 lines or exceed reading speed into sequential cues (on by default)")
    ap.add_argument("--no-split-long-cues", dest="split_long_cues", action="store_false",
                    help="keep original cue count and timestamps without splitting long cues")
    ap.add_argument("--then-translate", action="store_true",
                    help="after Whisper, translate the new SRT to English (fr/it/de/zh/yue/ja only)")
    return ap


def main(argv=None) -> int:
    ap = _build_parser()
    a = ap.parse_args(argv)
    if bool(a.cli) == bool(a.whisper):
        ap.error("specify either --cli IN.srt or --whisper VIDEO")

    cfg = load_config()
    if a.engine:
        cfg["engine"] = a.engine
    if a.model:
        cfg["ollama_model"] = a.model
    if a.refine is not None:
        cfg["refine"] = a.refine

    logf = open(a.log, "w", encoding="utf-8", buffering=1) if a.log else None

    def log(m):
        print(m)
        if logf:
            logf.write(m + "\n")

    cancel = threading.Event()
    try:
        if a.whisper:
            return _run_whisper(a, cfg, log, cancel)
        return _run_translate(a, cfg, log, cancel, a.cli, a.lang)
    finally:
        if logf:
            logf.close()


def _run_translate(a, cfg, log, cancel, src: str, lang: str) -> int:
    if not lang:
        log("ERROR: --lang is required when translating (fr, it, de, zh, yue or ja).")
        return 1
    lang = lang.lower()
    if lang in ("chinese", "mandarin"):
        lang = "zh"
    elif lang == "cantonese":
        lang = "yue"
    elif lang in ("jp", "jpn", "japanese"):
        lang = "ja"
    if lang not in TRANSLATE_LANGS:
        log("ERROR: translation supports --lang fr, it, de, zh (Chinese), yue (Cantonese) or ja (Japanese).")
        return 1
    out = a.out or default_output_path(src)
    opts = make_options(cfg, a.notes, getattr(a, "names", "") or "")
    if getattr(a, "split_long_cues", None) is not None:
        opts.split_long_cues = a.split_long_cues
    if a.batch:
        opts.batch_size = a.batch
    try:
        res = translate_file(src, lang, out, make_provider(cfg, a.mock, log, cancel), opts, log=log,
                             progress=lambda d, t: log(f"  {d}/{t}"), cancel=cancel)
    except (SrtError, FatalError, Cancelled) as e:
        log(f"ERROR: {e or 'cancelled'}")
        return 1
    log(f"Done: {res}")
    return 0


def _run_whisper(a, cfg, log, cancel) -> int:
    lang = (a.lang or cfg.get("whisper_language") or "auto").lower()
    engine = a.whisper_engine or cfg.get("whisper_engine") or "gpu"
    model = a.whisper_model or cfg.get("whisper_model") or DEFAULT_MODEL_ID
    en_out = None
    if a.then_translate:
        # English is the file players auto-load (video name + .srt).
        # The transcript is FRENCH.srt (etc.) in the same folder.
        en_out = a.out or default_output_path(a.whisper)
        out = default_whisper_output(a.whisper, lang)
        if os.path.abspath(out) == os.path.abspath(en_out):
            out = source_language_sidecar(a.whisper)
    else:
        out = a.out or default_whisper_output(a.whisper, lang)
    audio_index = None
    if a.audio_track is not None:
        if a.audio_track < 1:
            log("ERROR: --audio-track is a 1-based track number (1 is the first soundtrack).")
            return 1
        audio_index = a.audio_track - 1
    try:
        res = transcribe_file(
            a.whisper, out, engine=engine, model_id=model, language=lang,
            duration_s=a.duration, audio_index=audio_index, log=log,
            progress=lambda f, m: log(m), cancel=cancel,
        )
    except Cancelled:
        log("ERROR: cancelled")
        return 1
    except WhisperError as e:
        log(f"ERROR: {e}")
        return 1
    log(f"Done: {res.output} ({res.cues} cues)")
    if a.then_translate:
        tlang = res.language if res.language in TRANSLATE_LANGS else None
        if not tlang:
            log("ERROR: --then-translate needs a French, Italian, German, Chinese or Cantonese soundtrack "
                "(pick --lang fr/it/de/zh/yue/ja, or let auto-detect choose one of those).")
            return 1
        a.out = en_out
        return _run_translate(a, cfg, log, cancel, res.output, tlang)
    return 0


if __name__ == "__main__":
    sys.exit(main())
