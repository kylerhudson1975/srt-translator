"""Local whisper.cpp speech-to-text: a video or audio file -> timed source-language SRT."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from . import APP_NAME, __version__
from .config import config_dir
from .engine import Cancelled
from .outpath import default_whisper_output
from .srtfile import Cue, display_width, format_ms, is_cjk_text, parse_srt, reflow, timing_line, write_srt

WHISPER_RELEASE = "b5907"  # official Windows binaries; tagged v1.9.6 has none
CPU_ZIP_URL = (
    f"https://github.com/ggml-org/whisper.cpp/releases/download/{WHISPER_RELEASE}/"
    "whisper-bin-x64.zip"
)
CUDA_ZIP_URL = (
    f"https://github.com/ggml-org/whisper.cpp/releases/download/{WHISPER_RELEASE}/"
    "whisper-bin-win-cuda-12.4.0-x64.zip"
)
MODEL_BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"

MAX_LINE_CHARS = 42
MAX_CUE_MS = 7000

# Shown in the UI under the Engine dropdown (plain English).
ENGINE_HELP = (
    "GPU uses your graphics card and is much faster — a one-hour film might take "
    "around 5 to 15 minutes. The first time you use GPU, the app downloads the GPU "
    "software once (about 700 MB) and keeps it on this PC. CPU uses only the "
    "processor, so it is slower (a film can take a few hours), but it always works, "
    "even if the graphics card is busy or the GPU software is not installed yet."
)

# Shown in the UI under the Model dropdown (plain English).
MODEL_HELP = (
    "A bigger model hears speech more accurately, but it is slower and takes more "
    "space on your computer. The first time you pick a model, the app downloads it "
    "once and keeps it on this PC. Recommended: Large Turbo — nearly the accuracy of "
    "the biggest model, much faster, and it fits a 4 GB graphics card."
)

# Shown in the UI under the Language dropdown (plain English).
LANGUAGE_HELP = (
    "Pick the language spoken in the film if you know it — that is more accurate "
    "than Auto-detect. Auto-detect tries to guess the language for you, which usually "
    "works, but it can get the language wrong and it takes a little longer."
)

# Shown in the UI under the Audio track dropdown (plain English).
AUDIO_TRACK_HELP = (
    "Some films have more than one soundtrack: the original language, a dubbed version, "
    "or a commentary. Pick the one in the language you want subtitles for. The app "
    "suggests a match from the Language setting above, but you can change it."
)

WHISPER_ENGINE_LABELS = {
    "gpu": "GPU (graphics card, fast)",
    "cpu": "CPU (processor, slower, always works)",
}

DEFAULT_MODEL_ID = "large-v3-turbo-q5_0"

WHISPER_MODELS: List[dict] = [
    {
        "id": "tiny",
        "file": "ggml-tiny.bin",
        "label": "Tiny — fastest, rough accuracy (~75 MB)",
        "help": "Very small and very fast, but it often mishears words. Best only for a quick test.",
    },
    {
        "id": "base",
        "file": "ggml-base.bin",
        "label": "Base — fast, fair accuracy (~150 MB)",
        "help": "Still fast, and a bit more accurate than Tiny, but you will still see quite a few mistakes.",
    },
    {
        "id": "small",
        "file": "ggml-small.bin",
        "label": "Small — good balance (~500 MB)",
        "help": "A solid middle size: clearly better than Base, still reasonably quick.",
    },
    {
        "id": "medium",
        "file": "ggml-medium.bin",
        "label": "Medium — slower, more accurate (~1.5 GB)",
        "help": "More accurate than Small, especially on quieter or accented speech, but slower and uses more memory.",
    },
    {
        "id": DEFAULT_MODEL_ID,
        "file": "ggml-large-v3-turbo-q5_0.bin",
        "label": "Large Turbo (recommended) — nearly the best, fits a 4 GB graphics card (~550 MB)",
        "help": (
            "The recommended default. Nearly as accurate as the biggest model, much faster, "
            "and sized to fit a 4 GB graphics card. The first time you pick it, the app "
            "downloads it once and keeps it on this PC."
        ),
    },
    {
        "id": "large-v3",
        "file": "ggml-large-v3.bin",
        "label": "Large v3 — most accurate, slowest (~3 GB)",
        "help": (
            "The most accurate official model, but it is slower and may be tight or fail "
            "on a 4 GB graphics card. Use this only if Turbo is not good enough and you "
            "are willing to wait, or run it on the processor."
        ),
    },
]

WHISPER_LANGS: List[Tuple[str, str]] = [
    ("auto", "Auto-detect"),
    ("fr", "French"),
    ("it", "Italian"),
    ("de", "German"),
    ("es", "Spanish"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("en", "English"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("hu", "Hungarian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("fi", "Finnish"),
    ("no", "Norwegian"),
    ("ru", "Russian"),
    ("tr", "Turkish"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
]

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg", ".ts"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".opus"}

PROGRESS_RE = re.compile(
    r"(?:whisper_print_progress_callback:\s*(?:progress\s*=\s*)?|progress\s*[=:]?\s*)(\d{1,3})\s*%",
    re.I,
)
DETECTED_LANG_RE = re.compile(
    r"(?:auto[- ]?detected language|detected language)\s*[:=]\s*([a-z]{2,3})",
    re.I,
)
FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+)[.,](\d+)")
FFMPEG_TIME_RE = re.compile(r"time=\s*(\d+):(\d+):(\d+)[.,](\d+)")
FFMPEG_OUT_MS_RE = re.compile(r"out_time_ms=(\d+)")

LogFn = Callable[[str], None]
ProgressFn = Callable[[float, str], None]


class WhisperError(Exception):
    """User-facing failure from the subtitle-from-audio path."""


def model_by_id(model_id: str) -> dict:
    for m in WHISPER_MODELS:
        if m["id"] == model_id or m["file"] == model_id:
            return m
    raise WhisperError(
        f"Unknown model {model_id!r}. Choose one of: "
        + ", ".join(m["id"] for m in WHISPER_MODELS)
    )


def model_label(model_id: str) -> str:
    return model_by_id(model_id)["label"]


def lang_name(code: str) -> str:
    for c, n in WHISPER_LANGS:
        if c == code:
            return n
    return code


def lang_code_from_name(name: str) -> str:
    for c, n in WHISPER_LANGS:
        if n == name or c == name:
            return c
    return "auto"


def whisper_home() -> str:
    return os.path.join(config_dir(), "whisper")




def find_ffmpeg(explicit: Optional[str] = None) -> Optional[str]:
    if explicit and os.path.isfile(explicit):
        return explicit
    for key in ("FFMPEG", "FFMPEG_PATH"):
        p = os.environ.get(key)
        if p and os.path.isfile(p):
            return p
    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    home = os.path.expanduser("~")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    guesses = [
        os.path.join(local, "Microsoft", "WinGet", "Links", "ffmpeg.exe"),
        os.path.join(pf, "ffmpeg", "bin", "ffmpeg.exe"),
        os.path.join(pf86, "ffmpeg", "bin", "ffmpeg.exe"),
        os.path.join(home, "scoop", "shims", "ffmpeg.exe"),
        os.path.join(home, "AppData", "Local", "Microsoft", "WinGet", "Links", "ffmpeg.exe"),
    ]
    for g in guesses:
        if os.path.isfile(g):
            return g
    winget = os.path.join(local, "Microsoft", "WinGet", "Packages")
    if os.path.isdir(winget):
        try:
            for root, dirs, files in os.walk(winget):
                if "ffmpeg.exe" in files:
                    return os.path.join(root, "ffmpeg.exe")
                depth = root[len(winget):].count(os.sep)
                if depth > 5:
                    dirs.clear()
        except OSError:
            pass
    return None



# ISO 639-1 / 639-2 tags used in MKV/MP4 files, mapped to our language codes.
_LANG_ALIASES = {
    "fr": {"fr", "fre", "fra", "french"},
    "it": {"it", "ita", "italian"},
    "de": {"de", "ger", "deu", "german", "deutsch"},
    "es": {"es", "spa", "spanish", "castilian", "español", "espanol"},
    "sv": {"sv", "swe", "swedish", "svenska"},
    "da": {"da", "dan", "danish", "dansk"},
    "pt": {"pt", "por", "portuguese"},
    "nl": {"nl", "dut", "nld", "dutch", "flemish"},
    "en": {"en", "eng", "english"},
    "pl": {"pl", "pol", "polish"},
    "cs": {"cs", "cze", "ces", "czech"},
    "hu": {"hu", "hun", "hungarian"},
    "el": {"el", "gre", "ell", "greek"},
    "ro": {"ro", "rum", "ron", "romanian"},
    "fi": {"fi", "fin", "finnish"},
    "no": {"no", "nor", "nob", "nno", "norwegian"},
    "ru": {"ru", "rus", "russian"},
    "tr": {"tr", "tur", "turkish"},
    "ja": {"ja", "jpn", "japanese"},
    "ko": {"ko", "kor", "korean"},
    "zh": {"zh", "chi", "zho", "cmn", "chinese", "mandarin"},
    "yue": {"yue", "cantonese"},
    "ar": {"ar", "ara", "arabic"},
}
_TAG_TO_CODE = {alias: code for code, aliases in _LANG_ALIASES.items() for alias in aliases}

_COMMENTARY_RE = re.compile(
    r"\b(commentary|commentaries|commentator|described|description|descriptive|"
    r"audio\s*description|\bad\b|dvs|narrative\s+description|directors?\s*comments?)\b",
    re.I,
)
_ORIGINAL_RE = re.compile(r"\b(original|orig(?:inal)?\s*audio|vo\s*originale|version\s*originale)\b", re.I)

_CODEC_LABELS = {
    "ac3": "AC3", "eac3": "E-AC3", "aac": "AAC", "dts": "DTS", "dca": "DTS",
    "truehd": "TrueHD", "mlp": "TrueHD", "flac": "FLAC", "mp3": "MP3",
    "mp2": "MP2", "opus": "Opus", "vorbis": "Vorbis", "pcm_s16le": "PCM",
    "pcm_s24le": "PCM", "pcm_bluray": "PCM", "wmav2": "WMA", "wmapro": "WMA",
    "alac": "ALAC", "libopus": "Opus",
}


@dataclass
class AudioTrack:
    """One audio stream in a video/audio file, for the Audio track dropdown."""
    audio_index: int          # 0-based among audio streams; used with -map 0:a:N
    stream_index: int         # absolute index in the file
    language_tag: str         # raw tag from the file (eng, fre, ...) or ""
    codec: str
    channels: int
    channel_layout: str
    title: str
    is_default: bool = False
    is_commentary: bool = False

    @property
    def lang_code(self) -> Optional[str]:
        tag = (self.language_tag or "").strip().lower()
        if not tag or tag in {"und", "unk", "unknown", "none"}:
            return None
        return _TAG_TO_CODE.get(tag, tag if len(tag) == 2 else None)


def find_ffprobe(explicit: Optional[str] = None, ffmpeg_path: Optional[str] = None) -> Optional[str]:
    """Find ffprobe, usually sitting next to ffmpeg."""
    if explicit and os.path.isfile(explicit):
        return explicit
    for key in ("FFPROBE", "FFPROBE_PATH"):
        p = os.environ.get(key)
        if p and os.path.isfile(p):
            return p
    found = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if found:
        return found
    siblings = []
    for src in (ffmpeg_path, find_ffmpeg()):
        if src:
            folder = os.path.dirname(src)
            siblings.append(os.path.join(folder, "ffprobe.exe"))
            siblings.append(os.path.join(folder, "ffprobe"))
    for p in siblings:
        if os.path.isfile(p):
            return p
    return None


def normalize_lang_tag(tag: Optional[str]) -> Optional[str]:
    if not tag:
        return None
    t = tag.strip().lower()
    if not t or t in {"und", "unk", "unknown", "none", "auto"}:
        return None
    return _TAG_TO_CODE.get(t, t if len(t) == 2 else None)


def _is_commentary(title: str, disposition: Optional[dict] = None) -> bool:
    if _COMMENTARY_RE.search(title or ""):
        return True
    disp = disposition or {}
    for key in ("comment", "descriptions", "visual_impaired", "hearing_impaired"):
        if disp.get(key) in (1, "1", True):
            return True
    return False


def _is_original_title(title: str) -> bool:
    return bool(_ORIGINAL_RE.search(title or ""))


def _channel_label(channels: int, layout: str) -> str:
    layout = (layout or "").strip().lower().replace("(", "").replace(")", "")
    if layout in {"stereo", "2.0", "2.0(side)"}:
        return "stereo"
    if layout in {"5.1", "5.1(side)", "5.1(back)", "5.1(rear)"}:
        return "5.1"
    if layout in {"7.1", "7.1(wide)", "7.1(wide-side)", "7.1(rear)"}:
        return "7.1"
    if layout in {"mono", "1.0"}:
        return "mono"
    if layout and any(ch.isdigit() for ch in layout) and "." in layout:
        return layout.split("(")[0]
    if channels == 1:
        return "mono"
    if channels == 2:
        return "stereo"
    if channels == 6:
        return "5.1"
    if channels == 8:
        return "7.1"
    if channels and channels > 0:
        return f"{channels} ch"
    return ""


def _codec_label(codec: str) -> str:
    c = (codec or "").strip().lower()
    if not c:
        return ""
    return _CODEC_LABELS.get(c, c.upper() if len(c) <= 6 else codec)


def tracks_from_ffprobe_json(data: dict) -> List[AudioTrack]:
    """Build AudioTrack values from an ffprobe -of json object."""
    streams = data.get("streams") or []
    tracks: List[AudioTrack] = []
    for i, st in enumerate(streams):
        if (st.get("codec_type") or "audio") not in ("audio", None, ""):
            continue
        tags = st.get("tags") or {}
        # tags may use any case
        tagmap = {str(k).lower(): v for k, v in tags.items()}
        title = str(tagmap.get("title") or "").strip()
        lang = str(tagmap.get("language") or tagmap.get("lang") or "").strip()
        disp = st.get("disposition") or {}
        try:
            channels = int(st.get("channels") or 0)
        except (TypeError, ValueError):
            channels = 0
        try:
            stream_index = int(st.get("index", i))
        except (TypeError, ValueError):
            stream_index = i
        tracks.append(AudioTrack(
            audio_index=len(tracks),
            stream_index=stream_index,
            language_tag=lang,
            codec=str(st.get("codec_name") or ""),
            channels=channels,
            channel_layout=str(st.get("channel_layout") or ""),
            title=title,
            is_default=disp.get("default") in (1, "1", True),
            is_commentary=_is_commentary(title, disp),
        ))
    return tracks


def format_track_label(track: AudioTrack) -> str:
    """Plain label for the dropdown, e.g. Track 2: French, AC3 5.1, \"Original\"."""
    lang = lang_name(track.lang_code) if track.lang_code else "language not tagged"
    # lang_name("xx") returns the code if unknown; that's fine
    bits = [lang]
    codec = _codec_label(track.codec)
    ch = _channel_label(track.channels, track.channel_layout)
    mid = " ".join(x for x in (codec, ch) if x)
    if mid:
        bits.append(mid)
    label = f"Track {track.audio_index + 1}: " + ", ".join(bits)
    if track.title:
        label += f', "{track.title}"'
    return label


def pick_default_audio(tracks: List[AudioTrack], language: str = "auto") -> int:
    """Choose a 0-based audio index. Never auto-picks commentary/described tracks."""
    if not tracks:
        return 0
    eligible = [t for t in tracks if not t.is_commentary] or list(tracks)
    want = normalize_lang_tag(language) if language and language != "auto" else None

    def score(t: AudioTrack) -> tuple:
        # Higher is better. Commentary is last-resort only (if nothing else exists).
        if t.is_commentary and t not in eligible:
            base = -1000
        elif t.is_commentary:
            base = -100
        else:
            base = 0
        lang_hit = 0
        if want and t.lang_code == want:
            lang_hit = 80
        elif want and t.title and want in _LANG_ALIASES.get(want, set()) | {want}:
            # title mentions the language name
            title_l = t.title.lower()
            if any(alias in title_l for alias in _LANG_ALIASES.get(want, set()) if len(alias) >= 3):
                lang_hit = 50
        original = 25 if _is_original_title(t.title) else 0
        default = 20 if t.is_default else 0
        if want:
            # When the user picked a language, a tag match beats original/default.
            non_en = 0
        else:
            # Auto: prefer original/default first, then a non-English track.
            # (The default audio track is usually the original language.)
            if t.lang_code and t.lang_code != "en":
                non_en = 12
            elif not t.lang_code:
                non_en = 4  # untagged is often the original on foreign discs
            else:
                non_en = 0
        # Stable tie-break: earlier track
        return (base + lang_hit + original + default + non_en, -t.audio_index)

    if want:
        matched = [t for t in eligible if t.lang_code == want]
        if matched:
            eligible = matched
    return max(eligible, key=score).audio_index


def list_audio_tracks(
    path: str,
    ffprobe: Optional[str] = None,
    ffmpeg_path: Optional[str] = None,
) -> List[AudioTrack]:
    """Run ffprobe and return every audio stream in the file."""
    if not path or not os.path.isfile(path):
        raise WhisperError("Please choose an existing video or audio file.")
    probe = ffprobe or find_ffprobe(ffmpeg_path=ffmpeg_path)
    if not probe:
        raise WhisperError(
            "ffprobe was not found next to FFmpeg, so the app cannot list audio tracks. "
            "The first soundtrack will be used if you continue."
        )
    args = [
        probe, "-v", "error",
        "-show_streams", "-select_streams", "a",
        "-show_entries", "stream=index,codec_name,codec_type,channels,channel_layout:"
                         "stream_tags=language,title,lang:"
                         "stream_disposition=default,comment,descriptions,visual_impaired,hearing_impaired",
        "-of", "json",
        path,
    ]
    flags = 0
    if sys.platform.startswith("win"):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30, creationflags=flags,
        )
    except OSError as e:
        raise WhisperError(f"Could not start ffprobe: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise WhisperError("ffprobe took too long to read this file.") from e
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise WhisperError(f"Could not read audio tracks: {err[:400]}")
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError as e:
        raise WhisperError("ffprobe returned unreadable track information.") from e
    tracks = tracks_from_ffprobe_json(data)
    if not tracks:
        raise WhisperError("This file has no audio track.")
    # Renumber in case a non-audio stream slipped through
    for i, t in enumerate(tracks):
        t.audio_index = i
    return tracks


CHOOSE_VIDEO_FIRST = "Choose a video first"
READING_TRACKS = "Reading audio tracks…"
TRACKS_UNREADABLE = "Could not read audio tracks — the first soundtrack will be used"


def audio_tracks_for_path(path: str) -> Tuple[List[AudioTrack], Optional[str]]:
    """Return (tracks, placeholder). placeholder is None when tracks were read successfully.

    A missing path yields "Choose a video first". Any probe failure yields TRACKS_UNREADABLE
    so a typo or unexpected exception cannot leave the dropdown stuck on the first message
    after the user has already picked a file.
    """
    path = os.path.normpath(path.strip()) if path else ""
    if not path or not os.path.isfile(path):
        return [], CHOOSE_VIDEO_FIRST
    try:
        return list_audio_tracks(path), None
    except WhisperError:
        return [], TRACKS_UNREADABLE
    except Exception:
        return [], TRACKS_UNREADABLE


def _hms_to_ms(h, m, s, frac) -> int:
    frac = str(frac).ljust(3, "0")[:3]
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(frac)


def parse_progress_line(line: str) -> Optional[int]:
    m = PROGRESS_RE.search(line)
    if not m:
        return None
    pct = int(m.group(1))
    return max(0, min(100, pct))


def parse_detected_language(text: str) -> Optional[str]:
    m = DETECTED_LANG_RE.search(text)
    if not m:
        return None
    return m.group(1).lower()


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _kill_tree(pid: int) -> None:
    if pid <= 0:
        return
    if sys.platform.startswith("win"):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def run_proc(
    args: List[str],
    cancel=None,
    log: Optional[LogFn] = None,
    on_output: Optional[Callable[[str], None]] = None,
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
) -> str:
    """Run a process, stream combined output, and kill the whole tree on Cancel."""
    _check_cancel(cancel)
    flags = 0
    if sys.platform.startswith("win"):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    try:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=cwd,
            env=env,
            creationflags=flags,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        raise WhisperError(f"Could not start {os.path.basename(args[0])}: {e}") from e
    chunks: List[str] = []
    try:
        assert proc.stdout is not None
        while True:
            if cancel is not None and cancel.is_set():
                _kill_tree(proc.pid)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise Cancelled()
            line = proc.stdout.readline()
            if line == "" and proc.poll() is not None:
                break
            if not line:
                time.sleep(0.05)
                continue
            chunks.append(line)
            if on_output:
                on_output(line.rstrip("\r\n"))
        rc = proc.wait()
    except Cancelled:
        raise
    except Exception:
        _kill_tree(proc.pid)
        raise
    text = "".join(chunks)
    if rc != 0:
        tail = text[-2000:] if text else f"exit code {rc}"
        raise WhisperError(
            f"{os.path.basename(args[0])} failed (exit {rc}).\n{tail.strip()}"
        )
    return text


def download_file(
    url: str,
    dest: str,
    progress: Optional[ProgressFn] = None,
    cancel=None,
    log: Optional[LogFn] = None,
    label: str = "Downloading",
) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return
    _check_cancel(cancel)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"SRT-Translator/{__version__}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            last_report = 0.0
            with open(tmp, "wb") as f:
                while True:
                    _check_cancel(cancel)
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    now = time.time()
                    if progress and (now - last_report > 0.2 or (total and got >= total)):
                        last_report = now
                        if total:
                            pct = 100.0 * got / total
                            mb = got / (1024 * 1024)
                            tot = total / (1024 * 1024)
                            progress(got / total, f"{label}: {mb:.0f} of {tot:.0f} MB ({pct:.0f}%)")
                        else:
                            progress(0, f"{label}: {got / (1024 * 1024):.0f} MB")
    except Cancelled:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    except Exception as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise WhisperError(f"Download failed ({url}): {e}") from e
    os.replace(tmp, dest)
    if log:
        log(f"Saved {os.path.basename(dest)} ({os.path.getsize(dest):,} bytes).")


def _safe_extract(zip_path: str, dest: str) -> None:
    dest = os.path.abspath(dest)
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = os.path.abspath(os.path.join(dest, info.filename))
            if not (target == dest or target.startswith(dest + os.sep)):
                raise WhisperError(f"Unsafe zip entry: {info.filename}")
        zf.extractall(dest)


def _find_whisper_exe(root: str) -> Optional[str]:
    names = {"whisper-cli.exe", "whisper.exe", "main.exe", "whisper-cli", "whisper", "main"}
    # Prefer a file sitting next to DLLs at the shallowest depth.
    found: List[Tuple[int, str]] = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower() in {n.lower() for n in names} or fn in names:
                path = os.path.join(dirpath, fn)
                if os.path.isfile(path) and (
                    fn.lower().endswith(".exe") or os.access(path, os.X_OK) or not sys.platform.startswith("win")
                ):
                    depth = dirpath[len(root):].count(os.sep)
                    # Prefer whisper-cli over main/whisper
                    rank = 0 if "cli" in fn.lower() else 1
                    found.append((rank, depth, path))
    if not found:
        return None
    found.sort()
    return found[0][2]


def ensure_binary(
    engine: str,
    progress: Optional[ProgressFn] = None,
    cancel=None,
    log: Optional[LogFn] = None,
    download=download_file,
    home: Optional[str] = None,
) -> str:
    """Return the path to whisper-cli for the chosen engine, downloading if needed."""
    engine = (engine or "gpu").lower()
    if engine not in ("gpu", "cpu"):
        raise WhisperError("Engine must be GPU or CPU.")
    root = home or whisper_home()
    folder = os.path.join(root, "bin-gpu" if engine == "gpu" else "bin-cpu")
    existing = _find_whisper_exe(folder) if os.path.isdir(folder) else None
    if existing:
        return existing
    url = CUDA_ZIP_URL if engine == "gpu" else CPU_ZIP_URL
    zip_path = os.path.join(root, "whisper-cuda.zip" if engine == "gpu" else "whisper-cpu.zip")
    if log:
        kind = "GPU software (about 700 MB, one time)" if engine == "gpu" else "CPU engine (small, one time)"
        log(f"Downloading the {kind}...")
    if progress:
        progress(0, "Downloading engine...")
    download(url, zip_path, progress=progress, cancel=cancel, log=log, label="Downloading engine")
    _check_cancel(cancel)
    if log:
        log("Unpacking the engine...")
    staging = folder + ".staging"
    if os.path.isdir(staging):
        shutil.rmtree(staging, ignore_errors=True)
    _safe_extract(zip_path, staging)
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    if os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)
    os.replace(staging, folder)
    exe = _find_whisper_exe(folder)
    if not exe:
        raise WhisperError(
            "The engine downloaded, but the whisper program was not found inside it. "
            "Try again, or switch Engine to CPU."
        )
    try:
        os.remove(zip_path)
    except OSError:
        pass
    if log:
        log(f"Engine ready: {exe}")
    return exe


def ensure_model(
    model_id: str,
    progress: Optional[ProgressFn] = None,
    cancel=None,
    log: Optional[LogFn] = None,
    download=download_file,
    home: Optional[str] = None,
) -> str:
    info = model_by_id(model_id)
    models_dir = os.path.join(home or whisper_home(), "models")
    os.makedirs(models_dir, exist_ok=True)
    dest = os.path.join(models_dir, info["file"])
    if os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000:
        return dest
    url = MODEL_BASE_URL + info["file"]
    if log:
        log(f"Downloading model {info['label']}...")
    if progress:
        progress(0, "Downloading model...")
    download(url, dest, progress=progress, cancel=cancel, log=log, label="Downloading model")
    if not os.path.isfile(dest) or os.path.getsize(dest) < 1_000_000:
        raise WhisperError(f"The model file looks incomplete: {dest}")
    return dest


# Credit / boilerplate lines Whisper often invents over silence, music, or logos.
_BOILERPLATE_RE = re.compile(
    r"""
    ^\s*(
        sous-titrage\b.* |
        .*soci[eé]t[eé]\s+radio[- ]?canada.* |
        (subtitles?|sous-titres?)\s*(by|par|:)\b.* |
        transcribed\s+by\b.* |
        thank\s+you\s+for\s+watching\b.* |
        www\.\S+ |
        \[+\s*(music|musique|applause|applaudissements|silence)\s*\]+ |
        \(+\s*(music|musique|applause|applaudissements|silence)\s*\)+ |
        ♪+ |
        \*+
    )\s*$
    """,
    re.IGNORECASE | re.VERBOSE | re.DOTALL,
)

# A cue this long that restates recent text is almost always a loop over silence/music.
_STRETCH_REPLAY_MS = 8000
_REPLAY_WINDOW_MS = 90_000
_MERGE_GAP_MS = 600
_SHORT_FRAG_MS = 800


def _norm_text(text: str) -> str:
    """Lowercase, strip accents and punctuation, squeeze spaces — for loop matching only."""
    t = (text or "").replace("\r", " ").replace("\n", " ").lower()
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = re.sub(r"[^\w\s']+", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def _is_boilerplate(text: str) -> bool:
    flat = " ".join((text or "").split())
    if not flat:
        return True
    return bool(_BOILERPLATE_RE.match(flat))


def _is_piece_of(piece: str, whole: str) -> bool:
    """True if `piece` is `whole` or a contiguous word-span of it (2+ words)."""
    if not piece or not whole:
        return False
    if piece == whole:
        return True
    pw, ww = piece.split(), whole.split()
    if len(pw) < 2:
        return False
    if len(pw) > len(ww):
        return False
    for i in range(len(ww) - len(pw) + 1):
        if ww[i : i + len(pw)] == pw:
            return True
    return False


def _copy_cue(c: Cue, text: Optional[str] = None, start: Optional[int] = None, end: Optional[int] = None) -> Cue:
    text = c.text if text is None else text
    start = c.start_ms if start is None else start
    end = c.end_ms if end is None else end
    return Cue(c.number, timing_line(start, end), text, start, end, c.repaired)


def _in_cycle(norm: str, cycle: List[str]) -> bool:
    if not norm:
        return False
    if norm in cycle:
        return True
    joined = " ".join(cycle)
    if _is_piece_of(norm, joined):
        return True
    return any(_is_piece_of(norm, part) for part in cycle if part)


def _collapse_repeats(cues: List[Cue]) -> List[Cue]:
    """Keep the first line (or first A+B pair) of a Whisper repeat/loop; drop the rest."""
    out: List[Cue] = []
    i = 0
    n = len(cues)
    while i < n:
        cur = cues[i]
        cn = _norm_text(cur.text)
        if i + 1 < n:
            nn = _norm_text(cues[i + 1].text)
            if cn and nn and cn == nn:
                j = i + 1
                while j < n and _norm_text(cues[j].text) == cn:
                    j += 1
                out.append(cur)
                i = j
                continue
            if cn and nn and cn != nn:
                cycle = [cn, nn]
                j = i + 2
                while j < n and _in_cycle(_norm_text(cues[j].text), cycle):
                    j += 1
                cycle_len = j - i
                words = len(cn.split()) + len(nn.split())
                # Short back-and-forth ("Oui." / "Non.") can be real; long phrases or
                # long runs are the hallucination pattern.
                if cycle_len >= 3 and (cycle_len >= 6 or words >= 5):
                    out.append(cur)
                    out.append(cues[i + 1])
                    i = j
                    continue
        out.append(cur)
        i += 1
    return out


def _drop_stretched_replays(cues: List[Cue]) -> List[Cue]:
    """Drop a cue that restates recent text, especially when stretched over silence."""
    out: List[Cue] = []
    for c in cues:
        nrm = _norm_text(c.text)
        dur = c.end_ms - c.start_ms
        words = len(nrm.split()) if nrm else 0
        drop = False
        if nrm and words >= 3:
            window_start = c.start_ms - _REPLAY_WINDOW_MS
            for prev in out:
                if prev.end_ms < window_start and prev.start_ms < window_start:
                    continue
                pn = _norm_text(prev.text)
                if not pn:
                    continue
                if nrm == pn and (dur >= _STRETCH_REPLAY_MS or words >= 4):
                    drop = True
                    break
                # Split replay of a line already spoken ("depuis que je sais" after the full sentence).
                if _is_piece_of(nrm, pn):
                    drop = True
                    break
        if not drop:
            out.append(c)
    return out


def _drop_global_loops(cues: List[Cue]) -> List[Cue]:
    """If a long phrase comes back later with no new neighbours, keep only the first time."""
    counts = {}
    norms = [_norm_text(c.text) for c in cues]
    for nrm in norms:
        if nrm and len(nrm.split()) >= 4:
            counts[nrm] = counts.get(nrm, 0) + 1
    looped = {nrm for nrm, n in counts.items() if n >= 3}
    if not looped:
        return cues
    seen = set()
    out: List[Cue] = []
    for c, nrm in zip(cues, norms):
        if nrm in looped:
            if nrm in seen:
                continue
            seen.add(nrm)
        out.append(c)
    return out


def _merge_short_fragments(cues: List[Cue], max_chars: int = MAX_LINE_CHARS, max_ms: int = MAX_CUE_MS) -> List[Cue]:
    """Join a tiny leftover ('rêve,') onto the cue it belongs with."""
    if not cues:
        return []
    out = [_copy_cue(cues[0])]
    for c in cues[1:]:
        prev = out[-1]
        gap = c.start_ms - prev.end_ms
        if is_cjk_text(prev.text or "") or is_cjk_text(c.text or ""):
            a_flat = "".join((prev.text or "").split())
            b_flat = "".join((c.text or "").split())
        else:
            a_flat = " ".join((prev.text or "").split())
            b_flat = " ".join((c.text or "").split())
        combined = _join_text(a_flat, b_flat)
        dur = c.end_ms - prev.start_ms
        short_b = (c.end_ms - c.start_ms) < _SHORT_FRAG_MS or _text_len(b_flat) <= 12
        a_open = bool(a_flat) and not _SENTENCE_END_RE.search(a_flat)
        can = (
            -50 <= gap <= _MERGE_GAP_MS
            and dur <= max_ms
            and _text_len(combined) <= max_chars * 2
            and (short_b or a_open)
            # Don't glue two finished sentences just because the gap is 0.
            and (a_open or short_b)
        )
        if can:
            out[-1] = _copy_cue(prev, text=combined, start=prev.start_ms, end=max(prev.end_ms, c.end_ms))
        else:
            out.append(_copy_cue(c))
    return out


def cleanup_whisper_cues(cues: List[Cue]) -> List[Cue]:
    """Remove Whisper hallucinations: credits, loops, stretched replays; merge tiny fragments.

    Timings of the kept cues stay as Whisper assigned them (we do not stretch a
    2-second line over the minutes of silence it was later looped across).
    """
    kept: List[Cue] = []
    for c in cues:
        text = _strip_leaked_index((c.text or "").replace("\r", ""))
        if not text.strip():
            continue
        if (c.end_ms - c.start_ms) <= 0:
            continue
        if _is_boilerplate(text):
            continue
        kept.append(_copy_cue(c, text=text))
    kept = _collapse_repeats(kept)
    kept = _drop_stretched_replays(kept)
    kept = _drop_global_loops(kept)
    kept = _merge_short_fragments(kept)
    # Loop collapse can leave a 40 ms sliver at the end of a long repeat.
    kept = [c for c in kept if (c.end_ms - c.start_ms) >= 200]
    for i, c in enumerate(kept, 1):
        c.number = str(i)
        c.timing = timing_line(c.start_ms, c.end_ms)
    return kept


def polish_cues(cues: List[Cue], max_chars: int = MAX_LINE_CHARS, max_ms: int = MAX_CUE_MS) -> List[Cue]:
    """Reflow lines and split cues that run on too long."""
    out: List[Cue] = []
    for c in cues:
        text = _strip_leaked_index((c.text or "").replace("\r", ""))
        text = reflow(text, max_chars)
        pieces = _split_cue(c.start_ms, c.end_ms, text, max_chars, max_ms)
        out.extend(pieces)
    for i, c in enumerate(out, 1):
        c.number = str(i)
        c.timing = timing_line(c.start_ms, c.end_ms)
    return out


def _strip_leaked_index(text: str) -> str:
    """Drop a trailing cue-number line that some Whisper SRT files leave in the body."""
    lines = text.replace("\r", "").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip().isdigit() and len(lines[-1].strip()) <= 6:
        lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


_SENTENCE_END_RE = re.compile(r"[.!?…。！？]$")


def _join_text(a: str, b: str) -> str:
    """Join two pieces of cue text. Chinese pieces are joined without a space."""
    a = (a or "").strip()
    b = (b or "").strip()
    if not a:
        return b
    if not b:
        return a
    if is_cjk_text(a) or is_cjk_text(b):
        if a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
            return a + " " + b
        return a + b
    return a + " " + b


def _text_len(s: str) -> int:
    return display_width(s) if is_cjk_text(s) else len(s)


def _parts_for_split(text: str) -> List[str]:
    if is_cjk_text(text):
        flat = "".join(text.split())
        parts = [p for p in re.split(r"(?<=[。！？!?…])", flat) if p]
        if len(parts) >= 2:
            return parts
        # No spaces between words: split a long Chinese line in the middle.
        if len(flat) < 8:
            return [flat] if flat else []
        mid = len(flat) // 2
        return [flat[:mid], flat[mid:]]
    flat = " ".join(text.split())
    parts = [p.strip() for p in re.split(r"(?<=[.!?…])\s+", flat) if p.strip()]
    if len(parts) >= 2:
        return parts
    words = flat.split()
    # Short captions over a long pause should stay one cue, not "C'est" / "bon."
    if len(words) < 8:
        return [flat] if flat else []
    mid = max(1, len(words) // 2)
    return [" ".join(words[:mid]), " ".join(words[mid:])]


def _split_cue(start: int, end: int, text: str, max_chars: int, max_ms: int, depth: int = 0) -> List[Cue]:
    dur = max(0, end - start)
    if not text:
        return [Cue("1", timing_line(start, end), "", start, end, False)]
    if dur <= max_ms or depth >= 3:
        return [Cue("1", timing_line(start, end), text, start, end, False)]
    parts = _parts_for_split(text)
    if len(parts) < 2:
        return [Cue("1", timing_line(start, end), text, start, end, False)]
    weights = [max(len(p), 1) for p in parts]
    total = sum(weights)
    t = start
    out: List[Cue] = []
    for i, p in enumerate(parts):
        if i == len(parts) - 1:
            stop = end
        else:
            span = int(round(dur * weights[i] / total))
            stop = min(end, max(t + 400, t + span))
        if stop <= t:
            stop = min(end, t + 400)
        piece = reflow(p, max_chars)
        if (stop - t) > max_ms and depth < 2 and len(p.split()) >= 4:
            out.extend(_split_cue(t, stop, piece, max_chars, max_ms, depth + 1))
        else:
            out.append(Cue("1", timing_line(t, stop), piece, t, stop, True))
        t = stop
    return out or [Cue("1", timing_line(start, end), text, start, end, False)]


def _extract_audio(
    ffmpeg: str,
    src: str,
    wav: str,
    cancel=None,
    log: Optional[LogFn] = None,
    progress: Optional[ProgressFn] = None,
    duration_s: Optional[float] = None,
    audio_index: int = 0,
    run=run_proc,
) -> None:
    args = [ffmpeg, "-y", "-hide_banner"]
    if duration_s and duration_s > 0:
        args += ["-t", str(duration_s)]
    args += ["-i", src]
    if audio_index is not None and audio_index >= 0:
        args += ["-map", f"0:a:{int(audio_index)}"]
    args += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav]
    if log:
        log("Pulling the sound out of the file with FFmpeg...")
    duration_ms = int(duration_s * 1000) if duration_s else 0

    def on_out(line: str):
        nonlocal duration_ms
        m = FFMPEG_DURATION_RE.search(line)
        if m and not duration_s:
            duration_ms = _hms_to_ms(*m.groups())
        cur = None
        m2 = FFMPEG_OUT_MS_RE.search(line)
        if m2:
            cur = int(m2.group(1)) // 1000  # microseconds -> ms? out_time_ms is microseconds in some builds
            # ffmpeg -progress uses out_time_ms in microseconds despite the name.
            if cur > 10_000_000:
                cur = cur // 1000
        else:
            m3 = FFMPEG_TIME_RE.search(line)
            if m3:
                cur = _hms_to_ms(*m3.groups())
        if progress and cur is not None and duration_ms > 0:
            frac = min(1.0, cur / duration_ms)
            progress(0.05 + 0.10 * frac, f"Extracting audio… {frac * 100:.0f}%")

    run(args, cancel=cancel, log=log, on_output=on_out)
    if not os.path.isfile(wav) or os.path.getsize(wav) < 100:
        raise WhisperError("FFmpeg ran, but no audio was produced. Does this file have a sound track?")


def whisper_cli_args(
    exe: str,
    model: str,
    wav: str,
    out_base: str,
    language: str,
    threads: Optional[int] = None,
) -> List[str]:
    """CLI for whisper.cpp. --max-context 0 stops it repeating the last line over silence."""
    if threads is None:
        threads = min(8, os.cpu_count() or 4)
    return [
        exe,
        "-m", model,
        "-f", wav,
        "-l", language or "auto",
        "-osrt",
        "-of", out_base,
        "--max-len", str(MAX_LINE_CHARS),
        "--split-on-word",
        # Without this, Whisper conditions on its previous text and can loop one
        # phrase for the rest of the film (the classic music/silence hallucination).
        "--max-context", "0",
        "--suppress-nst",
        "--no-speech-thold", "0.5",
        "--print-progress",
        "-t", str(threads),
    ]


def _run_whisper(
    exe: str,
    model: str,
    wav: str,
    out_base: str,
    language: str,
    cancel=None,
    log: Optional[LogFn] = None,
    progress: Optional[ProgressFn] = None,
    run=run_proc,
) -> Tuple[str, Optional[str]]:
    threads = min(8, os.cpu_count() or 4)
    args = whisper_cli_args(exe, model, wav, out_base, language, threads=threads)
    detected = None
    if log:
        log("Listening to the audio (this is the slow step)...")

    def on_out(line: str):
        nonlocal detected
        lang = parse_detected_language(line)
        if lang:
            detected = lang
        pct = parse_progress_line(line)
        if progress and pct is not None:
            progress(0.15 + 0.80 * (pct / 100.0), f"Transcribing… {pct}%")
        # Keep the log tidy: only pass through short, useful lines.
        if log and line and not line.startswith("[") and "whisper_print" not in line.lower():
            low = line.lower()
            if "error" in low or "detected language" in low or "auto-detected" in low:
                log(line)

    env = os.environ.copy()
    bindir = os.path.dirname(exe)
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    text = run(args, cancel=cancel, log=log, on_output=on_out, cwd=bindir, env=env)
    if detected is None:
        detected = parse_detected_language(text)
    srt_path = out_base + ".srt"
    if not os.path.isfile(srt_path):
        # Some builds write the path as given if it already ends with .srt
        if os.path.isfile(out_base):
            srt_path = out_base
        else:
            raise WhisperError("Whisper finished, but it did not write a subtitle file.")
    return srt_path, detected


@dataclass
class TranscribeResult:
    output: str
    cues: int
    detected_language: Optional[str]
    language: str
    model: str
    engine: str
    seconds: float


def transcribe_file(
    src: str,
    out: str,
    engine: str = "gpu",
    model_id: str = DEFAULT_MODEL_ID,
    language: str = "auto",
    duration_s: Optional[float] = None,
    audio_index: Optional[int] = None,
    log: Optional[LogFn] = None,
    progress: Optional[ProgressFn] = None,
    cancel=None,
    ffmpeg_path: Optional[str] = None,
    hooks: Optional[dict] = None,
) -> TranscribeResult:
    """Extract audio, run whisper.cpp, polish the SRT, and write `out`."""
    hooks = hooks or {}
    log = log or (lambda m: None)
    progress = progress or (lambda f, m: None)
    t0 = time.time()
    if not src or not os.path.isfile(src):
        raise WhisperError("Please choose an existing video or audio file.")
    if not out:
        out = default_whisper_output(src, language)
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)

    engine = (engine or "gpu").lower()
    if engine not in ("gpu", "cpu"):
        raise WhisperError("Engine must be GPU or CPU.")
    language = (language or "auto").lower()
    info = model_by_id(model_id)

    run = hooks.get("run_proc") or run_proc
    download = hooks.get("download") or download_file
    home = hooks.get("home")
    work_dir = hooks.get("work_dir")

    progress(0.0, "Preparing...")
    ffmpeg = hooks.get("ffmpeg") or find_ffmpeg(ffmpeg_path)
    if not ffmpeg:
        raise WhisperError(
            "FFmpeg is needed to pull the sound out of the video, and it was not found "
            "on this PC. Install FFmpeg (for example with winget install Gyan.FFmpeg) "
            "and try again."
        )
    log(f"FFmpeg: {ffmpeg}")
    log(f"Engine: {WHISPER_ENGINE_LABELS.get(engine, engine)}")
    log(f"Model: {info['label']}")
    log(f"Language: {lang_name(language)}")

    tracks = hooks.get("tracks")
    if tracks is None:
        tracks = []
        try:
            probe = hooks.get("ffprobe") or find_ffprobe(ffmpeg_path=ffmpeg)
            if probe:
                tracks = list_audio_tracks(src, ffprobe=probe, ffmpeg_path=ffmpeg)
        except WhisperError as e:
            if audio_index is None:
                log(f"Could not list audio tracks ({e}). Using the first soundtrack.")
    if audio_index is None:
        audio_index = pick_default_audio(tracks, language) if tracks else 0
    if tracks:
        if audio_index < 0 or audio_index >= len(tracks):
            raise WhisperError(
                f"There is no Track {audio_index + 1} in this file "
                f"(it has {len(tracks)} soundtrack(s))."
            )
        log("Using " + format_track_label(tracks[audio_index]))
    else:
        log(f"Using audio track {audio_index + 1}.")

    progress(0.02, "Checking the engine...")
    exe = hooks.get("whisper_exe") or ensure_binary(
        engine, progress=progress, cancel=cancel, log=log, download=download, home=home
    )
    progress(0.04, "Checking the model...")
    model_path = hooks.get("model_path") or ensure_model(
        model_id, progress=progress, cancel=cancel, log=log, download=download, home=home
    )

    own_tmp = False
    if work_dir:
        tmp = work_dir
        os.makedirs(tmp, exist_ok=True)
    else:
        tmp = tempfile.mkdtemp(prefix="srt-whisper-")
        own_tmp = True
    wav = os.path.join(tmp, "audio.wav")
    out_base = os.path.join(tmp, "whisper")
    try:
        _check_cancel(cancel)
        progress(0.05, "Extracting audio...")
        _extract_audio(
            ffmpeg, src, wav, cancel=cancel, log=log, progress=progress,
            duration_s=duration_s, audio_index=audio_index, run=run,
        )
        _check_cancel(cancel)
        progress(0.15, "Transcribing...")
        srt_path, detected = _run_whisper(
            exe, model_path, wav, out_base, language,
            cancel=cancel, log=log, progress=progress, run=run,
        )
        with open(srt_path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
        cues, warns = parse_srt(raw) if raw.strip() else ([], [])
        for w in warns:
            log(f"Warning: {w}")
        before = len(cues)
        cues = cleanup_whisper_cues(cues)
        if log and len(cues) != before:
            log(f"Cleaned repeated/hallucinated lines: {before} cues → {len(cues)}.")
        cues = polish_cues(cues)
        body = write_srt(cues, newline="\r\n")
        with open(out, "w", encoding="utf-8", newline="") as f:
            f.write(body)
        used_lang = language if language != "auto" else (detected or "auto")
        if language == "auto" and detected:
            log(f"Auto-detect chose: {lang_name(detected)} ({detected})")
        elapsed = time.time() - t0
        progress(1.0, "Finished.")
        log(f"Wrote {len(cues)} cues to {out} in {elapsed:.1f}s.")
        return TranscribeResult(
            output=out,
            cues=len(cues),
            detected_language=detected,
            language=used_lang,
            model=model_id,
            engine=engine,
            seconds=elapsed,
        )
    finally:
        if own_tmp:
            shutil.rmtree(tmp, ignore_errors=True)
