"""Default sidecar SRT paths: same folder and same base name as the video, no language code.

VLC and most players auto-load  Title (1976).srt  next to  Title (1976).mkv.
A suffix like .en.srt prevents that auto-load, so we do not add one.
"""
from __future__ import annotations

import os
import re
from typing import Optional, Set

VIDEO_EXTS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv",
    ".mpg", ".mpeg", ".ts", ".m2ts", ".iso",
}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".opus"}

# ISO 639-1 plus a few extra tokens we used to add ourselves.
_LANG_SUFFIXES: Set[str] = {
    "aa", "ab", "ae", "af", "ak", "am", "an", "ar", "as", "av", "ay", "az",
    "ba", "be", "bg", "bh", "bi", "bm", "bn", "bo", "br", "bs",
    "ca", "ce", "ch", "co", "cr", "cs", "cu", "cv", "cy",
    "da", "de", "dv", "dz",
    "ee", "el", "en", "eo", "es", "et", "eu",
    "fa", "ff", "fi", "fj", "fo", "fr", "fy",
    "ga", "gd", "gl", "gn", "gu", "gv",
    "ha", "he", "hi", "ho", "hr", "ht", "hu", "hy", "hz",
    "ia", "id", "ie", "ig", "ii", "ik", "io", "is", "it", "iu",
    "ja", "jv",
    "ka", "kg", "ki", "kj", "kk", "kl", "km", "kn", "ko", "kr", "ks", "ku", "kv", "kw", "ky",
    "la", "lb", "lg", "li", "ln", "lo", "lt", "lu", "lv",
    "mg", "mh", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my",
    "na", "nb", "nd", "ne", "ng", "nl", "nn", "no", "nr", "nv", "ny",
    "oc", "oj", "om", "or", "os",
    "pa", "pi", "pl", "ps", "pt",
    "qu",
    "rm", "rn", "ro", "ru", "rw",
    "sa", "sc", "sd", "se", "sg", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr", "ss", "st", "su", "sv", "sw",
    "ta", "te", "tg", "th", "ti", "tk", "tl", "tn", "to", "tr", "ts", "tt", "tw", "ty",
    "ug", "uk", "ur", "uz",
    "ve", "vi", "vo",
    "wa", "wo",
    "xh",
    "yi", "yo",
    "za", "zh", "zu",
    "whisper", "und", "src",
}

GENERIC_SRT_NAMES = {
    "FRENCH", "ITALIAN", "GERMAN", "SPANISH", "SWEDISH", "DANISH",
    "ENGLISH", "PORTUGUESE", "DUTCH", "CHINESE", "MANDARIN", "CANTONESE", "SUBS", "SUBTITLES", "SUBTITLE",
}

_LANG_PART = re.compile(r"^(?P<head>.*)\.(?P<suf>[A-Za-z]{2,8})$")


def strip_lang_suffix(stem: str) -> str:
    """Drop a trailing .fr / .en / .whisper (etc.) from a file stem."""
    current = stem
    while True:
        m = _LANG_PART.match(current)
        if not m:
            return current
        if m.group("suf").lower() not in _LANG_SUFFIXES:
            return current
        current = m.group("head")
        if not current:
            return stem


def keep_both_path(path: str) -> str:
    """Return path with ' (2)', ' (3)', ... before the extension, skipping names that exist."""
    base, ext = os.path.splitext(path)
    n = 2
    candidate = f"{base} ({n}){ext}"
    while os.path.exists(candidate):
        n += 1
        candidate = f"{base} ({n}){ext}"
    return candidate


def _list_media(folder: str, exts: Set[str]) -> list:
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    out = []
    for name in names:
        if os.path.splitext(name)[1].lower() in exts:
            full = os.path.join(folder, name)
            if os.path.isfile(full):
                out.append(full)
    return out


def companion_video(src: str) -> Optional[str]:
    """The video this SRT (or other file) belongs with, if we can tell."""
    ext = os.path.splitext(src)[1].lower()
    if ext in VIDEO_EXTS or ext in AUDIO_EXTS:
        return src  # keep the caller's path spelling (no abspath)
    folder = os.path.dirname(os.path.abspath(src))
    cleaned = strip_lang_suffix(os.path.splitext(os.path.basename(src))[0])
    videos = _list_media(folder, VIDEO_EXTS)
    if not videos:
        # An audio file next to an SRT is also a reasonable companion.
        audios = _list_media(folder, AUDIO_EXTS)
        videos = audios
    if not videos:
        return None
    for v in videos:
        stem = os.path.splitext(os.path.basename(v))[0]
        if stem == cleaned or stem.lower() == cleaned.lower():
            return v
        if strip_lang_suffix(stem).lower() == cleaned.lower():
            return v
    # Generic names like FRENCH.srt: if there's exactly one video, that's the film.
    if cleaned.upper() in GENERIC_SRT_NAMES or len(videos) == 1:
        if len(videos) == 1:
            return videos[0]
    return None


def default_sidecar_srt(src: str) -> str:
    """Same folder and same base name as the video (or the cleaned SRT stem), plus .srt."""
    ext = os.path.splitext(src)[1].lower()
    if ext in VIDEO_EXTS or ext in AUDIO_EXTS:
        return os.path.splitext(src)[0] + ".srt"
    video = companion_video(src)
    if video:
        return os.path.splitext(video)[0] + ".srt"
    folder = os.path.dirname(src)
    if not folder:
        folder = os.path.dirname(os.path.abspath(src)) or "."
    cleaned = strip_lang_suffix(os.path.splitext(os.path.basename(src))[0])
    return os.path.join(folder, cleaned + ".srt")


def default_output_path(src: str) -> str:
    """Default English (or other) translation path: the video's own name + .srt."""
    return default_sidecar_srt(src)


# English names in ALL CAPS, used for the source-language transcript (FRENCH.srt, …).
SOURCE_LANG_FILENAMES = {
    "auto": "SUBTITLES",
    "fr": "FRENCH",
    "it": "ITALIAN",
    "de": "GERMAN",
    "es": "SPANISH",
    "sv": "SWEDISH",
    "da": "DANISH",
    "pt": "PORTUGUESE",
    "nl": "DUTCH",
    "en": "ENGLISH",
    "pl": "POLISH",
    "cs": "CZECH",
    "hu": "HUNGARIAN",
    "el": "GREEK",
    "ro": "ROMANIAN",
    "fi": "FINNISH",
    "no": "NORWEGIAN",
    "ru": "RUSSIAN",
    "tr": "TURKISH",
    "ja": "JAPANESE",
    "ko": "KOREAN",
    "zh": "CHINESE",
    "yue": "CANTONESE",
    "ar": "ARABIC",
}


def source_lang_filename(lang: str) -> str:
    """FRENCH, ITALIAN, GERMAN, … ; SUBTITLES when the language is Auto-detect or unknown."""
    code = (lang or "auto").strip().lower()
    if code in SOURCE_LANG_FILENAMES:
        return SOURCE_LANG_FILENAMES[code]
    cleaned = re.sub(r"[^a-z]+", "", code)
    return SOURCE_LANG_FILENAMES.get(cleaned, "SUBTITLES")


def _folder_for(src: str) -> str:
    """Folder of the video (or of a companion video next to an SRT)."""
    ext = os.path.splitext(src)[1].lower()
    if ext in VIDEO_EXTS or ext in AUDIO_EXTS:
        return os.path.dirname(src) or os.path.dirname(os.path.abspath(src)) or "."
    video = companion_video(src)
    if video:
        return os.path.dirname(video) or os.path.dirname(src) or "."
    folder = os.path.dirname(src)
    if not folder:
        folder = os.path.dirname(os.path.abspath(src)) or "."
    return folder


def default_whisper_output(video_path: str, lang: str = "auto") -> str:
    """Source-language transcript: FRENCH.srt (etc.) in the video's folder."""
    return os.path.join(_folder_for(video_path), source_lang_filename(lang) + ".srt")


def source_language_sidecar(video_or_srt: str) -> str:
    """Where to keep a source-language SRT if the main sidecar is used for English."""
    main = default_sidecar_srt(video_or_srt)
    base, ext = os.path.splitext(main)
    return f"{base} (source){ext}"


_FILENAME_LANGS = {
    "chinese": "Chinese", "mandarin": "Chinese", "zh": "Chinese", "chi": "Chinese", "zho": "Chinese",
    "cantonese": "Cantonese", "yue": "Cantonese",
    "japanese": "Japanese", "ja": "Japanese", "jp": "Japanese", "jpn": "Japanese",
    "french": "French", "fr": "French", "fre": "French", "fra": "French",
    "italian": "Italian", "it": "Italian", "ita": "Italian",
    "german": "German", "de": "German", "ger": "German", "deu": "German",
}


def language_from_filename(path: str) -> Optional[str]:
    """Source-language name suggested by a file name such as CHINESE.srt or Film.zh.srt.

    Returns None when the name does not clearly name a translatable language.
    """
    stem = os.path.splitext(os.path.basename(path or ""))[0].strip().lower()
    if not stem:
        return None
    if stem in _FILENAME_LANGS:
        return _FILENAME_LANGS[stem]
    m = _LANG_PART.match(stem)
    if m and m.group("head"):
        return _FILENAME_LANGS.get(m.group("suf").lower())
    m2 = re.match(r"^\d+[_\-\s]+([a-z]+)$", stem)
    if m2:
        return _FILENAME_LANGS.get(m2.group(1).lower())
    return None
