"""SRT parsing, repair and writing.

Design rule: timestamps and cue numbers never go through the translation model.
They are kept from the parsed original and re-assembled on output. For well-formed
cues the timing line is kept as the exact original string.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


class SrtError(Exception):
    """Raised when a file cannot be used as an SRT at all."""


STRICT_TS = re.compile(
    r"^\d{2,}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2,}:\d{2}:\d{2},\d{3}(\s.*)?$"
)
LOOSE_TS = re.compile(
    r"^\s*(\d{1,3}):(\d{1,2}):(\d{1,2})[,.:](\d{1,3})\s*-{1,3}>\s*"
    r"(\d{1,3}):(\d{1,2}):(\d{1,2})[,.:](\d{1,3})(.*)$"
)
TAG_RE = re.compile(r"<[^>]*>|\{[^}]*\}")


@dataclass
class Cue:
    number: str          # cue number exactly as in the file (or generated)
    timing: str          # full timing line, exact original when well-formed
    text: str            # text lines joined with "\n"
    start_ms: int = 0
    end_ms: int = 0
    repaired: bool = False


def decode_bytes(data: bytes) -> Tuple[str, str, List[str]]:
    """Decode raw SRT bytes. Returns (text, encoding, warnings)."""
    warnings: List[str] = []
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace"), "utf-8 (BOM)", warnings
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace"), "utf-16", warnings
    if b"\x00" in data:
        raise SrtError("This file contains binary data (NUL bytes). It does not look like a text SRT file.")
    try:
        return data.decode("utf-8"), "utf-8", warnings
    except UnicodeDecodeError:
        pass
    # Legacy CJK encodings (Japanese: CP932/Shift-JIS, EUC-JP; Chinese: GB18030, Big5).
    # These must be tried before Windows-1252, which accepts almost any byte and
    # would turn Japanese or Chinese into mojibake.
    cjk = _detect_legacy_cjk(data)
    if cjk:
        text, enc, lang_label = cjk
        warnings.append(f"File is not valid UTF-8; decoded as {enc} ({lang_label}).")
        return text, enc, warnings
    try:
        text = data.decode("cp1252")
        warnings.append("File is not valid UTF-8; decoded as Windows-1252 (cp1252).")
        return text, "cp1252", warnings
    except UnicodeDecodeError:
        warnings.append("File is not valid UTF-8 or cp1252; decoded as Latin-1.")
        return data.decode("latin-1"), "latin-1", warnings


def is_kana_char(ch: str) -> bool:
    o = ord(ch)
    return (
        0x3040 <= o <= 0x309F      # Hiragana
        or 0x30A0 <= o <= 0x30FF   # Katakana
        or 0x31F0 <= o <= 0x31FF   # Katakana Phonetic Extensions
        or 0xFF65 <= o <= 0xFF9F   # Halfwidth Katakana
    )


def is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return (
        0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF
        or 0x20000 <= o <= 0x3134F or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF
        or is_kana_char(ch)
    )


def detect_cjk_language(text: str) -> Optional[str]:
    """Distinguish Japanese ('ja') from Chinese ('zh') by kana presence.

    Returns 'ja' if Hiragana/Katakana is present alongside CJK text, 'zh' if
    Han characters dominate with no kana, or None for non-CJK text.
    """
    vis = TAG_RE.sub("", text or "")
    kana = 0
    han = 0
    latin = 0
    for ch in vis:
        o = ord(ch)
        if is_kana_char(ch):
            kana += 1
        elif 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3134F:
            han += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
    if kana >= 2 and (kana + han) >= latin:
        return "ja"
    if han >= 2 and han >= latin and kana == 0:
        return "zh"
    return None


_JA_FURIGANA_ANGLE_RE = re.compile(r"([一-鿿㐀-䶿々ヶ]+)《([぀-ゟ゠-ヿー]+)》")
_JA_FURIGANA_PAREN_RE = re.compile(r"([一-鿿㐀-䶿々ヶ]+)[(（]([぀-ゟ゠-ヿー]+)[)）]")


def clean_japanese_furigana(text: str) -> str:
    """Strip inline ruby/furigana readings like 漢字《かんじ》 or 漢字(かんじ) while
    leaving speaker labels like (圭子) and sound descriptions like (あえぎ声) intact."""
    if not text:
        return text
    s = _JA_FURIGANA_ANGLE_RE.sub(r"\1", text)
    s = _JA_FURIGANA_PAREN_RE.sub(r"\1", s)
    return s


def _cjk_score(text: str) -> float:
    """How convincingly a decoded text is Chinese: Han characters, minus junk."""
    han = 0
    latin = 0
    bad = 0
    for ch in text:
        o = ord(ch)
        if 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3134F:
            han += 1
        elif ch.isascii():
            if ch.isalpha():
                latin += 1
        elif 0xFF01 <= o <= 0xFF5E or 0x3000 <= o <= 0x303F:
            pass
        else:
            bad += 1
    if han < 2:
        return 0.0
    if han < 2 * latin:
        return 0.0
    if bad * 4 > han:
        return 0.0
    return han - 3.0 * bad


def _japanese_score(text: str) -> float:
    """How convincingly a decoded text is Japanese: Hiragana + Katakana + Han, minus junk.

    Requires real full-width Hiragana and penalizes halfwidth Katakana (a common
    mojibake artifact when GB18030 Chinese bytes are mis-decoded as CP932)."""
    hiragana = 0
    katakana = 0
    han = 0
    latin = 0
    bad = 0
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x309F:
            hiragana += 1
        elif 0x30A0 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF:
            katakana += 1
        elif 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3134F:
            han += 1
        elif ch.isascii():
            if ch.isalpha():
                latin += 1
        elif 0xFF01 <= o <= 0xFF5E or 0x3000 <= o <= 0x303F or ch in "♪♫～―—…":
            pass
        else:
            bad += 1
    kana = hiragana + katakana
    cjk = kana + han
    if hiragana < 2 or cjk < 4:
        return 0.0
    if kana * 100 < cjk * 15:
        return 0.0
    if cjk < 2 * latin:
        return 0.0
    if bad * 4 > cjk:
        return 0.0
    return (1.5 * kana + han) - 3.0 * bad


def _detect_legacy_cjk(data: bytes) -> Optional[Tuple[str, str, str]]:
    best = None
    for codec, label, lang_label, scorer in (
        ("cp932", "CP932/Shift-JIS", "Japanese", _japanese_score),
        ("euc_jp", "EUC-JP", "Japanese", _japanese_score),
        ("gb18030", "GB18030", "Chinese", _cjk_score),
        ("big5hkscs", "Big5", "Chinese", _cjk_score),
    ):
        try:
            text = data.decode(codec)
        except (UnicodeDecodeError, LookupError):
            continue
        score = scorer(text)
        if score > 0 and (best is None or score > best[0]):
            best = (score, text, label, lang_label)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _detect_legacy_chinese(data: bytes) -> Optional[Tuple[str, str]]:
    res = _detect_legacy_cjk(data)
    if res and res[2] == "Chinese":
        return res[0], res[1]
    return None


def _ms(h: str, m: str, s: str, ms: str) -> int:
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms.ljust(3, "0")[:3])


def _fmt(h: str, m: str, s: str, ms: str) -> str:
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{ms.ljust(3, '0')[:3]}"


def _parse_timing(line: str):
    """Return (timing_string, start_ms, end_ms, repaired) or None if unusable."""
    raw = line.rstrip("\r\n")
    if STRICT_TS.match(raw):
        a = re.match(r"(\d+):(\d+):(\d+),(\d+)", raw)
        b = re.search(r"-->\s+(\d+):(\d+):(\d+),(\d+)", raw)
        return raw, _ms(*a.groups()), _ms(*b.groups()), False
    m = LOOSE_TS.match(raw)
    if not m:
        return None
    g = m.groups()
    rest = g[8].strip()
    timing = f"{_fmt(*g[0:4])} --> {_fmt(*g[4:8])}" + (f" {rest}" if rest else "")
    return timing, _ms(*g[0:4]), _ms(*g[4:8]), True


def parse_srt(text: str) -> Tuple[List[Cue], List[str]]:
    """Parse SRT text into cues, repairing what can be repaired. Returns (cues, warnings)."""
    warnings: List[str] = []
    text = text.lstrip("\ufeff")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    ts_idx: List[int] = []
    bad_idx: List[int] = []
    parsed = {}
    for i, line in enumerate(lines):
        if "-->" not in line and not LOOSE_TS.match(line):
            continue
        res = _parse_timing(line)
        if res is None:
            warnings.append(f"Line {i + 1}: unreadable timestamp line {line.strip()!r}; this cue was skipped.")
            bad_idx.append(i)
            continue
        if res[3]:
            warnings.append(f"Line {i + 1}: repaired timestamp {line.strip()!r} -> {res[0]!r}.")
        parsed[i] = res
        ts_idx.append(i)

    if not ts_idx:
        raise SrtError("No valid timestamp lines (like 00:01:02,500 --> 00:01:05,000) were found. "
                       "This does not look like an SRT file.")

    first_block_start = ts_idx[0]
    if first_block_start > 0 and lines[first_block_start - 1].strip().isdigit():
        first_block_start -= 1
    junk = [l for l in lines[:first_block_start] if l.strip()]
    if junk:
        warnings.append(f"Ignored {len(junk)} non-subtitle line(s) before the first cue.")

    cues: List[Cue] = []
    for n, i in enumerate(ts_idx):
        later = [j for j in ts_idx[n + 1:n + 2] + [b for b in bad_idx if b > i]]
        nxt = min(later) if later else len(lines)
        end = nxt
        if later and end - 1 > i and lines[end - 1].strip().isdigit():
            end -= 1
        body = [l for l in lines[i + 1:end]]
        while body and not body[-1].strip():
            body.pop()
        while body and not body[0].strip() and len(body) > 1:
            body.pop(0)
        # number for THIS cue is the digit line right before its own timestamp
        own = None
        if i - 1 >= 0 and lines[i - 1].strip().isdigit() and (n == 0 or i - 1 > ts_idx[n - 1]):
            own = lines[i - 1].strip()
        timing, s, e, rep = parsed[i]
        if own is None:
            own = str(len(cues) + 1)
            warnings.append(f"Cue at line {i + 1}: missing cue number; assigned {own}.")
            rep = True
        if e < s:
            warnings.append(f"Cue {own}: end time is before start time ({timing}). Kept as is.")
        cues.append(Cue(own, timing, "\n".join(body), s, e, rep))

    seen = set()
    dup = 0
    for c in cues:
        if c.number in seen:
            dup += 1
        seen.add(c.number)
    if dup:
        warnings.append(f"{dup} duplicate cue number(s) found (kept as in the original).")
    return cues, warnings


def read_srt_file(path: str) -> Tuple[List[Cue], List[str], str, str]:
    """Read a file. Returns (cues, warnings, encoding, newline)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise SrtError(f"Cannot read file: {e}")
    if not data.strip():
        raise SrtError("The file is empty.")
    text, enc, warns = decode_bytes(data)
    newline = "\r\n" if "\r\n" in text else "\n"
    cues, w2 = parse_srt(text)
    return cues, warns + w2, enc, newline


def write_srt(cues: List[Cue], newline: str = "\r\n") -> str:
    out = []
    for c in cues:
        block = [c.number, c.timing]
        if c.text:
            block.extend(c.text.split("\n"))
        out.append(newline.join(block) + newline + newline)
    return "".join(out)


# ---------------------------------------------------------------- line layout

def vlen(s: str) -> int:
    """Visible length (ignores <i> tags and {\\an8} style codes)."""
    return len(TAG_RE.sub("", s))


def _tokens(s: str) -> List[str]:
    protected = re.sub(r"<[^>]*>", lambda m: m.group(0).replace(" ", "\x00"), s)
    return [t.replace("\x00", " ") for t in protected.split()]


def wrap_balanced(s: str, max_chars: int = 42) -> List[str]:
    s = " ".join(s.split())
    if vlen(s) <= max_chars:
        return [s]
    toks = _tokens(s)
    if vlen(s) <= max_chars * 2:
        best, best_score = None, None
        for k in range(1, len(toks)):
            a, b = " ".join(toks[:k]), " ".join(toks[k:])
            over = max(vlen(a) - max_chars, 0) + max(vlen(b) - max_chars, 0)
            score = (over, abs(vlen(a) - vlen(b)))
            if best_score is None or score < best_score:
                best, best_score = [a, b], score
        if best and best_score[0] == 0:
            return best
    n = max(2, math.ceil(vlen(s) / max_chars))
    width = max_chars
    lines, cur = [], ""
    for t in toks:
        cand = f"{cur} {t}".strip()
        if cur and vlen(cand) > width:
            lines.append(cur)
            cur = t
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _is_wide(ch: str) -> bool:
    o = ord(ch)
    return (
        0x1100 <= o <= 0x115F or 0x2E80 <= o <= 0xA4CF or 0xAC00 <= o <= 0xD7A3
        or 0xF900 <= o <= 0xFAFF or 0xFE30 <= o <= 0xFE4F or 0xFF00 <= o <= 0xFF60
        or 0xFFE0 <= o <= 0xFFE6 or 0x20000 <= o <= 0x3FFFD
    )


def display_width(s: str) -> int:
    """Visible width, counting East Asian wide characters (Chinese, etc.) as 2."""
    return sum(2 if _is_wide(ch) else 1 for ch in TAG_RE.sub("", s))


def is_cjk_text(s: str) -> bool:
    """True when the visible text is mostly Chinese/Japanese characters."""
    vis = TAG_RE.sub("", s or "")
    han = sum(1 for ch in vis if is_cjk_char(ch) and not ch.isspace())
    letters = sum(1 for ch in vis if ch.isascii() and ch.isalpha())
    return han >= 2 and han >= letters


_CJK_BREAK_AFTER = "，。！？；：、,.!?;:）)」』”’…"


def _wrap_cjk(s: str, max_chars: int) -> List[str]:
    """Break a space-less CJK line into lines of <= max_chars display columns."""
    limit = max(2, max_chars)
    lines: List[str] = []
    rest = s.strip()
    while display_width(rest) > limit and len(rest) > 1:
        total = display_width(rest)
        target = limit if total > 2 * limit else (total + 1) // 2
        cut = 0
        w = 0
        for i, ch in enumerate(rest):
            cw = 2 if _is_wide(ch) else 1
            if w + cw > limit:
                break
            w += cw
            cut = i + 1
        cut = max(cut, 1)
        best = None
        for i in range(1, cut + 1):
            if rest[i - 1] in _CJK_BREAK_AFTER and i < len(rest):
                if best is None or abs(display_width(rest[:i]) - target) < abs(display_width(rest[:best]) - target):
                    best = i
        if best is None:
            w = 0
            for i, ch in enumerate(rest):
                w += 2 if _is_wide(ch) else 1
                if w >= target:
                    best = i + 1
                    break
            if best is None or best > cut:
                best = cut
        best = max(1, min(best, len(rest) - 1))
        lines.append(rest[:best].strip())
        rest = rest[best:].strip()
    if rest:
        lines.append(rest)
    return lines


def reflow(text: str, max_chars: int = 42) -> str:
    """Make cue text suitable for playback: <=2 lines of <=max_chars where possible."""
    if is_cjk_text(text):
        return _reflow_cjk(text, max_chars)
    lines = [l.strip() for l in text.replace("\r", "").split("\n") if l.strip()]
    if not lines:
        return ""
    if len(lines) <= 2 and all(vlen(l) <= max_chars for l in lines):
        return "\n".join(lines)
    dialogue = len(lines) > 1 and all(re.match(r"^(<[^>]*>)*[-\u2013\u2014]\s*", l) for l in lines)
    if dialogue:
        out: List[str] = []
        for l in lines:
            out.extend(wrap_balanced(l, max_chars))
        return "\n".join(out)
    return "\n".join(wrap_balanced(" ".join(lines), max_chars))


def format_ms(ms: int) -> str:
    """Format a millisecond offset as an SRT timestamp (HH:MM:SS,mmm)."""
    if ms < 0:
        ms = 0
    h, rem = divmod(int(ms), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, mil = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{mil:03d}"


def timing_line(start_ms: int, end_ms: int) -> str:
    return f"{format_ms(start_ms)} --> {format_ms(end_ms)}"


def _join_cjk_lines(lines: List[str]) -> str:
    """Join wrapped CJK lines back together without adding spaces between characters."""
    joined = lines[0]
    for l in lines[1:]:
        if joined and l and joined[-1].isascii() and joined[-1].isalnum() and l[0].isascii() and l[0].isalnum():
            joined += " " + l
        else:
            joined += l
    return joined


def _reflow_cjk(text: str, max_chars: int = 42) -> str:
    """Reflow Chinese text without inserting spaces between characters or lines."""
    lines = [l.strip() for l in text.replace("\r", "").split("\n") if l.strip()]
    if not lines:
        return ""
    if len(lines) <= 2 and all(display_width(l) <= max_chars for l in lines):
        return "\n".join(lines)
    dialogue = len(lines) > 1 and all(re.match(r"^(<[^>]*>)*[-\u2013\u2014]\s*", l) for l in lines)
    if dialogue:
        out: List[str] = []
        for l in lines:
            out.extend(_wrap_cjk(l, max_chars) if display_width(l) > max_chars else [l])
        return "\n".join(out)
    return "\n".join(_wrap_cjk(_join_cjk_lines(lines), max_chars))



def _two_line_split(flat: str, max_chars: int) -> List[str]:
    """Split into at most 2 lines, balanced, preferring punctuation near the middle.

    When the text can fit in 2 lines of max_chars, only splits where both lines
    are within max_chars are considered, so an 84-character cue is never left
    as 37/46. Longer text is split as evenly as possible."""
    toks = _tokens(flat)
    if len(toks) < 2:
        return [flat]
    can_fit = vlen(flat) <= max_chars * 2
    best, best_score = None, None
    fallback, fallback_score = None, None
    for k in range(1, len(toks)):
        a, b = " ".join(toks[:k]), " ".join(toks[k:])
        punct = 0 if re.search(r"[,.;:!?…]$", a) else 1
        score = (punct, abs(vlen(a) - vlen(b)))
        if fallback_score is None or score < fallback_score:
            fallback, fallback_score = [a, b], score
        if can_fit and (vlen(a) > max_chars or vlen(b) > max_chars):
            continue
        if best_score is None or score < best_score:
            best, best_score = [a, b], score
    return best or fallback or [flat]


def reflow_two_lines(text: str, max_chars: int = 42) -> str:
    """Lay out an English subtitle in at most 2 lines.

    Up to 2 x max_chars the lines are also kept within max_chars. Longer text is
    still put on 2 balanced lines (never 3+), because the cue count and timing
    must stay the same; the engine asks the model to shorten such cues first."""
    lines = [l.strip() for l in (text or "").replace("\r", "").split("\n") if l.strip()]
    if not lines:
        return ""
    if len(lines) <= 2 and all(vlen(l) <= max_chars for l in lines):
        return "\n".join(lines)
    dialogue = len(lines) == 2 and all(re.match(r"^(<[^>]*>)*[-\u2013\u2014]\s*", l) for l in lines)
    if dialogue and all(vlen(l) <= max_chars for l in lines):
        return "\n".join(lines)
    flat = " ".join(" ".join(lines).split())
    if vlen(flat) <= max_chars:
        return flat
    normal = reflow(flat, max_chars).split("\n")
    if len(normal) <= 2:
        return "\n".join(normal)
    return "\n".join(_two_line_split(flat, max_chars))


def fits_two_lines(text: str, max_chars: int = 42) -> bool:
    """True when the laid-out cue is at most 2 lines and no line exceeds max_chars."""
    laid = reflow_two_lines(text, max_chars)
    if not laid:
        return True
    lines = laid.split("\n")
    return len(lines) <= 2 and all(vlen(l) <= max_chars for l in lines)


def too_long_for_two_lines(text: str, max_chars: int = 42) -> bool:
    flat = " ".join((text or "").split())
    return vlen(flat) > max_chars * 2
