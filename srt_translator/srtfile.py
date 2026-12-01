"""SRT parsing, repair and writing.

Design rule: timestamps and cue numbers never go through the translation model.
They are kept from the parsed original and re-assembled on output. For well-formed
cues the timing line is kept as the exact original string.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Tuple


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
    try:
        text = data.decode("cp1252")
        warnings.append("File is not valid UTF-8; decoded as Windows-1252 (cp1252).")
        return text, "cp1252", warnings
    except UnicodeDecodeError:
        warnings.append("File is not valid UTF-8 or cp1252; decoded as Latin-1.")
        return data.decode("latin-1"), "latin-1", warnings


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


def reflow(text: str, max_chars: int = 42) -> str:
    """Make cue text suitable for playback: <=2 lines of <=max_chars where possible."""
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
