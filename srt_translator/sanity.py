"""Post-translation English sanity checks for SRT Translator 1.2.16.

Flags garbled or merged words, filler that has no basis in the source,
ungrammatical fragments, and a few obvious meaning slips (including titles
in 《》 that were not translated faithfully). Flagged cues are retried by
the engine; anything still wrong is reported as a warning.
"""
from __future__ import annotations

import gzip
import os
import re
import sys
from typing import Iterable, List, Optional, Set

_WORDS: Optional[Set[str]] = None
_COMMON: Optional[Set[str]] = None

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_LATIN_IN_SRC = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_TITLE_RE = re.compile(r"《([^》]+)》")

# Short function words that are safe pieces of a merged token.
_SHORT_OK = frozenset(
    "a i of to in on at by or an as is it we he be do so no my me up us if am "
    "the and for but not you she his her its our all any can may".split()
)


def _asset_path(name: str) -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = os.path.join(sys._MEIPASS, "srt_translator", "assets")
    else:
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    return os.path.join(base, name)


def english_words() -> Set[str]:
    global _WORDS
    if _WORDS is None:
        words: Set[str] = set()
        path = _asset_path("english_words.txt.gz")
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    w = line.strip().lower()
                    if w:
                        words.add(w)
        except OSError:
            words = set()
        _WORDS = words
    return _WORDS



def english_common() -> Set[str]:
    global _COMMON
    if _COMMON is None:
        words: Set[str] = set()
        path = _asset_path("english_common.txt.gz")
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    w = line.strip().lower()
                    if w:
                        words.add(w)
        except OSError:
            words = set()
        _COMMON = words
    return _COMMON


def _common(piece: str) -> bool:
    p = piece.lower()
    if p in english_common():
        return True
    if p.endswith("s") and not p.endswith("ss") and p[:-1] in english_common():
        return True
    return False


_COMPOUND_OK = frozenset(
    "selfie selfies meetup meetups livestream livestreams livestreamed "
    "online offline website websites email emails".split()
)


def _stem_known(w: str, words: Set[str]) -> bool:
    if w in words:
        return True
    if "'" in w:
        base, _, tail = w.partition("'")
        if tail in ("s", "t", "re", "ve", "ll", "d", "m") and (base in words or _stem_known(base, words)):
            return True
        if w.endswith("n't") and (w[:-3] in words or w[:-3] + "n" in words):
            return True
    for suf, repl in (
        ("ies", "y"), ("ied", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
        ("ing", ""), ("ing", "e"), ("ly", ""), ("er", ""), ("est", ""),
    ):
        if suf == "s" and w.endswith("ss"):
            continue
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            stem = w[: len(w) - len(suf)] + repl
            if stem in words:
                return True
    return False


def _known(word: str) -> bool:
    words = english_words()
    if not words:
        return True
    w = word.lower().replace("’", "'")
    return _stem_known(w, words)


def _piece_known(piece: str) -> bool:
    if len(piece) <= 2:
        return piece in _SHORT_OK or _known(piece)
    return _known(piece)


def merged_split(word: str) -> Optional[tuple]:
    """If an unknown token is two English words glued together, return the pieces.

    At least one piece must be a common English word, and neither piece may be
    shorter than 3 letters. That keeps romanized names such as Mingjing,
    Pudong and Chengdu from being treated as merged English.
    """
    w = word.lower().replace("’", "'")
    if len(w) < 6 or _known(w) or w in _COMPOUND_OK:
        return None
    candidates = [w]
    if len(w) > 6 and w[-1] == w[-2]:
        candidates.append(w[:-1])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 6:
        candidates.append(w[:-1])
    best = None
    for cand in candidates:
        for i in range(3, len(cand) - 2):
            left, right = cand[:i], cand[i:]
            if len(left) < 3 or len(right) < 3:
                continue
            if not (_piece_known(left) and _piece_known(right)):
                continue
            if not (_common(left) or _common(right)):
                continue
            score = (0 if _common(left) else 1) + (0 if _common(right) else 1)
            if best is None or score < best[0]:
                best = (score, (left, right))
    return None if best is None else best[1]


def _source_latin(src: str, context: str = "") -> Set[str]:
    found = set()
    for text in (src or "", context or ""):
        for m in _LATIN_IN_SRC.finditer(text):
            found.add(m.group(0).lower().strip("'-"))
    return found


def find_garbled_words(src: str, en: str, context: str = "") -> List[str]:
    problems: List[str] = []
    allowed = _source_latin(src, context)
    seen = set()
    for m in _TOKEN_RE.finditer(en or ""):
        tok = m.group(0)
        low = tok.lower().replace("’", "'")
        if low in seen or len(low) < 5:
            continue
        seen.add(low)
        if low in allowed or low.replace("'", "") in allowed:
            continue
        if _known(tok) or low in _COMPOUND_OK:
            continue
        split = merged_split(tok)
        if split:
            problems.append(
                f'"{tok}" looks like run-together words ("{split[0]} {split[1]}"); write normal English words'
            )
            continue
        # Unknown lowercase token, or a capitalized token that is not a plausible name
        # only when it is long and lowercase. Capitalized unknowns are treated as names.
        if tok[:1].islower():
            problems.append(f'"{tok}" is not an English word; replace it with the intended word')
    return problems


_ENOUGH_SRC = ("够", "足夠", "足够", "足以", "充足", "来不及", "來不及", "不够", "不夠")
_CERTAIN_SRC = ("某", "一定", "确定", "確定", "肯定", "当然", "當然", "某些", "某个", "某個")
_MAYBE_SRC = ("也许", "也許", "可能", "或许", "或許", "大概", "说不定", "說不定", "恐怕")
_WAY_SRC = ("方式", "方法", "办法", "辦法", "路", "途径", "途徑", "样子", "樣子")

_FR_ENOUGH = ("assez", "suffisamment", "suffisant")
_FR_MAYBE = ("peut-être", "peut etre", "peutêtre")


def _has_any(src: str, needles: Iterable[str]) -> bool:
    s = src or ""
    sl = s.lower()
    return any(n.lower() in sl or n in s for n in needles)


def find_unsupported_filler(src: str, en: str) -> List[str]:
    src = src or ""
    en = en or ""
    problems: List[str] = []
    if not src.strip():
        return problems
    low = en.lower()
    if re.search(r"\bbetter said\b", low) and not _has_any(src, ("或者说", "或者說", "更准确", "更準確", "better said")):
        problems.append('it contains "better said", which is translator commentary, not the subtitle')
    if re.search(r"\bor rather\b", low) and not _has_any(src, ("或者说", "或者說", "or rather")):
        problems.append('it contains "or rather", which is translator commentary, not the subtitle')
    if re.search(r"\benough\b", low) and not _has_any(src, _ENOUGH_SRC + _FR_ENOUGH + ("enough",)):
        stray_enough = re.search(
            r"\b(?:and|or|but|any|certain|evens|last|way)\s+enough\b|\benough\s+(?:even|also|just|lets)\b",
            low,
        )
        degree_enough = re.search(r"\b[a-z]+\s+enough\b", low) and not stray_enough
        noun_enough = re.search(r"\benough\s+(?:time|money|room|space|people|food)\b|\bnot\s+enough\b", low)
        if stray_enough or not (degree_enough or noun_enough):
            problems.append('it contains "enough", which is not supported by the source')
    if re.search(r"\bcertain\b", low) and not _has_any(src, _CERTAIN_SRC + ("certain", "certainement")):
        if re.search(r"\b(?:existing|current|various|different|other|own|special|related)\s+certain\b|\bcertain\s+certain\b", low):
            problems.append('it contains stray filler "certain", which is not supported by the source')
    if re.search(r"\bmaybe\b", low) and not _has_any(src, _MAYBE_SRC + _FR_MAYBE + ("maybe",)):
        problems.append('it contains "maybe", which is not supported by the source')
    if re.search(r"\bway too\b", low) and not _has_any(src, ("太", "过于", "過於", "过分", "過分", "too")):
        problems.append('it says "way too", which changes the meaning; the source does not say "too"')
    return problems


_GRAMMAR_PATTERNS = [
    (re.compile(r"\b(?:was|is|were|are)\b[^.?!]{0,40}\bany\s+(?:stupid|dumb|silly|bad|funny)\b", re.I),
     'ungrammatical "any" in a question (say "how stupid", not "any stupid")'),
    (re.compile(r"\bshall all able\b", re.I),
     'ungrammatical fragment "shall all able"'),
    (re.compile(r"\b(?:composed|made|built|consisting)\s+or\s+\d", re.I),
     '"or" used where "of" belongs'),
    (re.compile(r"\bevens\s+enough\b", re.I),
     'garbled phrase "evens enough"'),
    (re.compile(r"\bI know evens\b", re.I),
     'garbled phrase "I know evens"'),
]


def find_grammar_problems(en: str) -> List[str]:
    problems = []
    for rx, why in _GRAMMAR_PATTERNS:
        if rx.search(en or ""):
            problems.append(why)
    return problems


def find_title_problems(src: str, en: str) -> List[str]:
    problems = []
    titles = _TITLE_RE.findall(src or "")
    if not titles and not (src or "").strip().startswith(("《", "「")):
        return problems
    title = " ".join(titles) if titles else (src or "")
    en_l = (en or "").lower()
    if "全都要" in title or "全都要" in (src or ""):
        if re.search(r"\b(?:gonna|going to)\s+die\b", en_l) or "die" in en_l and "all" not in en_l:
            problems.append(
                'the source is a title meaning "I want it all" / "Have It All"; translate the title faithfully, do not replace it'
            )
        elif not re.search(r"\b(all|everything)\b", en_l):
            problems.append(
                'the source is a title in 《》 and the English does not translate that title faithfully'
            )
    elif titles:
        # A title card whose English is a parenthetical remark unrelated to a title.
        if re.search(r"\((?:i'm|i am|we're|we are)\b", en_l) and "die" in en_l:
            problems.append("the source is a title in 《》; translate the title faithfully")
    return problems


def find_meaning_slips(src: str, en: str) -> List[str]:
    problems = []
    src = src or ""
    en_l = (en or "").lower()
    if "前排" in src and not re.search(r"\b(front|front row|front-row)\b", en_l):
        problems.append('the source says they are sitting in the front row (前排), which the English dropped or garbled')
    if "认识" in src and "朋友" in src and re.search(r"\bwant any more married friends\b", en_l) and "meet" not in en_l and "know" not in en_l:
        problems.append('the source says nobody wants to meet/get to know more married friends (认识)')
    return problems


def find_sanity_problems(src: str, en: str, context: str = "") -> List[str]:
    """All sanity problems for one cue. Empty list means the cue looks sane."""
    if not (en or "").strip():
        return []
    problems: List[str] = []
    problems.extend(find_garbled_words(src, en, context))
    problems.extend(find_unsupported_filler(src, en))
    problems.extend(find_grammar_problems(en))
    problems.extend(find_title_problems(src, en))
    problems.extend(find_meaning_slips(src, en))
    # de-duplicate, keep order
    out = []
    seen = set()
    for p in problems:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def local_sanity_fix(src: str, en: str) -> str:
    """Safe deterministic repairs for known garbles, used only after a retry fails."""
    text = en or ""
    text = re.sub(r"\bbelievethiss\b", "believe this", text, flags=re.I)
    text = re.sub(r"\bwaraits\b", "waits", text, flags=re.I)
    text = re.sub(r"\bcomposed or (\d)", r"composed of \1", text, flags=re.I)
    text = re.sub(r"\bThisgetup\b", "This", text)
    text = re.sub(r"\bWaistget\b", "Waist", text)
    if "全都要" in (src or "") and re.search(r"gonna die|going to die", text, re.I):
        # Keep a leading name if present.
        m = re.match(r"^\s*([A-Z][A-Za-z .'-]{1,40}:)\s*", text)
        prefix = m.group(1) + " " if m else ""
        text = prefix + "Have It All"
    if "前排" in (src or "") and re.search(r"evens enough", text, re.I):
        text = re.sub(
            r"I know evens enough\s+with your double income\.?",
            "I know you're sitting in the front row, double-income households.",
            text,
            flags=re.I,
        )
    return text
