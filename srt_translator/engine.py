"""Batch translation engine: context, validation, retries, fallbacks, checkpoints."""
from __future__ import annotations

import hashlib
import math
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .prompts import (CONDENSE_PROMPT, LANG_NAMES, RECHECK_PROMPT, REFINE_PROMPT, SANITY_PROMPT,
                      SYSTEM_PROMPT, language_clause, names_clause)
from .sanity import find_sanity_problems, local_sanity_fix
from .providers import (BatchTimeout, FatalError, ProviderError, RepeatLimitError, RetryableError,
                        batch_timeout_seconds, infer_cue_count, num_predict_for)
from .srtfile import (TAG_RE, Cue, _tokens, clean_japanese_furigana, display_width, is_cjk_text, reflow, reflow_two_lines,
                        timing_line, too_long_for_two_lines, fits_two_lines, vlen, write_srt)
from .outpath import default_output_path


class Cancelled(Exception):
    pass


@dataclass
class Options:
    batch_size: int = 40
    context_cues: int = 12
    lookahead_cues: int = 6
    max_attempts: int = 3          # content-level attempts per group before splitting
    max_net_retries: int = 6       # rate-limit / network retries before aborting
    min_interval: float = 0.3      # seconds between requests
    max_chars: int = 42
    film_notes: str = ""
    character_names: str = ""      # comma-separated names to keep exactly
    refine: bool = True            # second cleanup pass per batch
    max_repeat_retries: int = 3    # escalated retries for one cue after Ollama token-repeat aborts
    split_long_cues: bool = True   # split cues that cannot fit 2 lines of max_chars (renumbers cues)
    max_cps: float = 20.0          # kept for compatibility; reading speed no longer splits a cue
    min_split_ms: int = 1000       # minimum display duration (ms) per split cue when total duration allows
    cjk_batch_chars: int = 260     # CJK batches are also limited by source characters (0 = off)


def has_speech(text: str) -> bool:
    """False for cues that are only symbols (music notes, dashes, blank)."""
    return bool(re.search(r"\w", TAG_RE.sub("", text)))


def parse_json_object(content: str) -> dict:
    s = (content or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()
    try:
        obj = json.loads(s)
    except ValueError:
        a, b = s.find("{"), s.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("no JSON object in reply")
        obj = json.loads(s[a:b + 1])
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


# Allowed in English output: Latin (incl. accents), punctuation, music notes.
# CJK, Hangul, Cyrillic, Arabic, etc. are treated as junk model tokens.
_JUNK_RE = re.compile(
    r"[^\t\n\x20-\x7E"
    r"\u00A0-\u024F"
    r"\u1E00-\u1EFF"
    r"\u2000-\u206F"
    r"\u20A0-\u20CF"
    r"\u2100-\u214F"
    r"\u2600-\u26FF"
    r"]"
)
_GENERIC_FOLDERS = {
    "subs", "subtitles", "subtitle", "sub", "srt", "ss", "forced",
    "english", "french", "italian", "german", "streams", "video", "videos",
}


def has_junk(text: str) -> bool:
    return bool(_JUNK_RE.search(text or ""))


def strip_junk(text: str) -> str:
    cleaned = _JUNK_RE.sub("", text or "")
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


# ----------------------------------------------------------------- output check
# After translation we scan each English cue for problems a model sometimes leaves
# behind: bracketed or slashed alternatives ("[it/everything]") and words run
# together ("aget-together", "inthe"). Flagged cues are re-asked once; if the model
# still fails, the leftovers are cleaned up deterministically. Cues whose SOURCE
# text itself contains brackets or slashes (sound descriptions etc.) are never
# flagged for that feature.
_ALT_WORD_RE = re.compile(r"(?<![\w/])([A-Za-z']{2,})/([A-Za-z']{2,})(?![\w/'])")
_ALT_SPACED_RE = re.compile(r"\s/\s")
_ALT_OK = {("and", "or"), ("and", "and"), ("either", "or")}
_HYPHEN_RE = re.compile(r"\b([A-Za-z]{3,})-(?=[A-Za-z])")
_WORD_RE = re.compile(r"[A-Za-z]{4,}")

_FUSE_PREFIX = ("a", "an", "the", "to", "of", "in", "on", "at", "by", "and", "or", "it", "i",
                "my", "you", "we", "he", "she", "so", "as", "is")
_FUSE_REST = frozenset((
    "get go take come make pick put set break hand back run turn look sit stand check drop kick "
    "lock cover pass play shut show stop wake walk work call hold lay line face give lead move "
    "stay step tie touch up down out over off long short time life day night end fall free high "
    "low old new half full hard soft one two well self like say tell grown").split())
_FUSE_A = frozenset("of in on at to by for and or it is as so if but the you we he she i".split())
_FUSE_B = frozenset((
    "the a an you me it him her them us my your is are was be have been do not can will all that "
    "this what we he she they and to of in on at for but with there here course much many more some any one time thing").split())
# Real English words that look like a fusion of the above (never flag these).
_FUSION_OK = frozenset((
    "aback ago alike along anew assay asset atone awake byline bypass byplay income infall ingrown "
    "inlay input inset instep intake itself myself online onset soup today tonight togo abut anon "
    "anthem anus heat hehe into mean meat meme onto onus shea some soon theme tome toon wean "
    "andover asher isis oran incan inhere hebe heme thebe shebeen indo forme alow").split())


def _fused_hyphen_part(word: str):
    """'aget' -> ('a', 'get') when a short function word is glued to a common word."""
    w = word.lower()
    if w in _FUSION_OK:
        return None
    for pre in _FUSE_PREFIX:
        if w.startswith(pre) and w[len(pre):] in _FUSE_REST:
            return pre, word[len(pre):]
    return None


def _fused_plain_part(word: str):
    """'inthe' -> ('in', 'the') when two function words are glued together."""
    w = word.lower()
    if w in _FUSION_OK or len(w) < 4:
        return None
    for i in range(2, len(w) - 1):
        if w[:i] in _FUSE_A and w[i:] in _FUSE_B:
            return word[:i], word[i:]
    return None


def find_output_problems(src: str, en: str) -> List[str]:
    """Problems in one English cue (empty list = clean). 'src' is the source cue text."""
    src = src or ""
    en = en or ""
    problems: List[str] = []
    src_has_brackets = "[" in src or "]" in src
    src_has_slash = "/" in src
    if not src_has_brackets and ("[" in en or "]" in en):
        problems.append("it contains square brackets (alternative readings) - choose one wording and remove all brackets")
    if not src_has_slash:
        if _ALT_SPACED_RE.search(en):
            problems.append('it contains " / " alternatives - choose one wording')
        for m in _ALT_WORD_RE.finditer(en):
            if (m.group(1).lower(), m.group(2).lower()) not in _ALT_OK:
                problems.append(f'it contains the alternatives "{m.group(0)}" - choose one wording')
                break
    src_l = src.lower()
    for m in _HYPHEN_RE.finditer(en):
        part = _fused_hyphen_part(m.group(1))
        if part and m.group(1).lower() not in src_l:
            problems.append(f'"{m.group(1)}-" looks like run-together words ("{part[0]} {part[1]}-...")')
            break
    for m in _WORD_RE.finditer(en):
        part = _fused_plain_part(m.group(0))
        if part and m.group(0).lower() not in src_l:
            problems.append(f'"{m.group(0)}" looks like run-together words ("{part[0]} {part[1]}")')
            break
    return problems


def clean_output_text(src: str, en: str) -> str:
    """Last-resort cleanup for a cue that still has problems: drop brackets (keeping the
    text), keep the first of 'a/b' alternatives, and split run-together words."""
    src = src or ""
    text = en or ""
    if "[" not in src and "]" not in src:
        text = text.replace("[", "").replace("]", "")
    if "/" not in src:
        text = _ALT_WORD_RE.sub(
            lambda m: m.group(0) if (m.group(1).lower(), m.group(2).lower()) in _ALT_OK else m.group(1), text)
        text = re.sub(r"[ \t]*\s/\s[ \t]*", ", ", text)
    src_l = src.lower()

    def fix_hyphen(m):
        part = _fused_hyphen_part(m.group(1))
        if part and m.group(1).lower() not in src_l:
            return f"{part[0]} {part[1]}-"
        return m.group(0)

    text = _HYPHEN_RE.sub(fix_hyphen, text)

    def fix_plain(m):
        part = _fused_plain_part(m.group(0))
        if part and m.group(0).lower() not in src_l:
            return f"{part[0]} {part[1]}"
        return m.group(0)

    text = _WORD_RE.sub(fix_plain, text)
    return re.sub(r"[ \t]{2,}", " ", text).strip() or (en or "").strip()



# ------------------------------------------------------- model chatter / degeneration
# The local model sometimes writes its own reasoning into a subtitle ("... let me
# check. \"full duplex\" () refers to ..."), echoes the request back, returns a
# translation inside the JSON key, or degenerates into filler ("way enough",
# "ors enough", "wayto", "enoughs"). None of that is subtitle text.
_META_PATTERNS = [
    (re.compile(r"\blet me (?:check|refine|think|see|re-?read|reconsider|revise|review|look|try|verify|confirm)\b", re.I),
     "model self-talk ('let me check/refine...')"),
    (re.compile(r"\b(?:refers to|meaning of|the meaning is)\b", re.I), "an explanation ('refers to') instead of a translation"),
    (re.compile(r"(?:^|[\s(\[])(?:note|translation|translated|literal(?:ly)?|meaning|explanation|comment|draft|revised|revision|output|english)\s*:", re.I),
     "a note or label ('Note:', 'Translation:')"),
    (re.compile(r"\(\s*\)"), "empty parentheses"),
    (re.compile(r"\((?:implied|implicit|sic|lit\.?|literally|meaning|i\.e\.|e\.g\.)[^)]*\)", re.I),
     "a translator's note in parentheses"),
    (re.compile(r"\b(?:or perhaps better|better translation|a better rendering|here the (?:source|original)|the (?:source|original) (?:text|says|means)|in the (?:source|original))\b", re.I),
     "commentary about the translation"),
    (re.compile(r"\b(?:as an ai|i can't translate|i cannot (?:translate|fulfill|assist|comply|provide|generate|process)\b|sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't|am unable to|won't)\s+(?:translate|fulfill|assist|help|comply|provide|generate|process))\b", re.I), "a refusal or AI disclaimer"),
    (re.compile(r"\b(?:previous_cues|upcoming_cues|source_language|film_notes|character_names)\b|\"(?:src|draft|revise|translate)\"\s*:"),
     "echoed request data"),
    (re.compile(r"\?\s*(?:let me (?:check|refine|think|see)|hmm+|wait)\b", re.I), "a question the model asked itself"),
    (re.compile(r"\b(?:better\s+said\s*:?|or\s+rather\s*:|more\s+precisely\s*:|or\s+better\s+yet\s*:)", re.I),
     "self-correction commentary ('better said:', 'or rather:')"),
    (re.compile(r"\b(?:even\s+or\s+maybe|or\s+maybe\s+(?:better|rather|even))\b", re.I),
     "hedging self-talk ('or maybe')"),
]
_DEGEN_PATTERNS = [
    (re.compile(r"\benoughs\b", re.I), "'enoughs'"),
    (re.compile(r"\bwayto\b", re.I), "'wayto'"),
    (re.compile(r"\bwaym\b", re.I), "'waym'"),
    (re.compile(r"\b(?:ors|ands|relateds|sgetting)\b", re.I), "a broken word ending in -s"),
    (re.compile(r"\bway\b[\s,-]+(?:\w+\s+){0,2}enough\b", re.I), "filler 'way ... enough'"),
    (re.compile(r"\benough\b[\s,]+(?:\w+\s+){0,1}(?:way|certain)\b", re.I), "filler 'enough ... way/certain'"),
    (re.compile(r"\b(?:able|or|even|to|any|certain|large|thick|single)\s+enough\s+(?:robot|model|way|lattices|do|to handle)\b", re.I),
     "filler 'enough' inside a phrase"),
    (re.compile(r"\b(?:this|that) or (?:this|that)\b", re.I), "placeholder 'this or that'"),
    (re.compile(r",\s*,"), "a doubled comma"),
    (re.compile(r"\w\*\*|\*\*\w|\*\*"), "stray markdown asterisks"),
    (re.compile(r"\$"), "a stray '$' artifact"),
    (re.compile(r"\b(?:and|or|but|last)\s+enough\b", re.I), "filler 'enough'"),
        (re.compile(r"\bhappinesss\b", re.I), "'happinesss'"),
    (re.compile(r"\bmaybe\.\.\.\s*$", re.I), "a trailing 'maybe...'"),
    (re.compile(r"\bcertaintly\b", re.I), "misspelled filler 'certaintly'"),
    (re.compile(r"\bwayless\b", re.I), "garbled word 'wayless'"),
    (re.compile(r"\bway-to-be\b", re.I), "garbled filler 'way-to-be'"),
    (re.compile(r"\band\s+or\b", re.I), "run-on alternative 'and or'"),
    (re.compile(r"\b(?:when|if|while|where)\s+or\s+even\s+(?:if|when|while|where)\b", re.I),
     "run-on alternative ('when or even if')"),
    (re.compile(r"\b(?:way\s+)?(?:beyond|aside|apart)\s+or\s+(?:aside|beyond|apart)\b", re.I),
     "run-on alternative ('beyond or aside')"),
    (re.compile(r"\b(besides|however|moreover|furthermore)\b[^.!?]{0,45};\s*\1\b", re.I),
     "repeated clause starter after semicolon"),
    (re.compile(r"\benough\s+(?:even|also|just|actually|really|lets|makes|does|can|will|would|could|should|has|have|is|are|was|were)\b", re.I),
     "stray filler 'enough'"),
    (re.compile(r"\b(?:any|certain|certaintly|some|much|many)\s+enough\b", re.I),
     "stray filler 'enough'"),
    (re.compile(r"\bhave\s+enough\s+to\s+be\s+(?:proud|happy|glad|sure|certain)\b", re.I),
     "filler 'have enough to be...'"),
    (re.compile(r"\b(?:existing|current|various|different|other|new|own|special)\s+certain\b", re.I),
     "stray filler 'certain'"),
    (re.compile(r"\b(?:replicate|reproduce|understand|express|capture|mimic|imitate|convey|show|do|make)\s+any\s+way\b", re.I),
     "stray filler 'any way'"),
    (re.compile(r"\bmakes\s+way\s+too\b", re.I), "missing object in 'makes way too'"),
    (re.compile(r"\bour\s+way\s+we\b", re.I), "garbled phrase 'our way we'"),
    (re.compile(r"\beven\s+able\s+to\b", re.I), "stray 'even able to' fragment"),
    (re.compile(r"(?:^|[:;\u2014\u2013])\s*able\s+to\b", re.I), "bare 'able to' fragment"),
    (re.compile(r"\b(the|a|an|to|of|in|on|at|for|with|and|or|is|are|was|were|we|it|that|this|even|way|enough|certain)\s+\1\b", re.I),
     "a doubled word"),
]


def _norm_words(text: str) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub("", text or "")).strip().casefold()


def find_model_artifacts(src: str, en: str) -> List[str]:
    """Meta-commentary or degenerated filler in one English cue (empty = clean)."""
    en = en or ""
    src_n = _norm_words(src)
    problems: List[str] = []
    for rx, why in _META_PATTERNS + _DEGEN_PATTERNS:
        m = rx.search(en)
        if not m:
            continue
        frag = _norm_words(m.group(0))
        # Respect wording that is genuinely in the source (e.g. a quoted label).
        if frag and frag in src_n:
            continue
        if why == "empty parentheses" and "()" in (src or "").replace(" ", ""):
            continue
        problems.append("it contains " + why + " - write only the spoken subtitle line")
    return problems


def artifact_score(src: str, en: str) -> int:
    return len(find_model_artifacts(src, en))


# Number guard: verify that Arabic numbers (and clear quantitative Chinese numerals)
# from the source survive intact in the English subtitle, and catch corrupted digit
# tokens like "202on".
_ARABIC_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9])")
_CORRUPT_NUM_RE = re.compile(r"\b(\d+)([A-Za-z]+)\b")
_VALID_NUM_SUFFIXES = frozenset((
    "st", "nd", "rd", "th", "s", "d", "k", "g", "p", "x", "h", "hr", "hrs",
    "m", "cm", "mm", "km", "kg", "mg", "ms", "hz", "khz", "mhz", "ghz",
    "w", "kw", "mw", "gb", "mb", "kb", "tb", "fps", "bit", "bits",
    "v", "a", "db", "min", "sec", "am", "pm", "b", "px", "mph", "kph",
    "rpm", "nm", "dof", "gen", "yr", "yrs", "mo", "mos", "wk", "wks",
))
_MONTH_NAMES = {
    1: ("january", "jan"), 2: ("february", "feb"), 3: ("march", "mar"),
    4: ("april", "apr"), 5: ("may",), 6: ("june", "jun"),
    7: ("july", "jul"), 8: ("august", "aug"), 9: ("september", "sep", "sept"),
    10: ("october", "oct"), 11: ("november", "nov"), 12: ("december", "dec"),
}
_ONES_WORDS = {
    0: ("zero", "oh"), 1: ("one", "first", "once", "single", "a", "an"),
    2: ("two", "second", "twice", "double", "both", "couple", "pair"),
    3: ("three", "third", "triple", "thrice"), 4: ("four", "fourth", "quarter"),
    5: ("five", "fifth"), 6: ("six", "sixth"), 7: ("seven", "seventh"),
    8: ("eight", "eighth"), 9: ("nine", "ninth"), 10: ("ten", "tenth"),
    11: ("eleven", "eleventh"), 12: ("twelve", "twelfth", "dozen"),
    13: ("thirteen", "thirteenth"), 14: ("fourteen", "fourteenth"),
    15: ("fifteen", "fifteenth"), 16: ("sixteen", "sixteenth"),
    17: ("seventeen", "seventeenth"), 18: ("eighteen", "eighteenth"),
    19: ("nineteen", "nineteenth"),
}
_TENS_WORDS = {
    20: ("twenty", "twentieth"), 30: ("thirty", "thirtieth"),
    40: ("forty", "fortieth"), 50: ("fifty", "fiftieth"),
    60: ("sixty", "sixtieth"), 70: ("seventy", "seventieth"),
    80: ("eighty", "eightieth"), 90: ("ninety", "ninetieth"),
}
_ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000}
_ZH_IDIOMS = (
    "万一", "十分", "百般", "千方百计", "千万别", "千万不要", "千万不能",
    "成千上万", "一举两得", "三心二意", "四面八方", "五颜六色", "七上八下",
    "八九不离十", "九牛一毛", "十全十美", "半斤八两", "百分百", "一模一样",
    "一无所有", "一帆风顺", "一心一意", "二话不说", "千千万万", "百闻不如一见",
)
_ZH_QUANT_RE = re.compile(
    r"(?<![零〇一二两三四五六七八九十百千万亿])"
    r"([二两三四五六七八九]十[一二三四五六七八九]?|"
    r"[一二两三四五六七八九]百(?:[零〇]?[一二三四五六七八九](?:十[一二三四五六七八九]?)?)?|"
    r"[一二两三四五六七八九]千(?:[零〇一二三四五六七八九十百]{1,5})?|"
    r"[一二两三四五六七八九十百千]+万|"
    r"[一二两三四五六七八九十百千]+亿|"
    r"百万|几百万|几千|几百)"
)


def _int_english_forms(n: int) -> List[str]:
    if n in _ONES_WORDS:
        return list(_ONES_WORDS[n])
    if n in _TENS_WORDS:
        return list(_TENS_WORDS[n])
    if 21 <= n <= 99:
        tens, ones = divmod(n, 10)
        tw = _TENS_WORDS[tens * 10][0]
        ow = _ONES_WORDS[ones][0]
        return [f"{tw}-{ow}", f"{tw} {ow}"]
    if n == 100:
        return ["hundred", "a hundred", "one hundred"]
    if n == 1000:
        return ["thousand", "a thousand", "one thousand"]
    if n == 1_000_000:
        return ["million", "millions"]
    if n == 1_000_000_000:
        return ["billion", "billions"]
    if n % 100 == 0 and 200 <= n <= 900:
        ow = _ONES_WORDS[n // 100][0]
        return [f"{ow} hundred"]
    if n % 1000 == 0 and 2000 <= n <= 9000:
        ow = _ONES_WORDS[n // 1000][0]
        return [f"{ow} thousand"]
    return []


def _parse_zh_number(s: str) -> Optional[int]:
    if s in ("百万", "几百万"):
        return 1_000_000
    if s == "几千":
        return 1000
    if s == "几百":
        return 100
    total = 0
    section = 0
    num = 0
    for ch in s:
        if ch in _ZH_DIGITS:
            num = _ZH_DIGITS[ch]
        elif ch in _ZH_UNITS:
            unit = _ZH_UNITS[ch]
            if num == 0 and unit == 10 and section == 0:
                num = 1
            section += num * unit
            num = 0
        elif ch == "万":
            section = (section + num) or 1
            total += section * 10_000
            section = 0
            num = 0
        elif ch == "亿":
            section = (section + num) or 1
            total += section * 100_000_000
            section = 0
            num = 0
        else:
            return None
    return total + section + num


def _number_present_in_english(norm: str, en_plain: str, en_low: str, is_pct: bool = False,
                               month: Optional[int] = None) -> bool:
    en_no_commas = re.sub(r"(?<=\d),(?=\d{3}\b)", "", en_plain)
    if is_pct:
        if re.search(rf"(?<!\d){re.escape(norm)}\s*(?:%|percent|per\s+cent\b)", en_no_commas, re.I):
            return True
    else:
        if re.search(rf"(?<!\d){re.escape(norm)}(?!\d)", en_no_commas):
            return True
    if month and month in _MONTH_NAMES:
        for mname in _MONTH_NAMES[month]:
            if re.search(rf"\b{re.escape(mname)}\b", en_low):
                return True
    if re.fullmatch(r"\d+", norm):
        val = int(norm)
        for form in _int_english_forms(val):
            if re.search(rf"\b{re.escape(form)}\b", en_low):
                return True
        if val >= 1_000_000 and val % 1_000_000 == 0 and re.search(r"\bmillions?\b", en_low):
            return True
        if val >= 1000 and val % 1000 == 0 and re.search(r"\bthousands?\b", en_low):
            return True
        if val >= 100 and val % 100 == 0 and re.search(r"\bhundreds?\b", en_low):
            return True
    return False


def find_number_problems(src: str, en: str) -> List[str]:
    """Check that numbers from src appear unchanged in en and no digits were corrupted."""
    src_plain = TAG_RE.sub("", src or "")
    en_plain = TAG_RE.sub("", en or "")
    en_low = en_plain.casefold()
    src_low = src_plain.casefold()
    problems: List[str] = []
    seen_missing = set()

    # 1. Corrupted digit+letter tokens in English (e.g. "202on").
    for m in _CORRUPT_NUM_RE.finditer(en_plain):
        tok = m.group(0)
        suffix = m.group(2).lower()
        if suffix in _VALID_NUM_SUFFIXES:
            continue
        if tok.casefold() in src_low:
            continue
        problems.append(f"corrupted number token '{tok}' - write the exact number from the source")

    # 2. Arabic numbers in source.
    for m in _ARABIC_NUM_RE.finditer(src_plain):
        raw = m.group(1)
        is_pct = raw.endswith("%")
        norm = raw.rstrip("%").replace(",", "")
        after = src_plain[m.end():m.end() + 2]
        month = None
        if not is_pct and re.fullmatch(r"\d+", norm) and after.startswith("月"):
            iv = int(norm)
            if 1 <= iv <= 12:
                month = iv
        if not _number_present_in_english(norm, en_plain, en_low, is_pct=is_pct, month=month):
            key = raw
            if key not in seen_missing:
                seen_missing.add(key)
                problems.append(f"number '{raw}' from the source is missing or changed - keep every number exact")

    # 3. Clear quantitative Chinese numerals in source (skip idioms).
    scrubbed = src_plain
    for idiom in _ZH_IDIOMS:
        scrubbed = scrubbed.replace(idiom, " ")
    for m in _ZH_QUANT_RE.finditer(scrubbed):
        zhtok = m.group(1)
        val = _parse_zh_number(zhtok)
        if val is None or val < 20:
            continue
        if not _number_present_in_english(str(val), en_plain, en_low):
            if zhtok not in seen_missing:
                seen_missing.add(zhtok)
                problems.append(f"number '{zhtok}' ({val}) from the source is missing or changed - keep every number exact")

    return problems


def number_score(src: str, en: str) -> int:
    return len(find_number_problems(src, en))


def _quality_score(src: str, en: str) -> int:
    return artifact_score(src, en) + number_score(src, en)


_KEY_PREFIX = re.compile(r"^\s*(\d+)(?!\d)")


def _key_index(key, group: List[int]) -> Optional[int]:
    """Cue index for a reply key: exact '149', or a corrupted '14serf' / '149_text'
    when the leading number is the only cue in the batch that starts that way."""
    k = str(key)
    try:
        idx = int(k.strip()) - 1
        if idx in group:
            return idx
    except ValueError:
        pass
    m = _KEY_PREFIX.match(k)
    if not m or k.strip() == m.group(1):
        return None
    digits = m.group(1)
    cands = [i for i in group if str(i + 1).startswith(digits)]
    if len(cands) == 1:
        return cands[0]
    # Longer prefix wins when several cues share the leading digits.
    exact = [i for i in group if str(i + 1) == digits]
    if len(exact) == 1 and not k.strip()[len(digits):len(digits) + 1].isdigit():
        return exact[0]
    return None


def recover_reply_keys(obj: dict, group: List[int]) -> dict:
    """Map corrupted or wrapped reply keys back to cue numbers.

    Handles a reply that echoes the request ({"revise": {"149": {"draft": ...}}})
    by unwrapping it, and keys where the model glued words onto the number."""
    if not isinstance(obj, dict):
        return obj
    expected = {str(i + 1) for i in group}
    if not (set(map(str, obj)) & expected):
        for wrap in ("revise", "translate", "translations", "cues", "output", "result"):
            inner = obj.get(wrap)
            if isinstance(inner, dict):
                obj = inner
                break
    out = {}
    for k, v in obj.items():
        if isinstance(v, dict):
            # {"149": {"draft": "..."}} is an echoed request, not a revision.
            v = v.get("en") or v.get("translation") or v.get("text") or ""
        idx = _key_index(k, group)
        if idx is None:
            continue
        key = str(idx + 1)
        if key in out and str(k).strip() != key:
            continue  # an exact key already filled it
        if str(k).strip() == key or key not in out:
            out[key] = v
    return out


def strip_model_artifacts(en: str) -> str:
    """Last resort when a retry still left model chatter or filler in a cue.

    Drops sentences that are the model's own commentary, removes translator notes,
    empty parentheses, markdown and filler tokens. Never returns an empty string
    unless nothing usable is left, in which case the input is returned."""
    text = en or ""
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    kept = []
    for part in parts:
        if re.search(r"\blet me (?:check|refine|think|see|re-?read|revise|review)\b", part, re.I):
            continue
        if re.search(r"\brefers to\b", part, re.I):
            continue
        if re.search(r"\bor perhaps better\b", part, re.I):
            # keep what follows the commentary marker if anything does
            after = re.split(r"\bor perhaps better\b:?\s*", part, flags=re.I)[-1]
            if after.strip():
                kept.append(after.strip())
            continue
        kept.append(part)
    text = " ".join(kept)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\((?:implied|implicit|sic|lit\.?|literally)[^)]*\)", "", text, flags=re.I)
    text = text.replace("**", "")
    text = re.sub(r"\$([A-Za-z]+)", r"\1", text)
    text = text.replace("$", "")
    text = re.sub(r"\b(?:wayto|waym|enoughs|way-to-be)\b\s*", "", text, flags=re.I)
    text = re.sub(r"\bcertaintly\b", "certainly", text, flags=re.I)
    text = re.sub(r"\band\s+or\b", "or", text, flags=re.I)
    text = re.sub(r"\bbetter\s+said\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\b(the|a|an|to|of|in|on|at|for|with|and|or|is|are|was|were|we|it|that|this|even|way|enough|certain)\s+\1\b", r"\1", text, flags=re.I)
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text or (en or "")


def notes_from_path(src: str) -> str:
    """Guess 'Title (Year)' film notes from the source file's folder name."""
    parts = [x for x in (src or "").replace(chr(92), "/").split("/") if x]
    if parts:
        parts = parts[:-1]  # drop the filename
    for name in reversed(parts):
        if name.lower() in _GENERIC_FOLDERS:
            continue
        if re.fullmatch(r"[A-Za-z]:", name):
            continue
        return name
    return ""


def fingerprint(cues: List[Cue], lang: str, extra: str = "") -> str:
    h = hashlib.sha1((lang + "|" + extra).encode())
    for c in cues:
        h.update(f"{c.number}|{c.timing}|{c.text}\n".encode("utf-8", "replace"))
    return h.hexdigest()


_SENTENCE_END_RE = re.compile(r'(?:(?<!\.\.)[.!?]|[!?]["\'\u201d\u2019\)]|(?<!\.\.)\.["\'\u201d\u2019\)]|\))\s*$')
_LEADING_LOWER_RE = re.compile(r'^((?:<i>|<b>|\s|["\'\u201c\u2018\(\-\u2014])*)([a-z])')
_SRC_NEW_START_RE = re.compile(r'^[\s\u200e\u200f]*(?:[\(（"“「『]|-\s*)')
_SRC_CLOSE_QUOTE_RE = re.compile(r'[”」』"]\s*$')
_SRC_OPEN_QUOTE_RE = re.compile(r'[“「『"]')


def fix_casing_and_quotes(cues: List[Cue], results: Dict[int, str]) -> Dict[int, str]:
    """Fix lowercase sentence starts introduced by retries/reviews (respecting genuine
    cross-cue continuations) and restore dropped closing quotes."""
    if not results:
        return {}
    out: Dict[int, str] = {}
    prev_en: Optional[str] = None
    open_quote = False
    for i in sorted(results):
        text = results[i]
        if not text or not text.strip():
            prev_en = text
            continue
        src = cues[i].text if i < len(cues) else ""
        fixed = text

        m = _LEADING_LOWER_RE.match(fixed)
        if m:
            prev_stripped = (prev_en or "").rstrip()
            opens_quote = any(ch in m.group(1) for ch in ('"', "'", "\u201c", "\u2018"))
            is_continuation = (
                bool(prev_stripped)
                and not _SENTENCE_END_RE.search(prev_stripped)
                and not _SRC_NEW_START_RE.match(src)
                and not opens_quote
            )
            if not is_continuation:
                fixed = m.group(1) + m.group(2).upper() + fixed[m.end():]

        dquotes = fixed.count('"')
        src_closes = bool(_SRC_CLOSE_QUOTE_RE.search(src))
        src_opens = bool(_SRC_OPEN_QUOTE_RE.search(src))
        if src_closes and not fixed.rstrip().endswith('"'):
            if (dquotes % 2 == 1) or (open_quote and dquotes == 0):
                fixed = fixed.rstrip() + '"'
                dquotes = fixed.count('"')
        elif src_opens and src_closes and dquotes % 2 == 1 and not fixed.rstrip().endswith('"'):
            fixed = fixed.rstrip() + '"'
            dquotes = fixed.count('"')

        if dquotes % 2 == 1:
            open_quote = not open_quote
        elif src_closes:
            open_quote = False

        if fixed != text:
            out[i] = fixed
        prev_en = fixed
    return out



class Translator:
    def __init__(self, provider, options: Options = None, log: Callable[[str], None] = None,
                 progress: Callable[[int, int], None] = None,
                 cancel: threading.Event = None, sleep: Callable[[float], None] = time.sleep,
                 status: Callable[[dict], None] = None):
        self.p = provider
        self.o = options or Options()
        self.log = log or (lambda m: None)
        self.progress = progress or (lambda d, t: None)
        self.status = status or (lambda info: None)
        self.cancel = cancel or threading.Event()
        self.sleep = sleep
        self.results: Dict[int, str] = {}   # cue list index -> translated text
        self.failed: List[int] = []
        self.warnings: List[str] = []
        self.tokens_in = 0
        self.tokens_out = 0
        self.requests = 0
        self._last_call = 0.0
        self._cues: List[Cue] = []
        self._lang = ""
        self._ckpt_path: Optional[str] = None
        self._fp = ""
        self._todo_total = 0
        self._checked: set = set()      # cue indexes that already went through the output check
        self._retry_level = 0           # 0 = first try; raised on retries (Ollama sampling escalation)
        self._repeat_limit_retry = False
        self._context_mode = "normal"   # "normal" | "dedupe" | "none"
        self._retried_texts: Dict[int, str] = {}

    def _warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)
        self.log("WARNING: " + msg)

    def _make_groups(self, pending: List[int], bs: int) -> List[List[int]]:
        """Split pending cues into batches of at most bs cues.

        Chinese cues carry more meaning per character, and long Chinese cues made
        12-cue batches drop cues. For CJK sources a batch is also capped by the
        number of source characters (Options.cjk_batch_chars)."""
        budget = int(getattr(self.o, "cjk_batch_chars", 0) or 0)
        cjk = (self._lang or "").lower() in ("zh", "yue", "chinese", "cantonese", "ja", "ko")
        groups: List[List[int]] = []
        cur: List[int] = []
        chars = 0
        for i in pending:
            n = len(re.sub(r"\s+", "", self._cues[i].text or ""))
            if cur and (len(cur) >= bs or (cjk and budget and chars + n > budget)):
                groups.append(cur)
                cur, chars = [], 0
            cur.append(i)
            chars += n
        if cur:
            groups.append(cur)
        return groups

    def _span(self, group: List[int]) -> str:
        """'cues 1–12 of 449' using the subtitle numbers in this batch."""
        first = self._cues[group[0]].number
        last = self._cues[group[-1]].number
        total = self._todo_total
        if first == last:
            return f"cue {first} of {total}"
        return f"cues {first}–{last} of {total}"

    def _emit(self, done: int, total: int, **info) -> None:
        payload = {
            "done": done,
            "total": total,
            "cues_done": info.pop("cues_done", None),
            "cues_total": self._todo_total,
            **info,
        }
        self.progress(done, total)
        self.status(payload)

    def _eta_seconds(self, remaining_cues: int) -> Optional[float]:
        times = list(self._batch_times)
        if not times:
            return None
        # The first batch often includes model load, so drop it once we have more.
        if len(times) >= 2:
            times = times[1:] or times
        avg = sum(times) / len(times)
        bs = max(1, int(self.o.batch_size))
        remaining_batches = math.ceil(remaining_cues / bs) if remaining_cues else 0
        return avg * remaining_batches

    # ------------------------------------------------------------------ public
    def run(self, cues: List[Cue], lang: str, checkpoint_path: Optional[str] = None) -> Dict[int, str]:
        self._cues, self._lang = cues, lang
        self._ckpt_path = checkpoint_path
        self._fp = fingerprint(cues, lang, ("refine" if self.o.refine else "off") + "|" + (self.o.character_names or "").strip())
        self._batch_times: List[float] = []
        todo = [i for i, c in enumerate(cues) if has_speech(c.text)]
        self._todo_total = len(todo)
        self._load_checkpoint()
        pending = [i for i in todo if i not in self.results]
        done0 = len(todo) - len(pending)
        if done0:
            self.log(f"Resuming: {done0} of {len(todo)} cues were already translated in an earlier run.")
        steps = 2 if self.o.refine else 1
        total_steps = len(todo) * steps
        self._emit(
            done0 * steps, total_steps,
            phase="loading",
            message="Loading translation model…",
            cues_done=done0,
            words_so_far=0,
        )
        bs = max(1, int(self.o.batch_size))
        groups = self._make_groups(pending, bs)
        finished = done0
        self._checked = set()
        self._retried_texts = {}
        if done0:
            self._output_check([i for i in todo if i in self.results and i not in self.failed])
        for group in groups:
            self._check_cancel()
            cycle_t0 = time.time()
            self._current_phase = "translate"
            self._emit(
                finished * steps, total_steps,
                phase="translate",
                message=f"Translating {self._span(group)}…",
                cues_done=finished,
                words_so_far=0,
                batch_seconds=(self._batch_times[-1] if self._batch_times else None),
                eta_seconds=self._eta_seconds(len(todo) - finished),
            )
            self._translate_group(group)
            self._emit(
                finished * steps + len(group), total_steps,
                phase="translate",
                message=f"Translated {self._span(group)}.",
                cues_done=finished + len(group),
                words_so_far=0,
            )
            if self.o.refine:
                refineable = [i for i in group if i in self.results and i not in self.failed]
                if refineable:
                    self._current_phase = "refine"
                    self._emit(
                        finished * steps + len(group), total_steps,
                        phase="refine",
                        message=f"Second pass (refine) on {self._span(refineable)}…",
                        cues_done=finished,
                        words_so_far=0,
                    )
                    self._refine_group(refineable)
                self._emit(
                    finished * steps + len(group) * 2, total_steps,
                    phase="refine",
                    message=f"Finished the second pass on {self._span(group)}.",
                    cues_done=finished + len(group),
                    words_so_far=0,
                )
            self._output_check([i for i in group if i in self.results and i not in self.failed])
            self._save_checkpoint()
            finished += len(group)
            self._batch_times.append(time.time() - cycle_t0)
            self._emit(
                finished * steps, total_steps,
                phase="translate",
                message=f"Translated {finished} of {len(todo)} cues.",
                cues_done=finished,
                words_so_far=0,
                batch_seconds=self._batch_times[-1],
                eta_seconds=self._eta_seconds(len(todo) - finished),
            )
        self._emit(
            total_steps, total_steps,
            phase="done",
            message=f"Translated {len(todo)} of {len(todo)} cues.",
            cues_done=len(todo),
            words_so_far=0,
            batch_seconds=(self._batch_times[-1] if self._batch_times else None),
            eta_seconds=0,
        )
        self._apply_name_fixes()
        self._condense_long_cues()
        self._sanity_check()
        cq = fix_casing_and_quotes(self._cues, self.results)
        if cq:
            self.results.update(cq)
        return self.results

    def build_cues(self) -> List[Cue]:
        """Final cues: original numbers and timing, translated + laid out in <=2 lines.

        With Options.split_long_cues (off by default) a cue that still cannot fit
        2 lines is split into sequential cues with proportional timestamps, and
        all cues are renumbered."""
        out = []
        for i, c in enumerate(self._cues):
            if i in self.results:
                text = reflow_two_lines(self.results[i], self.o.max_chars)
            else:
                text = c.text if is_cjk_text(c.text) else reflow_two_lines(c.text, self.o.max_chars)
            out.append(Cue(c.number, c.timing, text, c.start_ms, c.end_ms, c.repaired))
        if getattr(self.o, "split_long_cues", True):
            out = split_long_cues(
                out,
                self.o.max_chars,
                max_cps=getattr(self.o, "max_cps", 20.0),
                min_ms=getattr(self.o, "min_split_ms", 1000),
            )
        return out

    def partial_cues(self) -> List[Cue]:
        return [Cue(c.number, c.timing, reflow(self.results[i], self.o.max_chars), c.start_ms, c.end_ms)
                for i, c in enumerate(self._cues) if i in self.results and i not in self.failed]

    def finish_checkpoint(self):
        if self._ckpt_path and os.path.exists(self._ckpt_path):
            try:
                os.remove(self._ckpt_path)
            except OSError:
                pass

    # --------------------------------------------------------------- internals
    def _check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def _load_checkpoint(self):
        p = self._ckpt_path
        if not p or not os.path.exists(p):
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("fingerprint") == self._fp:
                self.results = {int(k): v for k, v in d.get("translations", {}).items()
                                if int(k) < len(self._cues)}
        except (OSError, ValueError):
            self.log("Note: ignoring an unreadable progress file.")

    def _save_checkpoint(self):
        if not self._ckpt_path:
            return
        data = {"fingerprint": self._fp,
                "translations": {str(i): t for i, t in self.results.items() if i not in self.failed}}
        try:
            tmp = self._ckpt_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, self._ckpt_path)
        except OSError as e:
            self.log(f"Warning: could not save progress file: {e}")

    @staticmethod
    def _norm_ctx(text: str) -> str:
        return re.sub(r"\s+", " ", TAG_RE.sub("", text or "")).strip().casefold()

    def _dedupe_context(self, items: list, key) -> list:
        """Drop repeated context lines (Whisper hallucination loops such as the same
        sentence three times in a row), keeping the occurrence nearest the batch.
        `items` is in film order. Consecutive duplicates collapse to one; a line that
        appears 3+ times anywhere in the window keeps only its last occurrence."""
        out = []
        for item in items:
            if out and self._norm_ctx(key(out[-1])) == self._norm_ctx(key(item)):
                out[-1] = item
                continue
            out.append(item)
        counts: Dict[str, int] = {}
        for item in out:
            k = self._norm_ctx(key(item))
            counts[k] = counts.get(k, 0) + 1
        kept = []
        for pos, item in enumerate(out):
            k = self._norm_ctx(key(item))
            if counts.get(k, 0) >= 3 and any(self._norm_ctx(key(x)) == k for x in out[pos + 1:]):
                continue
            kept.append(item)
        return kept

    def _set_retry_state(self, level: int = 0, repeat_limit: bool = False, context_mode: str = "normal"):
        self._retry_level = max(0, int(level))
        self._repeat_limit_retry = bool(repeat_limit)
        self._context_mode = context_mode
        # Only the local Ollama engine gets escalated sampling; other providers ignore it.
        if hasattr(self.p, "retry_level"):
            self.p.retry_level = self._retry_level
            self.p.retry_repeat_limit = self._repeat_limit_retry

    def _context(self, group: List[int]):
        first, last = group[0], group[-1]
        prev = []
        i = first - 1
        while i >= 0 and len(prev) < self.o.context_cues:
            if has_speech(self._cues[i].text):
                item = {"src": self._cues[i].text}
                if i in self.results and i not in self.failed:
                    item["en"] = self.results[i]
                prev.append(item)
            i -= 1
        prev.reverse()
        mode = getattr(self, "_context_mode", "normal")
        if mode == "none":
            return [], []
        prev = self._dedupe_context(prev, lambda it: it.get("src", ""))
        nxt = []
        i = last + 1
        while i < len(self._cues) and len(nxt) < self.o.lookahead_cues:
            if has_speech(self._cues[i].text):
                nxt.append(self._cues[i].text)
            i += 1
        nxt = self._dedupe_context(nxt, lambda t: t)
        return prev, nxt

    def _base_payload(self, group: List[int]) -> dict:
        prev, nxt = self._context(group)
        payload = {"source_language": LANG_NAMES.get(self._lang, self._lang),
                   "previous_cues": prev, "upcoming_cues": nxt}
        if self.o.film_notes.strip():
            payload["film_notes"] = self.o.film_notes.strip()
        names = self._character_names()
        if names:
            payload["character_names"] = names
        return payload

    def _character_names(self):
        from .names import parse_character_names
        return parse_character_names(getattr(self.o, "character_names", "") or "")

    def _system_prompt(self, base: str) -> str:
        return base + language_clause(self._lang) + names_clause(self._character_names())

    def _apply_name_fixes(self) -> None:
        names = self._character_names()
        if not names or not self.results:
            return
        from .names import correct_translations
        fixed, replacements = correct_translations(self.results, names)
        self.results = fixed
        if replacements:
            bits = ", ".join(f"{old} -> {new}" for old, new in replacements)
            self.log(f"Corrected {len(replacements)} near-miss character name(s): {bits}.")

    def _call(self, system: str, payload: dict) -> str:
        wait = self.o.min_interval - (time.time() - self._last_call)
        if wait > 0:
            self.sleep(wait)
        self._last_call = time.time()
        self.requests += 1

        def on_delta(chunk: str):
            from .jobstatus import words_in
            words = words_in(chunk)
            if not words:
                return
            # Keep the current cue-range message; just attach a live word count.
            self.status({
                "phase": getattr(self, "_current_phase", "writing"),
                "message": None,  # GUI keeps the last message if this is None
                "words_so_far": words,
                "cues_total": self._todo_total,
            })

        user = json.dumps(payload, ensure_ascii=False)
        n_cues = infer_cue_count(user)
        num_ctx = int(getattr(self.p, "num_ctx", 8192) or 8192)
        npred = num_predict_for(n_cues, num_ctx)
        loading = (not self._batch_times) and getattr(self, "_current_phase", "") != "refine"
        budget = batch_timeout_seconds(npred, loading=loading)
        try:
            text, usage = self.p.chat(
                system, user, on_delta=on_delta, num_predict=npred, timeout=budget,
            )
        except TypeError:
            try:
                text, usage = self.p.chat(system, user, on_delta=on_delta)
            except TypeError:
                text, usage = self.p.chat(system, user)
        self.tokens_in += int(usage.get("prompt_tokens", 0) or 0)
        self.tokens_out += int(usage.get("completion_tokens", 0) or 0)
        return text

    def _extract(self, obj: dict, group: List[int]) -> tuple:
        """Split a model JSON object into (clean, junk_but_usable) maps."""
        clean, junked = {}, {}
        for i in group:
            v = obj.get(str(i + 1))
            if isinstance(v, list):
                v = "\n".join(str(x) for x in v)
            if not (isinstance(v, str) and v.strip()):
                continue
            v = v.strip()
            if has_junk(v):
                junked[i] = v
            else:
                clean[i] = v
        return clean, junked

    def _src_for_model(self, i: int) -> str:
        t = self._cues[i].text
        return clean_japanese_furigana(t) if self._lang == "ja" else t

    def _request(self, group: List[int]) -> Dict[int, str]:
        payload = self._base_payload(group)
        payload["translate"] = {str(i + 1): self._src_for_model(i) for i in group}
        text = self._call(self._system_prompt(SYSTEM_PROMPT), payload)
        return self._extract(recover_reply_keys(parse_json_object(text), group), group)

    def _refine_request(self, group: List[int]) -> Dict[int, str]:
        payload = self._base_payload(group)
        payload["revise"] = {str(i + 1): {"src": self._src_for_model(i), "draft": self.results[i]}
                             for i in group}
        text = self._call(self._system_prompt(REFINE_PROMPT), payload)
        return self._extract(recover_reply_keys(parse_json_object(text), group), group)

    def _recheck_request(self, group: List[int]) -> Dict[int, str]:
        """Re-ask the model for cues the output check flagged (with the problem spelled out)."""
        payload = self._base_payload(group)
        payload["revise"] = {
            str(i + 1): {"src": self._cues[i].text, "draft": self.results[i],
                         "problem": "; ".join(self._problems.get(i) or ["fix the draft"])}
            for i in group}
        text = self._call(self._system_prompt(RECHECK_PROMPT), payload)
        return self._extract(recover_reply_keys(parse_json_object(text), group), group)

    def _output_check(self, indexes: List[int]) -> None:
        """Scan finished cues for bracketed/slashed alternatives and run-together words.

        Flagged cues are re-asked ONCE (with neighbouring cues as context). Anything still
        flagged afterwards is cleaned up in code, keeping the text. Cues whose source text
        itself has brackets or slashes are never flagged for those."""
        idx = [i for i in indexes if i not in self._checked and i in self.results]
        self._checked.update(idx)
        self._problems: Dict[int, List[str]] = {}
        for i in idx:
            src_i = self._cues[i].text
            cur = self.results[i]
            if self._retried_texts.get(i) == cur:
                continue
            probs = find_output_problems(src_i, cur)
            probs = probs + find_model_artifacts(src_i, cur)
            probs = probs + find_number_problems(src_i, cur)
            if probs:
                self._problems[i] = probs
                self._retried_texts[i] = cur
        if not self._problems:
            return
        flagged = sorted(self._problems)
        self.log(f"Output check: {len(flagged)} cue(s) have brackets, alternatives, run-together words, "
                 "model commentary or garbled filler; asking the model to fix just those...")
        # Group runs of neighbouring cues so each request carries real context.
        runs: List[List[int]] = []
        for i in flagged:
            if runs and i - runs[-1][-1] <= 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        for run in runs:
            self._check_cancel()
            before = {i: self.results[i] for i in run}
            try:
                self._fill_group(run, self._recheck_request)
            except (FatalError, RetryableError) as e:
                self.results.update(before)
                self.log(f"Output re-check failed ({e}); cleaning those cues up locally instead.")
            for i in run:
                if i not in self.results or not self.results[i].strip():
                    self.results[i] = before[i]
                elif _quality_score(self._cues[i].text, self.results[i]) > _quality_score(self._cues[i].text, before[i]):
                    self.results[i] = before[i]
        cleaned = 0
        for i in flagged:
            src_i = self._cues[i].text
            if find_output_problems(src_i, self.results[i]):
                fixed = clean_output_text(src_i, self.results[i])
                if fixed != self.results[i]:
                    self.results[i] = fixed
                    cleaned += 1
            if find_model_artifacts(src_i, self.results[i]):
                fixed = strip_model_artifacts(self.results[i])
                if fixed and fixed != self.results[i]:
                    self.results[i] = fixed
                    cleaned += 1
                if find_model_artifacts(src_i, self.results[i]):
                    self._warn(f"cue {self._cues[i].number} still looks like model commentary or "
                             "garbled filler after the retry; please check it.")
        if cleaned:
            self._warn(f"the model still left brackets/alternatives/run-together words in "
                     f"{cleaned} cue(s); cleaned them up locally.")

    def _fill_group(self, group: List[int], requester, _split_depth: int = 0) -> None:
        """Translate or refine group in place, with bounded retries, junk checks and splits."""
        pending = list(group)
        net_fail = 0
        attempt = 0
        repeat_fail = 0
        last_junked: Dict[int, str] = {}
        saved_state = (self._retry_level, self._repeat_limit_retry, self._context_mode)
        if requester is self._refine_request and _split_depth >= 1:
            max_att = 1
        elif _split_depth >= 1:
            max_att = min(2, self.o.max_attempts)
        else:
            max_att = self.o.max_attempts
        try:
            while pending and attempt < max_att:
                self._check_cancel()
                try:
                    clean, junked = requester(pending)
                    net_fail = 0
                except RepeatLimitError as e:
                    # Ollama aborted because the model looped. The same prompt with the same
                    # settings tends to loop again, so change the request instead.
                    repeat_fail += 1
                    if len(pending) > 1 and repeat_fail >= 2:
                        mid = max(1, len(pending) // 2)
                        self.log(f"{e} - splitting {len(pending)} cues into smaller batches "
                                 f"({mid} and {len(pending) - mid} cues)...")
                        self._fill_group(pending[:mid], requester)
                        self._fill_group(pending[mid:], requester)
                        return
                    if len(pending) == 1 and repeat_fail > max(1, int(self.o.max_repeat_retries)):
                        self._keep_after_repeat_limit(pending[0], requester)
                        return
                    level = self._retry_level + 1
                    # First repeat abort: drop repeated context lines. Again: no context at all.
                    mode = "normal" if (repeat_fail == 1 and len(pending) > 1) else "none"
                    self._set_retry_state(level, repeat_limit=True, context_mode=mode)
                    self.log(f"{e} - retrying {self._span(pending)} with stronger anti-repeat settings "
                             f"(retry level {level}, "
                             + ("repeated context lines removed" if mode == "normal" else "no surrounding context")
                             + f", {repeat_fail}/{self.o.max_repeat_retries if len(pending) == 1 else 1})...")
                    continue
                except RetryableError as e:
                    net_fail += 1
                    if net_fail > self.o.max_net_retries:
                        raise FatalError(f"Giving up after repeated errors: {e}")
                    delay = e.retry_after if e.retry_after is not None else min(60, 2 ** net_fail + random.random())
                    self.log(f"{e} - waiting {delay:.0f}s then retrying ({net_fail}/{self.o.max_net_retries})...")
                    self._sleep_cancellable(delay)
                    continue
                except BatchTimeout as e:
                    # Retry as a smaller batch; a single cue is retried then kept as original.
                    self.log(str(e))
                    if len(pending) > 1:
                        mid = max(1, len(pending) // 2)
                        self.log(f"Retrying as smaller batches ({mid} and {len(pending) - mid} cues)...")
                        self._fill_group(pending[:mid], requester)
                        self._fill_group(pending[mid:], requester)
                        return
                    attempt += 1
                    self._escalate_content_retry()
                    self.log(f"Retrying the leftover cue ({attempt}/{self.o.max_attempts})...")
                    continue
                except ValueError as e:      # bad JSON from the model
                    attempt += 1
                    self._escalate_content_retry()
                    self.log(f"Unusable reply ({e}); retrying ({attempt}/{self.o.max_attempts})...")
                    continue
                self.results.update(clean)
                last_junked.update(junked)
                pending = [i for i in pending if i not in clean]
                if not pending:
                    return
                attempt += 1
                self._escalate_content_retry()
                if junked:
                    self.log(f"Reply had non-Latin junk in {len(junked)} cue(s); retrying those "
                             f"({attempt}/{self.o.max_attempts})...")
                else:
                    self.log(f"Reply was missing {len(pending)} cue(s); retrying those "
                             f"({attempt}/{self.o.max_attempts})...")
            if not pending:
                return
            # Last resort for leftover junk: strip the bad characters and keep the rest.
            stripped = []
            still = []
            for i in pending:
                if i in last_junked:
                    cleaned = strip_junk(last_junked[i])
                    if cleaned:
                        self.results[i] = cleaned
                        stripped.append(i)
                        continue
                still.append(i)
            if stripped:
                self._warn(f"stripped leftover non-Latin characters from {len(stripped)} cue(s).")
            pending = still
            if not pending:
                return
            if len(pending) > 1:
                if requester is self._refine_request and _split_depth >= 1:
                    self.log(f"Note: cleanup left {len(pending)} cue(s) unchanged (kept first-pass translation).")
                    return
                if _split_depth == 0:
                    mid = len(pending) // 2
                    self.log(f"Splitting {len(pending)} stubborn cues into smaller batches...")
                    self._fill_group(pending[:mid], requester, _split_depth=1)
                    self._fill_group(pending[mid:], requester, _split_depth=1)
                    return
                if _split_depth == 1:
                    self.log(f"Falling back to single-cue translation with context for {len(pending)} cue(s)...")
                    for idx in pending:
                        self._set_retry_state(0, repeat_limit=False, context_mode="normal")
                        self._fill_group([idx], requester, _split_depth=2)
                    return
            i = pending[0]
            if requester in (self._refine_request, self._recheck_request, self._sanity_request):
                self.log(f"Note: cleanup left cue {self._cues[i].number} unchanged.")
                return
            self.results[i] = self._cues[i].text
            self.failed.append(i)
            self._warn(f"cue {self._cues[i].number} could not be translated; the original text was kept.")
        finally:
            # Whatever happened here, restore the settings this call started with
            # (normal at the top level; a split child does not reset its sibling).
            self._set_retry_state(*saved_state)

    def _escalate_content_retry(self) -> None:
        """A content-level retry (missing cue, junk, bad JSON): vary Ollama sampling a bit."""
        self._set_retry_state(self._retry_level + 1, repeat_limit=self._repeat_limit_retry,
                              context_mode=self._context_mode)

    def _keep_after_repeat_limit(self, i: int, requester) -> None:
        """One cue still makes Ollama abort with the token repeat limit after escalated,
        context-free retries: keep what we have and carry on with the film."""
        n = self._cues[i].number
        if requester in (self._refine_request, self._recheck_request, self._sanity_request):
            self._warn(f"cue {n}: Ollama kept stopping with 'token repeat limit reached'; "
                     "the earlier translation of this cue was kept.")
            return
        self.results[i] = self._cues[i].text
        if i not in self.failed:
            self.failed.append(i)
        self._warn(f"cue {n} could not be translated because Ollama kept stopping with "
                 f"'token repeat limit reached' (the model repeating itself); the original text was kept "
                 f"and the translation continues.")

    def _condense_request(self, group: List[int]) -> Dict[int, str]:
        payload = self._base_payload(group)
        payload["revise"] = {
            str(i + 1): {"src": self._cues[i].text, "draft": self.results[i],
                         "problem": ("too long for 2 lines of about 42 characters; shorten gently to about "
                                     + str(self._reading_budget(i))
                                     + " characters, keeping every name and clause"),
                         "max_chars": self._reading_budget(i)}
            for i in group}
        text = self._call(self._system_prompt(CONDENSE_PROMPT), payload)
        return self._extract(recover_reply_keys(parse_json_object(text), group), group)

    def _reading_budget(self, i: int) -> int:
        """Character budget for one cue: about 17 characters per second, capped at 2 x 42."""
        cue = self._cues[i]
        dur = max(0.0, (cue.end_ms - cue.start_ms) / 1000.0)
        cap = self.o.max_chars * 2
        speed = int(round(17 * dur)) if dur else cap
        return max(self.o.max_chars, min(cap, speed or cap))

    def _needs_shortening(self, i: int) -> bool:
        if i in self.failed or i not in self.results:
            return False
        return not fits_two_lines(self.results[i], self.o.max_chars)

    def _condense_long_cues(self) -> None:
        """Shorten translations that cannot be laid out in 2 lines of ~42 chars.

        A cue is shortened only when it cannot fit, and the model is asked to
        trim toward the character budget instead of summarizing. After each
        pass the result is laid out again; anything that still does not fit is
        asked once more. Condensed cues then go through the artifact check."""
        for attempt in range(2):
            todo = [i for i in sorted(self.results) if self._needs_shortening(i)]
            if not todo:
                break
            self.log(f"{len(todo)} cue(s) are too long for 2 subtitle lines; asking the model to shorten them...")
            bs = max(1, min(6, int(self.o.batch_size)))
            for k in range(0, len(todo), bs):
                self._check_cancel()
                group = todo[k:k + bs]
                before = {i: self.results[i] for i in group}
                try:
                    self._fill_group(group, self._condense_request)
                except (FatalError, RetryableError) as e:
                    self.results.update(before)
                    self.log(f"Shortening failed ({e}); keeping the longer lines.")
                    continue
                for i in group:
                    new = self.results.get(i, "")
                    old = before[i]
                    if (not new.strip()
                            or len(" ".join(new.split())) >= len(" ".join(old.split()))
                            or self._dropped_names(old, new)):
                        self.results[i] = old
                        continue
                    if _quality_score(self._cues[i].text, new) > _quality_score(self._cues[i].text, old):
                        self.results[i] = old
        condensed = [i for i in sorted(self.results) if i not in self.failed]
        self._checked.difference_update(condensed)
        self._output_check(condensed)
        self._apply_glossary_fixes()


    def _context_blob(self, i: int) -> str:
        bits = []
        for j in range(max(0, i - 2), min(len(self._cues), i + 3)):
            bits.append(self._cues[j].text)
            if j in self.results:
                bits.append(self.results[j])
        names = getattr(self.o, "character_names", "") or ""
        bits.append(names)
        return "\n".join(bits)

    def _sanity_problems(self, i: int) -> List[str]:
        return find_sanity_problems(self._cues[i].text, self.results.get(i, ""), self._context_blob(i))

    def _sanity_request(self, group: List[int]) -> Dict[int, str]:
        payload = self._base_payload(group)
        payload["revise"] = {
            str(i + 1): {"src": self._cues[i].text, "draft": self.results[i],
                         "problem": "; ".join(self._problems.get(i) or ["rewrite as a clean translation"])}
            for i in group}
        text = self._call(self._system_prompt(SANITY_PROMPT), payload)
        return self._extract(recover_reply_keys(parse_json_object(text), group), group)

    def _sanity_check(self) -> None:
        """Flag garbled words, unsupported filler, bad grammar and title slips.

        Each flagged cue is retried alone, with neighbouring cues as context.
        A retry is kept only if it reduces the problems. Remaining problems are
        repaired locally when a safe fix exists, then logged as warnings.
        """
        flagged = []
        self._problems = getattr(self, "_problems", {})
        for i in sorted(self.results):
            if i in self.failed:
                continue
            probs = self._sanity_problems(i)
            if probs:
                self._problems[i] = probs
                flagged.append(i)
        if not flagged:
            return
        self.log(f"Sanity check: {len(flagged)} cue(s) look garbled, ungrammatical, or unfaithful; retrying each one...")
        for i in flagged:
            self._check_cancel()
            before = self.results[i]
            before_n = len(self._sanity_problems(i))
            try:
                self._fill_group([i], self._sanity_request)
            except (FatalError, RetryableError) as e:
                self.results[i] = before
                self.log(f"Sanity retry failed ({e}); keeping the earlier translation.")
                continue
            new = self.results.get(i, "")
            if not new.strip():
                self.results[i] = before
                continue
            after_n = len(find_sanity_problems(self._cues[i].text, new, self._context_blob(i)))
            if after_n > before_n or _quality_score(self._cues[i].text, new) > _quality_score(self._cues[i].text, before):
                self.results[i] = before
        for i in flagged:
            probs = self._sanity_problems(i)
            if not probs:
                continue
            fixed = local_sanity_fix(self._cues[i].text, self.results[i])
            if fixed and fixed != self.results[i]:
                if len(find_sanity_problems(self._cues[i].text, fixed, self._context_blob(i))) < len(probs):
                    self.results[i] = fixed
                    probs = self._sanity_problems(i)
            if probs:
                msg = (f"cue {self._cues[i].number} still fails the English sanity check: "
                       + "; ".join(probs))
                self.warnings.append(msg)
                self._warn("" + msg)

    def _dropped_names(self, old: str, new: str) -> bool:
        """True when shortening lost a capitalized name that was in the draft."""
        names = set(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", old or ""))
        skip = {"I", "The", "A", "An", "And", "But", "Or", "So", "We", "You", "It", "This", "That", "They", "He", "She", "In", "On", "To", "For", "Of", "If", "As", "At", "By", "From", "With", "Please", "Let", "Now", "Then", "Also", "Here", "There", "What", "When", "Why", "How", "Who"}
        for name in names:
            if name in skip or name.split()[0] in skip and " " not in name:
                continue
            if name not in (new or ""):
                return True
        return False

    def _apply_glossary_fixes(self) -> None:
        """Deterministic fixes for known Chinese ASR mix-ups left in the English."""
        for i, text in list(self.results.items()):
            src = self._cues[i].text
            fixed = text
            if re.search(r"零动|灵动|灵洞", src) and re.search(r"\bLingdong\b", fixed):
                fixed = re.sub(r"\bLingdong's\b", "lively", fixed)
                fixed = re.sub(r"\bLingdong\b", "lively", fixed)
            if re.search(r"Knote|抠note|keynote", src, re.I) or re.search(r"\bKnote\b", fixed):
                if re.search(r"Knote|抠note", src, re.I):
                    fixed = re.sub(r"\bKnote\b", "keynote", fixed)
            if "$" in fixed:
                fixed = re.sub(r"\$([A-Za-z]+)", r"\1", fixed).replace("$", "")
                fixed = re.sub(r"[ \t]{2,}", " ", fixed)
            if fixed != text:
                self.results[i] = fixed

    def _translate_group(self, group: List[int]):
        self._fill_group(group, self._request)

    def _refine_group(self, group: List[int]):
        before = {i: self.results[i] for i in group}
        try:
            self._fill_group(group, self._refine_request)
        except (FatalError, RetryableError) as e:
            self.results.update(before)
            self.log(f"Cleanup pass failed ({e}); keeping the first-pass translation.")
            return
        # If refine dropped a cue, restore the draft; if accepted junk-stripped, already in results.
        for i in group:
            if i not in self.results or not self.results[i].strip():
                self.results[i] = before[i]
        worse = []
        for i in group:
            src_i = self._cues[i].text
            after_i = self.results.get(i, "")
            before_i = before.get(i, "")
            ctx_i = self._context_blob(i)
            before_bad = _quality_score(src_i, before_i) + len(find_sanity_problems(src_i, before_i, ctx_i))
            after_bad = _quality_score(src_i, after_i) + len(find_sanity_problems(src_i, after_i, ctx_i))
            if after_bad > before_bad:
                self.results[i] = before[i]
                worse.append(self._cues[i].number)
        if worse:
            self.log("Second pass made cue(s) " + ", ".join(worse)
                     + " worse (model commentary or garbled filler); kept the first-pass translation.")

    def _sleep_cancellable(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            self._check_cancel()
            self.sleep(min(0.5, max(0.0, end - time.time())))




def translate_file(src: str, lang: str, out: str, provider, options: Options,
                   log=None, progress=None, cancel=None, sleep=time.sleep,
                   status=None) -> dict:
    """High-level: read, translate, write. Returns a summary dict. Raises SrtError/FatalError/Cancelled."""
    from .srtfile import read_srt_file, SrtError
    log = log or (lambda m: None)
    status = status or (lambda info: None)
    cues, warns, enc, newline = read_srt_file(src)
    log(f"Read {len(cues)} cues (encoding: {enc}).")
    for w in warns:
        log("Warning: " + w)
    if os.path.abspath(out) == os.path.abspath(src):
        raise SrtError("The output file is the same as the source file. Choose a different output path.")
    status({
        "phase": "loading",
        "message": "Loading translation model…",
        "done": 0,
        "total": 0,
        "cues_done": 0,
        "cues_total": len(cues),
        "words_so_far": 0,
    })
    if hasattr(provider, "prepare"):
        provider.cancel = cancel
        provider.prepare(log)
    tr = Translator(provider, options, log, progress, cancel, sleep, status=status)
    ckpt = out + ".progress.json"
    try:
        tr.run(cues, lang, ckpt)
    except (Cancelled, FatalError, ProviderError):
        tr._save_checkpoint()
        part = tr.partial_cues()
        if part:
            ppath = os.path.splitext(out)[0] + ".partial.srt"
            try:
                with open(ppath, "w", encoding="utf-8", newline="") as f:
                    f.write(write_srt(part, newline))
                log(f"Partial result ({len(part)} cues) saved to {ppath}. Run again to resume.")
            except OSError:
                pass
        raise
    final = tr.build_cues()
    try:
        with open(out, "w", encoding="utf-8", newline="") as f:
            f.write(write_srt(final, newline))
    except OSError as e:
        raise SrtError(f"Cannot write output file: {e}")
    tr.finish_checkpoint()
    ppath = os.path.splitext(out)[0] + ".partial.srt"
    if os.path.exists(ppath):
        try:
            os.remove(ppath)
        except OSError:
            pass
    return {"cues": len(cues), "translated": len(tr.results) - len(tr.failed), "failed": len(tr.failed),
            "requests": tr.requests, "tokens_in": tr.tokens_in, "tokens_out": tr.tokens_out,
            "warnings": list(warns) + list(getattr(tr, "warnings", [])), "output": out}


_SPLIT_CONJ = frozenset((
    "and", "but", "or", "so", "because", "while", "when", "where", "which",
    "that", "who", "as", "with", "for", "from", "into", "onto", "to", "by",
    "at", "in", "on", "of", "however", "though", "although", "yet", "nor",
))
_SENT_END_RE = re.compile(r"""[.!?\u2026]["'\u201d\u2019)\]]*$""")
_CLAUSE_END_RE = re.compile(r"""[,;:\u2014\u2013]["'\u201d\u2019)\]]*$""")


def _break_oversized_tokens(flat: str, max_chars: int) -> str:
    """Ensure no single whitespace-delimited token exceeds max_chars."""
    toks = _tokens(flat)
    out: List[str] = []
    for t in toks:
        if vlen(t) <= max_chars:
            out.append(t)
        else:
            rest = t
            while vlen(rest) > max_chars:
                out.append(rest[:max_chars])
                rest = rest[max_chars:]
            if rest:
                out.append(rest)
    return " ".join(out)


def _split_once(flat: str, max_chars: int) -> Tuple[str, str]:
    """Split flat into two non-empty parts, preferring sentence then clause boundaries."""
    toks = _tokens(flat)
    if len(toks) < 2:
        half = max(1, len(flat) // 2)
        return flat[:half].strip(), flat[half:].strip()
    total_len = max(1, vlen(flat))
    best = None
    best_score = None
    for k in range(1, len(toks)):
        left = " ".join(toks[:k])
        right = " ".join(toks[k:])
        ll, rl = vlen(left), vlen(right)
        frac = ll / total_len
        both_fit = fits_two_lines(left, max_chars) and fits_two_lines(right, max_chars)
        in_band = 0.20 <= frac <= 0.80
        first_right = re.sub(r"^[^A-Za-z]+", "", toks[k]).lower()
        if _SENT_END_RE.search(left):
            tier = 0
        elif _CLAUSE_END_RE.search(left) or toks[k].startswith(("—", "--")):
            tier = 1
        elif first_right in _SPLIT_CONJ:
            tier = 2
        else:
            tier = 3
        score = (
            0 if both_fit else 1,
            0 if in_band else 1,
            tier if in_band else 3,
            abs(ll - rl),
        )
        if best_score is None or score < best_score:
            best = (left, right)
            best_score = score
    return best


def _split_text_for_cues(flat: str, max_chars: int, force_split: bool = False) -> List[str]:
    """Split flat into sequential cue texts, each guaranteed to fit <= 2 lines of <= max_chars."""
    safe = _break_oversized_tokens(flat, max_chars)
    if not force_split and fits_two_lines(safe, max_chars):
        return [safe]
    left, right = _split_once(safe, max_chars)
    chunks: List[str] = []
    for part in (left, right):
        if not part:
            continue
        if fits_two_lines(part, max_chars):
            chunks.append(part)
        else:
            chunks.extend(_split_text_for_cues(part, max_chars, force_split=True))
    return chunks or [safe]


def _divide_timing(start_ms: int, end_ms: int, weights: List[int], min_ms: int = 1000) -> List[Tuple[int, int]]:
    """Divide [start_ms, end_ms] across len(weights) cues proportionally to character count.

    Enforces at least min_ms per cue whenever total duration >= n * min_ms."""
    n = len(weights)
    if n <= 1:
        return [(start_ms, end_ms)]
    dur = max(0, end_ms - start_ms)
    if dur == 0:
        return [(start_ms, end_ms)] * n
    w = [max(1, int(x)) for x in weights]
    total_w = sum(w)
    if dur >= n * min_ms:
        extra = dur - n * min_ms
        durs = [min_ms + int(round(extra * wi / total_w)) for wi in w]
    else:
        durs = [max(1, int(round(dur * wi / total_w))) if dur >= n else 0 for wi in w]
    spans: List[Tuple[int, int]] = []
    t = start_ms
    for j in range(n):
        if j == n - 1:
            stop = end_ms
        else:
            stop = min(end_ms, t + durs[j])
            rem = n - 1 - j
            if dur >= n * min_ms:
                stop = min(stop, end_ms - rem * min_ms)
                stop = max(stop, t + min_ms)
            elif dur >= n:
                stop = min(stop, end_ms - rem)
                stop = max(stop, t + 1)
        spans.append((t, stop))
        t = stop
    return spans


def _flat(text: str) -> str:
    return " ".join((text or "").split())


def _is_tiny_fragment(text: str) -> bool:
    flat = _flat(text)
    words = flat.split()
    return vlen(flat) <= 18 or len(words) <= 2


def _merge_tiny_chunks(chunks: List[str], max_chars: int) -> List[str]:
    """Merge a tiny fragment back into a neighbour when the result still fits 2 lines."""
    chunks = [c for c in chunks if c]
    changed = True
    while changed and len(chunks) > 1:
        changed = False
        for i, ch in enumerate(chunks):
            if not _is_tiny_fragment(ch):
                continue
            order = []
            if i > 0:
                order.append(i - 1)
            if i + 1 < len(chunks):
                order.append(i + 1)
            for j in order:
                a, b = (j, i) if j < i else (i, j)
                merged = (_flat(chunks[a]) + " " + _flat(chunks[b])).strip()
                if fits_two_lines(merged, max_chars):
                    chunks[a:b + 1] = [merged]
                    changed = True
                    break
            if changed:
                break
    return chunks


def _cps(text: str, start_ms: int, end_ms: int) -> float:
    dur = max(1, end_ms - start_ms) / 1000.0
    return vlen(_flat(text)) / dur


def _rebalance_spans(chunks: List[str], spans: List[Tuple[int, int]],
                     start_ms: int, end_ms: int, min_ms: int) -> List[Tuple[int, int]]:
    """Keep proportional timing, but do not let the 1-second floor make one part
    much faster to read than the unsplit cue."""
    dur = max(0, end_ms - start_ms)
    if dur <= 0 or len(chunks) <= 1:
        return spans
    orig = vlen(" ".join(_flat(c) for c in chunks)) / (dur / 1000.0)

    def worst(ss):
        return max(_cps(ch, s, e) for ch, (s, e) in zip(chunks, ss))

    if worst(spans) > orig * 1.45 and worst(spans) > orig + 4:
        relaxed = _divide_timing(start_ms, end_ms, [vlen(_flat(ch)) for ch in chunks], min_ms=1)
        if worst(relaxed) < worst(spans):
            return relaxed
    return spans


def split_long_cues(cues: List[Cue], max_chars: int = 42, max_cps: float = 20.0,
                    min_ms: int = 1000) -> List[Cue]:
    """Split a cue only when its text cannot fit in 2 lines of max_chars.

    Reading speed (max_cps) is not a reason to split. A cue that fits stays one
    cue, even if it is fast to read. When a split is needed, prefer sentence and
    clause boundaries, merge tiny fragments back when they fit, divide time in
    proportion to character count, and avoid making a part much faster than the
    original cue. Unsplit cues keep their timestamps. Cues are renumbered.
    """
    del max_cps  # kept for call compatibility; never used as a split trigger
    out: List[Cue] = []
    for c in cues:
        flat = _flat(c.text)
        if not flat:
            out.append(Cue(c.number, c.timing, c.text, c.start_ms, c.end_ms, c.repaired))
            continue
        if fits_two_lines(c.text, max_chars):
            laid = c.text if is_cjk_text(c.text) else reflow_two_lines(c.text, max_chars)
            out.append(Cue(c.number, c.timing, laid, c.start_ms, c.end_ms, c.repaired))
            continue
        chunks = _split_text_for_cues(flat, max_chars, force_split=False)
        chunks = _merge_tiny_chunks(chunks, max_chars)
        if len(chunks) <= 1:
            laid = reflow_two_lines(chunks[0] if chunks else flat, max_chars)
            out.append(Cue(c.number, c.timing, laid, c.start_ms, c.end_ms, c.repaired))
            continue
        spans = _divide_timing(c.start_ms, c.end_ms, [vlen(ch) for ch in chunks], min_ms=min_ms)
        spans = _rebalance_spans(chunks, spans, c.start_ms, c.end_ms, min_ms)
        for ch, (s_ms, e_ms) in zip(chunks, spans):
            out.append(Cue("0", timing_line(s_ms, e_ms), reflow_two_lines(ch, max_chars), s_ms, e_ms, True))
    for i, c in enumerate(out, 1):
        c.number = str(i)
    return out
