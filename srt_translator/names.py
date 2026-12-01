"""Character-name helpers: parse, remember per film, and fix near-miss spellings."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import config_dir

_GENERIC_FOLDERS = {
    "subs", "subtitles", "subtitle", "sub", "srt", "ss", "forced",
    "english", "french", "italian", "german", "streams", "video", "videos",
}

# Word plus an optional English possessive. Includes accented Latin letters.
_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’]s)?")


def parse_character_names(text: str) -> List[str]:
    """Split a comma-separated names field into clean name strings."""
    names: List[str] = []
    seen = set()
    for part in (text or "").split(","):
        name = " ".join(part.split())
        if not name:
            continue
        key = fold_name(name)
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    return names


def fold_name(text: str) -> str:
    """Case- and accent-insensitive form for comparison."""
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.casefold().replace("’", "'")


def _split_possessive(token: str) -> Tuple[str, str]:
    if token.endswith("'s") or token.endswith("’s"):
        return token[:-2], token[-2:]
    return token, ""


def _looks_like_name(token: str) -> bool:
    core, _ = _split_possessive(token)
    if not core or not core[0].isalpha():
        return False
    return core[0].isupper() or core.isupper()


def _ending_close(a: str, b: str, k: int = 4) -> bool:
    """True if the endings are the same or a close variant (iana / anna)."""
    if len(a) < 2 or len(b) < 2:
        return a == b
    if a[-2:] != b[-2:]:
        return False
    if len(a) < k or len(b) < k:
        return a[-2:] == b[-2:]
    a, b = a[-k:], b[-k:]
    if a == b:
        return True
    return sum(x != y for x, y in zip(a, b)) <= 2


def _is_prefix_or_suffix(a: str, b: str) -> bool:
    """True if one folded string is a prefix or suffix of the other (len >= 4)."""
    if a == b:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 4:
        return False
    return long_.startswith(short) or long_.endswith(short)


def _canonical_for_token(token: str, names: Sequence[str]) -> Optional[str]:
    """Return the provided name this token should become, or None."""
    core, poss = _split_possessive(token)
    folded = fold_name(core)
    if not folded:
        return None
    for name in names:
        if fold_name(name) == folded:
            return _render_name(name, token, poss)
        # Last word of a multi-word name ("Orloff" in "Dr. Orloff").
        parts = name.split()
        if len(parts) >= 2 and fold_name(parts[-1].rstrip(".")) == folded:
            return _render_name(parts[-1].rstrip("."), token, poss)
    return None


def _render_name(canonical: str, original_token: str, poss: str) -> str:
    core, _ = _split_possessive(original_token)
    if core.isupper() and len(core) > 1:
        out = canonical.upper()
    else:
        out = canonical
    if poss:
        # Keep a straight apostrophe in possessives, matching subtitle style.
        out = out + "'s"
    return out


def is_near_miss(token: str, name: str) -> bool:
    """Shape test for a conservative near-miss (does not apply frequency)."""
    if not _looks_like_name(token):
        return False
    core, _ = _split_possessive(token)
    # Compare against the last word of multi-word names.
    target = name.split()[-1].rstrip(".") if " " in name.strip() else name
    t, n = fold_name(core), fold_name(target)
    if not t or not n or t == n:
        return False
    if len(t) < 5 or len(n) < 5:
        return False
    if _is_prefix_or_suffix(t, n):
        return False
    if abs(len(t) - len(n)) > 2:
        return False
    return _ending_close(t, n)


def _rewrite(text: str, mapping: Dict[str, str], names: Sequence[str]) -> str:
    """Replace tokens (and exact multi-word names) using folded-core mapping."""

    def sub_token(m: re.Match) -> str:
        token = m.group(0)
        core, poss = _split_possessive(token)
        folded = fold_name(core)
        if folded in mapping:
            return _render_name(mapping[folded], token, poss)
        exact = _canonical_for_token(token, names)
        return exact if exact is not None else token

    out = text
    # Multi-word exact matches first (e.g. "Dr. Orloff"), longest first.
    multi = sorted((n for n in names if " " in n), key=len, reverse=True)
    for name in multi:
        pattern = re.compile(re.escape(name), re.I)
        out = pattern.sub(name, out)
    return _TOKEN_RE.sub(sub_token, out)


def correct_character_names(text: str, names: Sequence[str],
                            counts: Optional[Dict[str, int]] = None) -> str:
    """Canonicalize exact name spellings; apply near-misses only with counts."""
    names = [n for n in names if n]
    if not text or not names:
        return text
    mapping: Dict[str, str] = {}
    if counts:
        mapping.update(_near_miss_mapping(names, counts))
    return _rewrite(text, mapping, names)


def _token_cores(text: str) -> Iterable[str]:
    for m in _TOKEN_RE.finditer(text or ""):
        core, _ = _split_possessive(m.group(0))
        yield core


def collect_counts(texts: Iterable[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for text in texts:
        for core in _token_cores(text):
            key = fold_name(core)
            if key:
                counts[key] = counts.get(key, 0) + 1
    return counts


def _near_miss_mapping(names: Sequence[str], counts: Dict[str, int]) -> Dict[str, str]:
    """folded candidate core -> canonical name, when frequency supports it."""
    name_keys = {fold_name(n): n for n in names}
    for n in names:
        parts = n.split()
        if len(parts) >= 2:
            last = parts[-1].rstrip(".")
            if fold_name(last) not in name_keys:
                name_keys[fold_name(last)] = last

    mapping: Dict[str, str] = {}
    for folded, count in counts.items():
        if folded in name_keys:
            continue
        # Rebuild a dummy capitalized token for the shape test.
        token = folded[:1].upper() + folded[1:]
        for name in names:
            if not is_near_miss(token, name):
                continue
            target = name.split()[-1].rstrip(".") if " " in name.strip() else name
            canon_key = fold_name(target)
            canon_count = counts.get(canon_key, 0)
            # Conservative: the real name should already appear more often
            # than this rare lookalike, and at least twice in the film.
            if canon_count >= 2 and count <= 2 and count < canon_count:
                mapping[folded] = target
            break
    return mapping


def correct_translations(results: Dict[int, str], names: Sequence[str]
                         ) -> Tuple[Dict[int, str], List[Tuple[str, str]]]:
    """Apply exact + frequency-aware near-miss fixes across a film's cues."""
    names = [n for n in names if n]
    if not names or not results:
        return dict(results), []
    counts = collect_counts(results.values())
    mapping = _near_miss_mapping(names, counts)
    replacements: List[Tuple[str, str]] = []
    seen = set()
    out: Dict[int, str] = {}
    for i, text in results.items():
        new = _rewrite(text, mapping, names)
        if new != text:
            # Record which near-miss pairs actually changed.
            for old_f, canon in mapping.items():
                pair = (old_f, fold_name(canon))
                if pair not in seen and fold_name(old_f) in fold_name(text).replace("’", "'"):
                    # Show a readable example from the original token case.
                    shown_old = old_f[:1].upper() + old_f[1:]
                    replacements.append((shown_old, canon))
                    seen.add(pair)
        out[i] = new
    return out, replacements


def film_folder_key(src: str) -> str:
    """Stable key for the film folder that contains this SRT or video."""
    path = os.path.abspath(src or "")
    folder = os.path.dirname(path)
    while folder:
        base = os.path.basename(folder)
        if base.lower() not in _GENERIC_FOLDERS:
            break
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return os.path.normcase(folder)


def names_store_path() -> str:
    return os.path.join(config_dir(), "character-names.json")


def load_names_for(src: str) -> str:
    key = film_folder_key(src)
    if not key:
        return ""
    try:
        with open(names_store_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            val = data.get(key, "")
            return val if isinstance(val, str) else ""
    except (OSError, ValueError):
        pass
    return ""


def save_names_for(src: str, names: str) -> None:
    key = film_folder_key(src)
    if not key:
        return
    path = names_store_path()
    data: dict = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError):
        data = {}
    names = (names or "").strip()
    if names:
        data[key] = names
    else:
        data.pop(key, None)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
