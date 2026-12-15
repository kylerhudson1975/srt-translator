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
from typing import Callable, Dict, List, Optional

from .prompts import LANG_NAMES, RECHECK_PROMPT, REFINE_PROMPT, SYSTEM_PROMPT, names_clause
from .providers import BatchTimeout, FatalError, ProviderError, RetryableError, batch_timeout_seconds, infer_cue_count, num_predict_for
from .srtfile import TAG_RE, Cue, reflow, write_srt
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
        finished = done0
        self._checked = set()
        if done0:
            self._output_check([i for i in todo if i in self.results and i not in self.failed])
        for k in range(0, len(pending), bs):
            self._check_cancel()
            group = pending[k:k + bs]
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
        return self.results

    def build_cues(self) -> List[Cue]:
        """Final cues: original numbers and timing, translated + reflowed text."""
        out = []
        for i, c in enumerate(self._cues):
            if i in self.results:
                text = reflow(self.results[i], self.o.max_chars)
            else:
                text = c.text
            out.append(Cue(c.number, c.timing, text, c.start_ms, c.end_ms, c.repaired))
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
        nxt = []
        i = last + 1
        while i < len(self._cues) and len(nxt) < self.o.lookahead_cues:
            if has_speech(self._cues[i].text):
                nxt.append(self._cues[i].text)
            i += 1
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
        extra = names_clause(self._character_names())
        return base + extra if extra else base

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

    def _request(self, group: List[int]) -> Dict[int, str]:
        payload = self._base_payload(group)
        payload["translate"] = {str(i + 1): self._cues[i].text for i in group}
        text = self._call(self._system_prompt(SYSTEM_PROMPT), payload)
        return self._extract(parse_json_object(text), group)

    def _refine_request(self, group: List[int]) -> Dict[int, str]:
        payload = self._base_payload(group)
        payload["revise"] = {str(i + 1): {"src": self._cues[i].text, "draft": self.results[i]}
                             for i in group}
        text = self._call(self._system_prompt(REFINE_PROMPT), payload)
        return self._extract(parse_json_object(text), group)

    def _recheck_request(self, group: List[int]) -> Dict[int, str]:
        """Re-ask the model for cues the output check flagged (with the problem spelled out)."""
        payload = self._base_payload(group)
        payload["revise"] = {
            str(i + 1): {"src": self._cues[i].text, "draft": self.results[i],
                         "problem": "; ".join(self._problems.get(i) or ["fix the draft"])}
            for i in group}
        text = self._call(self._system_prompt(RECHECK_PROMPT), payload)
        return self._extract(parse_json_object(text), group)

    def _output_check(self, indexes: List[int]) -> None:
        """Scan finished cues for bracketed/slashed alternatives and run-together words.

        Flagged cues are re-asked ONCE (with neighbouring cues as context). Anything still
        flagged afterwards is cleaned up in code, keeping the text. Cues whose source text
        itself has brackets or slashes are never flagged for those."""
        idx = [i for i in indexes if i not in self._checked and i in self.results]
        self._checked.update(idx)
        self._problems: Dict[int, List[str]] = {}
        for i in idx:
            probs = find_output_problems(self._cues[i].text, self.results[i])
            if probs:
                self._problems[i] = probs
        if not self._problems:
            return
        flagged = sorted(self._problems)
        self.log(f"Output check: {len(flagged)} cue(s) have brackets, alternatives or run-together words; "
                 "asking the model to fix just those...")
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
        cleaned = 0
        for i in flagged:
            if find_output_problems(self._cues[i].text, self.results[i]):
                fixed = clean_output_text(self._cues[i].text, self.results[i])
                if fixed != self.results[i]:
                    self.results[i] = fixed
                    cleaned += 1
        if cleaned:
            self.log(f"WARNING: the model still left brackets/alternatives/run-together words in "
                     f"{cleaned} cue(s); cleaned them up locally.")

    def _fill_group(self, group: List[int], requester) -> None:
        """Translate or refine `group` in place, with retries, junk checks and splits."""
        pending = list(group)
        net_fail = 0
        attempt = 0
        last_junked: Dict[int, str] = {}
        while pending and attempt < self.o.max_attempts:
            self._check_cancel()
            try:
                clean, junked = requester(pending)
                net_fail = 0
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
                self.log(f"Retrying the leftover cue ({attempt}/{self.o.max_attempts})...")
                continue
            except ValueError as e:      # bad JSON from the model
                attempt += 1
                self.log(f"Unusable reply ({e}); retrying ({attempt}/{self.o.max_attempts})...")
                continue
            self.results.update(clean)
            last_junked.update(junked)
            pending = [i for i in pending if i not in clean]
            if not pending:
                return
            attempt += 1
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
            self.log(f"WARNING: stripped leftover non-Latin characters from {len(stripped)} cue(s).")
        pending = still
        if not pending:
            return
        if len(pending) > 1:
            mid = len(pending) // 2
            self.log(f"Splitting {len(pending)} stubborn cues into smaller batches...")
            self._fill_group(pending[:mid], requester)
            self._fill_group(pending[mid:], requester)
            return
        i = pending[0]
        if requester in (self._refine_request, self._recheck_request):
            self.log(f"Note: cleanup left cue {self._cues[i].number} unchanged.")
            return
        self.results[i] = self._cues[i].text
        self.failed.append(i)
        self.log(f"WARNING: cue {self._cues[i].number} could not be translated; the original text was kept.")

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
            "warnings": warns, "output": out}
