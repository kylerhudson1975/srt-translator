"""Plain-English live status for a long translation or transcription job."""
from __future__ import annotations

from typing import Optional

# ASCII heartbeat so it animates even on fonts that lack fancy symbols.
HEARTBEAT = ("•", "••", "•••", "••••", "•••••", "••••", "•••", "••")


def format_elapsed(seconds: float) -> str:
    """Clock like 0:07, 12:05, or 1:03:22."""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


def format_eta(seconds: Optional[float]) -> Optional[str]:
    """A short 'about N minutes left' phrase, or None if we cannot estimate yet."""
    if seconds is None:
        return None
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return None
    if s < 0:
        return None
    s = int(round(s))
    if s < 45:
        return "less than a minute left"
    if s < 90:
        return "about 1 minute left"
    minutes = int(round(s / 60.0))
    if minutes < 60:
        return f"about {minutes} minutes left"
    hours, minutes = divmod(minutes, 60)
    hword = "hour" if hours == 1 else "hours"
    if minutes < 8:
        return f"about {hours} {hword} left"
    if minutes > 50:
        hours += 1
        hword = "hour" if hours == 1 else "hours"
        return f"about {hours} {hword} left"
    return f"about {hours} {hword} {minutes} minutes left"


def words_in(text: str) -> int:
    return len((text or "").split())


def build_status_text(job: dict, elapsed: float, tick: int = 0) -> str:
    """Two-line status: what is happening now, then time / last batch / ETA."""
    beat = HEARTBEAT[int(tick) % len(HEARTBEAT)]
    msg = (job.get("message") or "Working…").strip()
    words = job.get("words_so_far") or 0
    phase = job.get("phase") or ""
    if words and phase in {"translate", "refine", "writing"}:
        wlabel = "word" if words == 1 else "words"
        line1 = f"{msg}  The model is writing… about {words} {wlabel} so far.  {beat}"
    else:
        line1 = f"{msg}  {beat}"

    parts = [f"Running for {format_elapsed(elapsed)}"]
    batch = job.get("batch_seconds")
    if batch:
        parts.append(f"Last batch {format_elapsed(batch)}")
    eta = format_eta(job.get("eta_seconds"))
    if eta:
        parts.append(eta)
    return line1 + "\n" + "  •  ".join(parts)
