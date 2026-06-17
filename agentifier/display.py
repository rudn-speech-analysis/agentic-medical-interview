"""Terminal presentation: colors and a typing/streaming animation.

The animation is a synthetic per-character delay layered on top of whatever
text arrives (either a finished string via `type_out`, or live streamed chunks
via `stream_printer`).  Tune or disable it with TYPE_DELAY in config.env
(seconds per character; 0 = instant).
"""

from __future__ import annotations

import os
import sys
import time

# ANSI escapes (single source of truth for the app).
DIM = "\033[2m"
RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"


def _default_delay() -> float:
    try:
        return float(os.environ.get("TYPE_DELAY", "0.012"))
    except ValueError:
        return 0.012


def label(color: str, who: str) -> str:
    return f"{BOLD}{color}{who}:{RESET} "


def aside(who: str, text: str) -> None:
    """Print an agent's out-of-character commentary, dimmed, for the observer."""
    text = text.strip()
    if not text:
        return
    for i, line in enumerate(text.split("\n")):
        prefix = f"{DIM}  💭 {who}: " if i == 0 else f"{DIM}     "
        print(f"{prefix}{line}{RESET}")


def _emit(text: str, delay: float) -> None:
    if delay <= 0:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(delay)


def type_out(text: str, delay: float | None = None, newline: bool = True) -> None:
    """Reveal a finished string character-by-character (synthetic streaming)."""
    _emit(text, _default_delay() if delay is None else delay)
    if newline:
        sys.stdout.write("\n")
        sys.stdout.flush()


def stream_printer(delay: float | None = None):
    """Return an on_chunk(str) callback that types live stream chunks out."""
    d = _default_delay() if delay is None else delay

    def on_chunk(chunk: str) -> None:
        _emit(chunk, d)

    return on_chunk
