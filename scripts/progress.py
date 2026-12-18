"""Lightweight stderr progress bar with TTY and piped-log support (stdlib only)."""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections.abc import Callable
from typing import TextIO


def format_elapsed(seconds: float) -> str:
    """Format an elapsed duration concisely: 12s, 1m05s, or 1h02m."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, mins = divmod(minutes, 60)
    return f"{hours}h{mins:02d}m"


def _fit_tty_line(label: str, bar: str, stats: str, suffix: str, max_cols: int) -> str:
    """Fit a TTY progress line within `max_cols`, trimming detail and label before dropping the bar."""
    full = f"{label}: [{bar}] {stats}{suffix}"
    if len(full) <= max_cols:
        return full
    base = f"{label}: [{bar}] {stats}"
    if suffix:
        if len(base) + 7 <= max_cols:
            return base + suffix[: max_cols - len(base) - 3] + "..."
        if len(base) <= max_cols:
            return base
    tail = f": [{bar}] {stats}"
    avail = max_cols - len(tail)
    if avail >= min(len(label), 8):
        short = label if len(label) <= avail else (label[: avail - 3] + "..." if avail > 3 else label[:avail])
        return f"{short}{tail}"
    short_tail = f": {stats}"
    avail = max_cols - len(short_tail)
    if avail >= 4:
        short = label if len(label) <= avail else label[: avail - 3] + "..."
        return f"{short}{short_tail}"
    return stats if len(stats) <= max_cols else stats[:max_cols]


class ProgressBar:
    """Render a progress bar to stderr (in-place on a TTY, periodic lines when piped)."""

    def __init__(
        self,
        label: str,
        total: int,
        *,
        stream: TextIO | None = None,
        enabled: bool = True,
        width: int = 24,
        min_interval: float = 0.1,
        non_tty_step_pct: int = 25,
        non_tty_interval: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        max_width: int | None = None,
    ) -> None:
        self.label = label
        self.total = max(0, int(total))
        self.enabled = bool(enabled and self.total > 0)
        self._stream = stream if stream is not None else sys.stderr
        self._width = max(4, int(width))
        self._min_interval = max(0.0, float(min_interval))
        self._non_tty_step_pct = max(1, int(non_tty_step_pct))
        self._non_tty_interval = max(0.0, float(non_tty_interval))
        self._clock = clock
        self._max_width = max(1, int(max_width)) if max_width is not None else None
        try:
            self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        except Exception:  # e.g. ValueError on a closed stream
            self._is_tty = False
        self._start = self._clock()
        self._last_print = self._start
        self._last_len = 0
        self._printed = False
        self._finished_line = False
        self._closed = False
        self._next_pct = self._non_tty_step_pct

    def _write(self, text: str) -> None:
        """Write and flush. If the stream fails (a closed pipe, a closed file), stop drawing.

        A progress display must never fail the work it reports on: an error raised from
        here inside the scrubber would read as a Rampart failure and turn off name scrubbing.
        """
        try:
            self._stream.write(text)
            self._stream.flush()
        except Exception:
            self.enabled = False
            self._closed = True

    def _terminal_columns(self) -> int:
        if self._max_width is not None:
            return self._max_width
        try:
            return os.get_terminal_size(self._stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            return shutil.get_terminal_size((80, 24)).columns

    def update(self, done: int, *, detail: str = "") -> None:
        if not self.enabled or self._closed:
            return
        done = max(0, min(int(done), self.total))
        now = self._clock()
        pct = (done * 100) // self.total
        elapsed = format_elapsed(now - self._start)
        suffix = f" | {detail}" if detail else ""

        if self._is_tty:
            if self._printed and done < self.total and (now - self._last_print) < self._min_interval:
                return
            filled = (done * self._width) // self.total
            bar = "#" * filled + "-" * (self._width - filled)
            stats = f"{done}/{self.total} ({pct}%) {elapsed}"
            max_cols = max(1, self._terminal_columns() - 1)
            line = _fit_tty_line(self.label, bar, stats, suffix, max_cols)
            pad = " " * max(0, min(self._last_len, max_cols) - len(line))
            self._write(f"\r{line}{pad}")
            self._last_len = len(line)
            self._last_print = now
            self._printed = True
            return

        # Piped / non-TTY output: emit clean newline-terminated checkpoints, never \r.
        is_final = done >= self.total
        if is_final and self._finished_line:
            return
        hit_pct = done > 0 and pct >= self._next_pct
        hit_time = (now - self._last_print) >= self._non_tty_interval and done > 0
        if not (is_final or hit_pct or hit_time):
            return
        while self._next_pct <= pct:
            self._next_pct += self._non_tty_step_pct
        line = f"{self.label}: {done}/{self.total} ({pct}%) {elapsed}{suffix}\n"
        self._write(line)
        self._last_print = now
        self._printed = True
        if is_final:
            self._finished_line = True

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._printed and self._is_tty:
            self._write("\n")

    def __enter__(self) -> ProgressBar:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.finish()
