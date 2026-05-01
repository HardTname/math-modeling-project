"""Small terminal progress helper for long-running CLI stages."""

from __future__ import annotations

import sys
import time


class ProgressBar:
    """Dependency-free progress bar for command-line runs."""

    def __init__(self, total: int, label: str, enabled: bool = True, width: int = 28) -> None:
        self.total = max(1, int(total))
        self.label = label
        self.enabled = bool(enabled)
        self.width = max(8, int(width))
        self.current = 0
        self.detail = ""
        self.started = time.perf_counter()
        self._last_len = 0
        if self.enabled:
            self.render()

    def update(self, current: int, detail: str = "") -> None:
        self.current = max(0, min(int(current), self.total))
        self.detail = detail
        self.render()

    def step(self, advance: int = 1, detail: str = "") -> None:
        self.update(self.current + int(advance), detail)

    def render(self) -> None:
        if not self.enabled:
            return
        ratio = min(1.0, max(0.0, self.current / self.total))
        filled = int(round(self.width * ratio))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.perf_counter() - self.started
        detail = f" | {self.detail}" if self.detail else ""
        line = f"[{self.label}] [{bar}] {self.current}/{self.total} {ratio * 100:5.1f}% {elapsed:6.1f}s{detail}"
        padding = " " * max(0, self._last_len - len(line))
        print("\r" + line + padding, end="", file=sys.stderr, flush=True)
        self._last_len = len(line)

    def close(self, detail: str = "done") -> None:
        if not self.enabled:
            return
        self.update(self.total, detail)
        print(file=sys.stderr, flush=True)

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        if exc_type is None:
            self.close()
        elif self.enabled:
            print(file=sys.stderr, flush=True)
