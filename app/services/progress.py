from __future__ import annotations

import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, TypeVar

T = TypeVar("T")

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover - fallback for minimal installs
    _tqdm = None


class ProgressReporter:
    def __init__(self, *, enabled: bool = False, stream: Any | None = None, use_tqdm: bool = True) -> None:
        self.enabled = enabled
        self.stream = stream or sys.stderr
        self.use_tqdm = use_tqdm

    def line(self, message: str) -> None:
        if not self.enabled:
            return
        text = f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}"
        if _tqdm is not None:
            _tqdm.write(text, file=self.stream)
        else:
            print(text, file=self.stream, flush=True)

    def step(self, message: str) -> None:
        self.line(f"- {message}")

    def stage_start(self, index: int, total: int, stage_name: str) -> None:
        self.line(f"[{index}/{total}] Starting {stage_name}")

    def stage_done(self, index: int, total: int, stage_name: str, *, elapsed_seconds: float, warning_count: int) -> None:
        suffix = f", warnings={warning_count}" if warning_count else ""
        self.line(f"[{index}/{total}] Finished {stage_name} in {elapsed_seconds:.1f}s{suffix}")

    def stage_failed(self, index: int, total: int, stage_name: str, *, elapsed_seconds: float, error: str) -> None:
        self.line(f"[{index}/{total}] Failed {stage_name} after {elapsed_seconds:.1f}s: {error}")

    def iter(
        self,
        iterable: Iterable[T],
        *,
        desc: str,
        total: int | None = None,
        unit: str = "it",
        leave: bool = False,
    ) -> Iterable[T]:
        if not self.enabled or not self.use_tqdm or _tqdm is None:
            return iterable
        return _tqdm(iterable, desc=desc, total=total, unit=unit, leave=leave, dynamic_ncols=True, file=self.stream)


def elapsed_since(started_at: float) -> float:
    return max(time.perf_counter() - started_at, 0.0)


def progress_iter(
    progress: ProgressReporter | None,
    iterable: Iterable[T],
    *,
    desc: str,
    total: int | None = None,
    unit: str = "it",
    leave: bool = False,
) -> Iterable[T]:
    if progress is None:
        return iterable
    return progress.iter(iterable, desc=desc, total=total, unit=unit, leave=leave)
