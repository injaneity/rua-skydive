"""Low-overhead nanosecond profiler for non-inference RUA pipeline stages."""

from __future__ import annotations

import math
import statistics
import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter_ns


class PipelineProfiler:
    """Thread-safe span collector for isolating non-inference latency bottlenecks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: dict[str, list[int]] = defaultdict(list)

    def record_ns(self, stage: str, elapsed_ns: int) -> None:
        with self._lock:
            self._spans[stage].append(elapsed_ns)

    @contextmanager
    def span(self, stage: str) -> Iterator[None]:
        t0 = perf_counter_ns()
        try:
            yield
        finally:
            self.record_ns(stage, perf_counter_ns() - t0)

    def reset(self) -> None:
        with self._lock:
            self._spans.clear()

    def summary(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            snapshot = {k: list(v) for k, v in self._spans.items()}
        total_all_ns = sum(sum(samples) for samples in snapshot.values()) or 1
        out: dict[str, dict[str, float | int]] = {}
        for stage, samples in sorted(snapshot.items(), key=lambda kv: sum(kv[1]), reverse=True):
            ordered = sorted(samples)
            n = len(ordered)
            total_ns = sum(ordered)
            p95_idx = min(n - 1, max(0, math.ceil(n * 0.95) - 1))
            p99_idx = min(n - 1, max(0, math.ceil(n * 0.99) - 1))
            out[stage] = {
                "count": n,
                "total_ms": round(total_ns / 1_000_000, 3),
                "share_pct": round(100.0 * total_ns / total_all_ns, 2),
                "mean_us": round(statistics.fmean(ordered) / 1000.0, 3),
                "median_us": round(statistics.median(ordered) / 1000.0, 3),
                "p95_us": round(ordered[p95_idx] / 1000.0, 3),
                "p99_us": round(ordered[p99_idx] / 1000.0, 3),
                "max_us": round(ordered[-1] / 1000.0, 3),
            }
        return out


_ACTIVE_PROFILER: PipelineProfiler | None = None


def set_active_profiler(profiler: PipelineProfiler | None) -> None:
    global _ACTIVE_PROFILER
    _ACTIVE_PROFILER = profiler


def get_active_profiler() -> PipelineProfiler | None:
    return _ACTIVE_PROFILER


@contextmanager
def profile_stage(stage: str) -> Iterator[None]:
    profiler = _ACTIVE_PROFILER
    if profiler is None:
        yield
        return
    t0 = perf_counter_ns()
    try:
        yield
    finally:
        profiler.record_ns(stage, perf_counter_ns() - t0)
