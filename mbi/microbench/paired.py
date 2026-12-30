"""Synchronized latency samples for paired stock and fixed operations."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from statistics import median

_NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class PairedLatency:
    """Samples at the same index belong to the same pair."""

    stock_ms: tuple[float, ...]
    fixed_ms: tuple[float, ...]

    def per_call(self, calls: int) -> PairedLatency:
        """Amortize a timed group without dropping individual pairs."""
        return PairedLatency(
            tuple(ms / calls for ms in self.stock_ms),
            tuple(ms / calls for ms in self.fixed_ms),
        )

    @property
    def median_delta_ms(self) -> float:
        return median(f - s for s, f in zip(self.stock_ms, self.fixed_ms, strict=True))

    @property
    def median_ratio(self) -> float:
        return median(f / s for s, f in zip(self.stock_ms, self.fixed_ms, strict=True))


def measure_pair(
    prepare: Callable[[bool], AbstractContextManager[Callable[[], None]]],
    *,
    repeats: int,
    synchronize: Callable[[], None],
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> PairedLatency:
    """Warm each arm once, then alternate the leading arm on every measured pair.

    prepare(False) sets up stock and prepare(True) sets up the fixed operation.
    Only the call and its final synchronization are timed.
    """
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    for fixed in (False, True):
        with prepare(fixed) as run:
            synchronize()
            run()
            synchronize()

    stock_ms: list[float] = []
    fixed_ms: list[float] = []
    for pair in range(repeats):
        for fixed in (False, True) if pair % 2 == 0 else (True, False):
            with prepare(fixed) as run:
                synchronize()
                start = clock_ns()
                run()
                synchronize()
                elapsed = clock_ns() - start
            if elapsed <= 0:
                raise ValueError("measured duration must be positive")
            (fixed_ms if fixed else stock_ms).append(elapsed / _NS_PER_MS)

    return PairedLatency(tuple(stock_ms), tuple(fixed_ms))


def measure_group(
    stock: Sequence[Callable[[], object]],
    fixed: Sequence[Callable[[], object]],
    *,
    evaluate: Callable[[list[object]], None],
    synchronize: Callable[[], None],
    repeats: int,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> PairedLatency:
    """Submit all the layers of one shape together, then amortize the group latency."""
    if not stock or len(stock) != len(fixed):
        raise ValueError("each group must pair the same positive number of calls")

    def prepare(use_fixed: bool) -> nullcontext[Callable[[], None]]:
        calls = fixed if use_fixed else stock
        return nullcontext(lambda: evaluate([call() for call in calls]))

    samples = measure_pair(prepare, repeats=repeats, synchronize=synchronize, clock_ns=clock_ns)
    return samples.per_call(len(stock))
