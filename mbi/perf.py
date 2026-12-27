"""Measure paired stock and invariant batch calls on a prepared backend."""

from __future__ import annotations

import importlib
import importlib.util
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mbi import invariant
from mbi.backends.base import Backend, PreparesSweep
from mbi.batch import assemble_batch
from mbi.perf_stats import MIN_COMPARISON_REPEATS, PerfSummary, Slowdown, Trial, slowdown, summarize
from mbi.types import Completion, Prompt, Sampling


@runtime_checkable
class TimesFirstToken(Protocol):
    """Notify the caller when the first generated token in a batch reaches the host."""

    def generate_timed(
        self, prompts: list[str], *, sampling: Sampling, on_first_token: Callable[[], None]
    ) -> tuple[Completion, ...]: ...


@dataclass(frozen=True)
class PeakMemory:
    reset: Callable[[], None]
    read: Callable[[], int]


def mlx_peak_memory() -> PeakMemory | None:
    """Resolve process-local MLX allocator counters; older versions expose them on metal."""
    if importlib.util.find_spec("mlx") is None:
        return None
    mx = importlib.import_module("mlx.core")
    for api in (mx, getattr(mx, "metal", None)):
        reset = getattr(api, "reset_peak_memory", None)
        read = getattr(api, "get_peak_memory", None)
        if callable(reset) and callable(read):
            return PeakMemory(reset, read)
    return None


@dataclass(frozen=True)
class ModeResult:
    mode: str
    batch_size: int
    swapped_ops: tuple[str, ...]
    trials: tuple[Trial, ...]
    summary: PerfSummary


@dataclass(frozen=True)
class Comparison:
    batch_size: int
    slowdown: Slowdown


@dataclass(frozen=True)
class PerfRun:
    backend: str
    model: str | None
    warmups: int
    sampling: Sampling
    modes: tuple[ModeResult, ...]
    comparisons: tuple[Comparison, ...]


def _measure(
    backend: Backend,
    inputs: list[str],
    sampling: Sampling,
    clock: Callable[[], float],
    peak: PeakMemory | None,
) -> Trial:
    first_token_at = None

    def received() -> None:
        nonlocal first_token_at
        first_token_at = clock()

    timed = isinstance(backend, TimesFirstToken)
    if peak is not None:
        peak.reset()
    start = clock()
    if timed:
        rows = backend.generate_timed(inputs, sampling=sampling, on_first_token=received)
    else:
        rows = backend.generate(inputs, sampling=sampling)
    elapsed = clock() - start
    if len(rows) != len(inputs):
        raise RuntimeError(f"{backend.name} returned {len(rows)} rows for {len(inputs)} prompts")
    return Trial(
        elapsed,
        sum(len(row.token_ids) for row in rows),
        None if first_token_at is None else first_token_at - start,
        peak.read() if peak is not None else None,
    )


def validate_perf_mode(backend: str, mode: str) -> None:
    """Check whether this backend can apply the requested mode to the measured calls."""
    if mode not in ("off", "on", "compare"):
        raise ValueError("mode must be off, on or compare")
    if backend == "vllm-metal" and mode != "off":
        raise ValueError(
            "vllm-metal supports only --mode off until its engine applies invariant ops"
        )


def run_perf(
    backend: Backend,
    prompts: Sequence[Prompt],
    *,
    model: str | None,
    batch_sizes: Sequence[int],
    sampling: Sampling,
    mode: str,
    warmups: int,
    repeats: int,
    clock: Callable[[], float] = time.perf_counter,
    peak: PeakMemory | None = None,
) -> PerfRun:
    """Discard warmups per cell. Pair repeats on identical inputs, alternating mode order."""
    validate_perf_mode(backend.name, mode)
    if warmups < 1 or repeats < 1:
        raise ValueError("warmups and repeats must be positive")
    if mode == "compare" and repeats < MIN_COMPARISON_REPEATS:
        raise ValueError(f"compare requires at least {MIN_COMPARISON_REPEATS} paired repeats")
    if not batch_sizes or min(batch_sizes) < 1 or len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("batch sizes must be distinct positive integers")
    if mode != "on" and (invariant.is_enabled() or invariant.env_requested()):
        raise ValueError(
            "stock measurements require disabling invariant mode and unsetting VLLM_BATCH_INVARIANT"
        )
    modes = ("off", "on") if mode == "compare" else (mode,)
    batches = [(size, list(assemble_batch(prompts, 0, size, 0))) for size in batch_sizes]
    results = []
    comparisons = []
    if isinstance(backend, PreparesSweep):
        backend.prepare(max(batch_sizes), sampling)
    for size, inputs in batches:
        trials: dict[str, list[Trial]] = {key: [] for key in modes}
        operations: dict[str, tuple[str, ...]] = {}
        for iteration in range(-warmups, repeats):
            for key in modes if iteration % 2 == 0 else reversed(modes):
                with invariant.use_invariant() if key == "on" else nullcontext():
                    enabled, swapped = invariant.snapshot()
                    if enabled != (key == "on"):
                        raise RuntimeError("invariant mode changed during measurement")
                    if key == "on" and not swapped and backend.name != "fake":
                        raise ValueError(
                            f"{backend.name} has no registered invariant operation to benchmark"
                        )
                    if operations.setdefault(key, swapped) != swapped:
                        raise RuntimeError(
                            "registered invariant operations changed between repeats"
                        )
                    trial = _measure(backend, inputs, sampling, clock, peak)
                if iteration >= 0:
                    trials[key].append(trial)
        for key in modes:
            rows = tuple(trials[key])
            results.append(ModeResult(key, size, operations[key], rows, summarize(rows)))
        if mode == "compare":
            comparisons.append(Comparison(size, slowdown(trials["off"], trials["on"])))
    return PerfRun(backend.name, model, warmups, sampling, tuple(results), tuple(comparisons))
