"""Summarize repeated batch timings and estimate paired stock-to-invariant slowdown."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

MIN_COMPARISON_REPEATS = 5
_BOOTSTRAP_RESAMPLES = 5_000
_BOOTSTRAP_SEED = 0  # Identical input trials produce the same published interval.
_CI_TAIL = 0.025  # Two-sided 95% percentile bootstrap interval.


@dataclass(frozen=True)
class Trial:
    """One measured batch call. Tokens count emitted output across all rows."""

    elapsed_s: float
    output_tokens: int
    first_token_s: float | None = None
    peak_bytes: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.elapsed_s) or self.elapsed_s <= 0:
            raise ValueError("elapsed_s must be finite and positive")
        if self.output_tokens < 0:
            raise ValueError("output_tokens must be nonnegative")
        if self.first_token_s is not None and (
            not 0 <= self.first_token_s <= self.elapsed_s or self.output_tokens == 0
        ):
            raise ValueError("first_token_s requires an output token and must be within the trial")
        if self.peak_bytes is not None and self.peak_bytes < 0:
            raise ValueError("peak_bytes must be nonnegative")


@dataclass(frozen=True)
class PerfSummary:
    """Batch latency quantiles, aggregate throughput, median TTFT and observed peak memory."""

    repeats: int
    p50_s: float
    p95_s: float
    p99_s: float
    iqr_s: float
    tokens_per_s: float
    first_token_s: float | None
    peak_bytes: int | None


@dataclass(frozen=True)
class Slowdown:
    """Median paired on/off latency ratio and its two-sided 95% bootstrap interval."""

    repeats: int
    ratio: float
    ci_low: float
    ci_high: float


def _quantile(ordered: Sequence[float], p: float) -> float:
    """Linearly interpolate between adjacent ranks in a sorted, nonempty sample."""
    position = (len(ordered) - 1) * p
    lo = math.floor(position)
    hi = math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def summarize(trials: Sequence[Trial]) -> PerfSummary:
    """Summarize measured trials for one mode and batch size, excluding warm-up calls."""
    if not trials:
        raise ValueError("summarize needs at least one measured trial")
    elapsed = sorted(trial.elapsed_s for trial in trials)
    first_token = [trial.first_token_s for trial in trials if trial.first_token_s is not None]
    return PerfSummary(
        repeats=len(trials),
        p50_s=median(elapsed),
        p95_s=_quantile(elapsed, 0.95),
        p99_s=_quantile(elapsed, 0.99),
        iqr_s=_quantile(elapsed, 0.75) - _quantile(elapsed, 0.25),
        tokens_per_s=sum(trial.output_tokens for trial in trials) / math.fsum(elapsed),
        first_token_s=median(first_token) if first_token else None,
        peak_bytes=max(
            (trial.peak_bytes for trial in trials if trial.peak_bytes is not None), default=None
        ),
    )


def slowdown(off: Sequence[Trial], on: Sequence[Trial]) -> Slowdown:
    """Compare matched repeats of the same workload, resampling whole on/off pairs."""
    if len(off) != len(on):
        raise ValueError("slowdown requires the same number of stock and invariant trials")
    repeats = len(off)
    if repeats < MIN_COMPARISON_REPEATS:
        raise ValueError(f"slowdown needs at least {MIN_COMPARISON_REPEATS} paired trials")
    ratios = sorted(b.elapsed_s / a.elapsed_s for a, b in zip(off, on, strict=True))
    rng = random.Random(_BOOTSTRAP_SEED)
    medians = sorted(median(rng.choices(ratios, k=repeats)) for _ in range(_BOOTSTRAP_RESAMPLES))
    return Slowdown(
        repeats=repeats,
        ratio=median(ratios),
        ci_low=_quantile(medians, _CI_TAIL),
        ci_high=_quantile(medians, 1.0 - _CI_TAIL),
    )
