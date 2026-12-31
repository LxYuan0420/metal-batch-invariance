"""Summarize repeated batch timings and estimate paired stock-to-invariant slowdown."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median

MIN_COMPARISON_REPEATS = 6  # Five pairs give only 93.75% coverage even at the sample extremes.
_INVERSE_TAIL_PROBABILITY = 40  # 2.5% per tail for the two-sided 95% interval.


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
    """Median paired on/off latency ratio and its exact two-sided 95% median interval."""

    repeats: int
    ratio: float
    ci_low: float
    ci_high: float
    ci_method: str = field(default="exact_binomial_median_95", init=False)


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


def _median_interval_rank(repeats: int) -> int:
    """Return the one-based lower endpoint rank for at least six independent pairs."""
    # At the population median the number of ratios below it is Binomial(n, 1/2)
    # for continuous observations. Keep at most 2.5% of the sign patterns per tail.
    remaining = (1 << repeats) // _INVERSE_TAIL_PROBABILITY
    patterns = 1  # C(n, 0)
    rank = 0
    while patterns <= remaining:
        remaining -= patterns
        rank += 1
        patterns = patterns * (repeats - rank + 1) // rank  # C(n, rank)
    return rank


def slowdown(off: Sequence[Trial], on: Sequence[Trial]) -> Slowdown:
    """Compare the ratios of matched repeats using an exact order-statistic interval."""
    return paired_slowdown([a.elapsed_s for a in off], [b.elapsed_s for b in on])


def after_first_slowdown(
    off: Sequence[Trial], on: Sequence[Trial], *, batch_size: int, max_tokens: int
) -> Slowdown | None:
    """Compare remaining wall time only when every pair completed the requested work."""
    if max_tokens <= 1:
        return None
    stock: list[float] = []
    active: list[float] = []
    for arm, times in ((off, stock), (on, active)):
        for trial in arm:
            first = trial.first_token_s
            if (
                first is None
                or first >= trial.elapsed_s
                or trial.output_tokens != batch_size * max_tokens
            ):
                return None
            times.append(trial.elapsed_s - first)
    return paired_slowdown(stock, active)


def paired_slowdown(off: Sequence[float], on: Sequence[float]) -> Slowdown:
    """Compute the median fixed/stock ratio from positive paired times in the same unit."""
    if len(off) != len(on):
        raise ValueError("slowdown requires the same number of stock and invariant trials")
    repeats = len(off)
    if repeats < MIN_COMPARISON_REPEATS:
        raise ValueError(f"slowdown needs at least {MIN_COMPARISON_REPEATS} paired trials")
    ratios = sorted(b / a for a, b in zip(off, on, strict=True))
    rank = _median_interval_rank(repeats)
    return Slowdown(
        repeats=repeats,
        ratio=median(ratios),
        ci_low=ratios[rank - 1],
        ci_high=ratios[-rank],
    )
