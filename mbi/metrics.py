"""Compare greedy sequences.

The reference is batch size 1. A larger batch is the same prompt in a different
shape. Divergence is the first token index that moved.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from mbi.types import Generation, TokenLogprob

_LOG_FLOOR = -80.0


@dataclass(frozen=True)
class PairMetric:
    prompt_id: str
    slot: int
    batch_size_ref: int
    batch_size_cand: int
    identical: bool
    first_divergence: int | None
    max_abs_logprob: float | None
    mean_abs_logprob: float | None
    partial_kl: float | None
    latency_s_ref: float
    latency_s_cand: float
    output_tokens_ref: int
    output_tokens_cand: int


@dataclass(frozen=True)
class Summary:
    n_pairs: int
    n_identical: int
    pct_identical: float
    divergence_hist: tuple[tuple[int, int], ...]
    median_first_divergence: float | None
    max_abs_logprob: float | None
    mean_partial_kl: float | None
    tokens_per_s_ref: float | None
    tokens_per_s_cand: float | None
    mean_latency_s_ref: float | None
    mean_latency_s_cand: float | None
    slowdown: float | None


def first_divergence(left: Sequence[int], right: Sequence[int]) -> int | None:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    if len(left) != len(right):
        return limit
    return None


def logprob_gaps(
    left: Sequence[float],
    right: Sequence[float],
) -> tuple[float | None, float | None]:
    limit = min(len(left), len(right))
    if limit == 0:
        return None, None
    gaps = [abs(left[index] - right[index]) for index in range(limit)]
    return max(gaps), sum(gaps) / len(gaps)


def partial_kl(
    reference: Sequence[TokenLogprob],
    candidate: Sequence[TokenLogprob],
) -> float | None:
    """KL after renormalizing the union of the returned top-k ids.

    Missing ids use a floor, so this is not the full-vocabulary KL.
    """
    if not reference or not candidate:
        return None
    ids = {item.token_id for item in reference} | {item.token_id for item in candidate}
    keys = sorted(ids)
    left = {item.token_id: item.logprob for item in reference}
    right = {item.token_id: item.logprob for item in candidate}
    log_p = _log_softmax([left.get(key, _LOG_FLOOR) for key in keys])
    log_q = _log_softmax([right.get(key, _LOG_FLOOR) for key in keys])
    total = 0.0
    for lp, lq in zip(log_p, log_q, strict=True):
        total += math.exp(lp) * (lp - lq)
    return total


def compare_pair(reference: Generation, candidate: Generation) -> PairMetric:
    diverge = first_divergence(reference.completion.token_ids, candidate.completion.token_ids)
    max_gap, mean_gap = logprob_gaps(
        reference.completion.chosen_logprobs,
        candidate.completion.chosen_logprobs,
    )
    steps = zip(
        reference.completion.top_logprobs,
        candidate.completion.top_logprobs,
        strict=False,
    )
    kl_values: list[float] = []
    for left, right in steps:
        value = partial_kl(left, right)
        if value is not None:
            kl_values.append(value)
    return PairMetric(
        prompt_id=reference.prompt_id,
        slot=candidate.slot,
        batch_size_ref=reference.batch_size,
        batch_size_cand=candidate.batch_size,
        identical=diverge is None,
        first_divergence=diverge,
        max_abs_logprob=max_gap,
        mean_abs_logprob=mean_gap,
        partial_kl=None if not kl_values else sum(kl_values) / len(kl_values),
        latency_s_ref=reference.latency_s,
        latency_s_cand=candidate.latency_s,
        output_tokens_ref=reference.output_tokens,
        output_tokens_cand=candidate.output_tokens,
    )


def compare_to_reference(
    records: Sequence[Generation],
    *,
    reference_batch: int = 1,
) -> tuple[PairMetric, ...]:
    """Compare every other row to batch `reference_batch`, slot 0, same prompt."""
    reference = {
        record.prompt_id: record
        for record in records
        if record.batch_size == reference_batch and record.slot == 0
    }
    pairs: list[PairMetric] = []
    for record in records:
        if record.batch_size == reference_batch:
            continue
        baseline = reference.get(record.prompt_id)
        if baseline is None:
            continue
        pairs.append(compare_pair(baseline, record))
    return tuple(pairs)


def compare_runs(
    reference: Sequence[Generation],
    candidate: Sequence[Generation],
) -> tuple[PairMetric, ...]:
    """Pair two files on `(prompt_id, slot)`, else the reference slot 0."""
    by_key = {(record.prompt_id, record.slot): record for record in reference}
    by_prompt = {record.prompt_id: record for record in reference if record.slot == 0}
    pairs: list[PairMetric] = []
    for record in candidate:
        baseline = by_key.get((record.prompt_id, record.slot))
        if baseline is None:
            baseline = by_prompt.get(record.prompt_id)
        if baseline is None:
            continue
        pairs.append(compare_pair(baseline, record))
    return tuple(pairs)


def summarize(pairs: Sequence[PairMetric]) -> Summary:
    n_pairs = len(pairs)
    n_identical = sum(1 for pair in pairs if pair.identical)
    pct = 0.0 if n_pairs == 0 else 100.0 * n_identical / n_pairs
    hist: dict[int, int] = {}
    for pair in pairs:
        if pair.first_divergence is None:
            continue
        hist[pair.first_divergence] = hist.get(pair.first_divergence, 0) + 1
    divergences = [pair.first_divergence for pair in pairs if pair.first_divergence is not None]
    gaps = [pair.max_abs_logprob for pair in pairs if pair.max_abs_logprob is not None]
    kls = [pair.partial_kl for pair in pairs if pair.partial_kl is not None]
    ref_time = sum(pair.latency_s_ref for pair in pairs)
    cand_time = sum(pair.latency_s_cand for pair in pairs)
    ref_tokens = sum(pair.output_tokens_ref for pair in pairs)
    cand_tokens = sum(pair.output_tokens_cand for pair in pairs)
    ref_latency = _mean([pair.latency_s_ref for pair in pairs])
    cand_latency = _mean([pair.latency_s_cand for pair in pairs])
    slowdown = None
    if ref_latency is not None and cand_latency is not None and ref_latency > 0:
        slowdown = cand_latency / ref_latency
    return Summary(
        n_pairs=n_pairs,
        n_identical=n_identical,
        pct_identical=pct,
        divergence_hist=tuple(sorted(hist.items())),
        median_first_divergence=None if not divergences else float(statistics.median(divergences)),
        max_abs_logprob=None if not gaps else max(gaps),
        mean_partial_kl=None if not kls else sum(kls) / len(kls),
        tokens_per_s_ref=None if ref_time <= 0 else ref_tokens / ref_time,
        tokens_per_s_cand=None if cand_time <= 0 else cand_tokens / cand_time,
        mean_latency_s_ref=ref_latency,
        mean_latency_s_cand=cand_latency,
        slowdown=slowdown,
    )


def _log_softmax(values: Sequence[float]) -> list[float]:
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = sum(weights)
    return [math.log(weight / total) for weight in weights]


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
