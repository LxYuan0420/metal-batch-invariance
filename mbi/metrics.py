"""Compare greedy sequences.

The reference is batch size 1. A larger batch is the same prompt in a different
shape. Divergence is the first token index that moved.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from mbi.types import Generation, HttpCompletion, ObservedCompletion, TokenLogprob

_Key = TypeVar("_Key", int, str)
_LOG_FLOOR = -80.0
WILSON_Z_95 = 1.959963984540054
SMALL_SAMPLE_THRESHOLD = 100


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
    comparison_basis: str = "token_ids"
    scores_identical: bool | None = None


@dataclass(frozen=True)
class CellMetric:
    """Identical-sequence summary and Wilson 95% interval for one physical cell."""

    batch_size_ref: int
    batch_size_cand: int
    slot: int
    n_pairs: int
    n_identical: int
    n_unique_prompts: int
    pct_identical: float
    ci_low: float | None
    ci_high: float | None
    small_sample: bool
    max_abs_logprob: float | None
    mean_partial_kl: float | None
    n_scored: int = 0
    n_identical_scores: int = 0


@dataclass(frozen=True)
class AnswerChanges:
    """Candidate matches to the reference solo and batch answers in one physical cell."""

    batch_size: int
    slot: int
    reference_identical: bool
    both: int = 0
    solo_only: int = 0
    batch_only: int = 0
    neither: int = 0
    candidate_differs: int = 0

    @property
    def n_pairs(self) -> int:
        """Count prompts with comparable solo and batch evidence in both runs."""
        return self.both + self.solo_only + self.batch_only + self.neither + self.candidate_differs


@dataclass(frozen=True)
class RepeatControlSummary:
    """Repeat matches for a whole batch and, when measured, its target slot."""

    run: str
    batch_size: int
    slot: int
    matches: int
    trials: int
    rate: float
    ci_low: float
    ci_high: float
    target_matches: int | None = None
    first_batch_mismatch: str | None = None
    first_target_mismatch: str | None = None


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
    n_unique_prompts: int = 0
    ci_low: float | None = None
    ci_high: float | None = None
    pooled_repeats_prompts: bool = False
    cells: tuple[CellMetric, ...] = ()
    small_sample_cells: int = 0
    n_candidates: int | None = None
    n_scored: int = 0
    n_identical_scores: int = 0
    # Observed and declared row counts when the placement grid differs.
    placement_mismatch: tuple[int, int] | None = None


def wilson_interval(
    successes: int,
    trials: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Return the Wilson score interval ``(low, high)`` in ``[0.0, 1.0]``.

    Args:
        successes: Integer count of matching trials, ``0 <= successes <= trials``.
        trials: Positive integer number of trials.
        z: Normal critical value (default 95% two-sided, ``1.959963984540054``).
    """
    if type(successes) is not int or type(trials) is not int:
        raise ValueError("successes and trials must be integers")
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be in [0, trials]")
    if isinstance(z, bool) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite float")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)) / denom
    low = 0.0 if successes == 0 else max(0.0, center - margin)
    high = 1.0 if successes == trials else min(1.0, center + margin)
    return low, high


def format_rate_ci(successes: int, trials: int) -> str:
    """Format ``k/n (95% CI lo-hi)`` with 95% Wilson bounds as one-decimal percentages."""
    if trials == 0:
        return "0/0 (n/a)"
    low, high = wilson_interval(successes, trials, z=WILSON_Z_95)
    return f"{successes}/{trials} (95% CI {low * 100.0:.1f}-{high * 100.0:.1f})"


def first_divergence(left: Sequence[int | str], right: Sequence[int | str]) -> int | None:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    if len(left) != len(right):
        return limit
    return None


def logprob_gaps(
    left: Sequence[float | None],
    right: Sequence[float | None],
) -> tuple[float | None, float | None]:
    gaps = [
        abs(a - b) for a, b in zip(left, right, strict=False) if a is not None and b is not None
    ]
    if not gaps:
        return None, None
    return max(gaps), sum(gaps) / len(gaps)


def partial_kl(
    reference: Sequence[TokenLogprob],
    candidate: Sequence[TokenLogprob],
) -> float | None:
    """KL after renormalizing the union of the returned top-k ids.

    Missing ids use a floor, so this is not the full-vocabulary KL.
    """
    return _partial_kl_maps(
        {item.token_id: item.logprob for item in reference},
        {item.token_id: item.logprob for item in candidate},
    )


def _partial_kl_maps(left: dict[_Key, float], right: dict[_Key, float]) -> float | None:
    if not left or not right:
        return None
    keys = sorted(left.keys() | right.keys())
    log_p = _log_softmax([left.get(key, _LOG_FLOOR) for key in keys])
    log_q = _log_softmax([right.get(key, _LOG_FLOOR) for key in keys])
    total = 0.0
    for lp, lq in zip(log_p, log_q, strict=True):
        total += math.exp(lp) * (lp - lq)
    # Nearly identical top-k distributions can cancel to a few negative ulps.
    return max(total, 0.0)


def _mean_partial_kl(ref: ObservedCompletion, cand: ObservedCompletion) -> float | None:
    kl_values: list[float] = []
    for left, right in zip(ref.top_logprobs, cand.top_logprobs, strict=False):
        value = partial_kl(left, right)
        if value is not None:
            kl_values.append(value)
    if isinstance(ref, HttpCompletion) and isinstance(cand, HttpCompletion):
        for ref_step, cand_step in zip(
            ref.top_piece_logprobs, cand.top_piece_logprobs, strict=False
        ):
            value = _partial_kl_maps(dict(ref_step), dict(cand_step))
            if value is not None:
                kl_values.append(value)
    return _mean(kl_values)


def compare_pair(
    reference: Generation, candidate: Generation, *, text_only: bool = False
) -> PairMetric:
    """Compare like evidence unless the caller explicitly requests decoded text."""
    ref, cand = reference.completion, candidate.completion
    if not text_only and ref.comparison_basis != cand.comparison_basis:
        raise ValueError(f"cannot compare {ref.comparison_basis} with {cand.comparison_basis}")
    basis = "text" if text_only else ref.comparison_basis
    scores_identical = None
    if basis == "text":
        identical = ref.text == cand.text
        diverge = max_gap = mean_gap = kl = None
    else:
        diverge = first_divergence(ref.observed_tokens, cand.observed_tokens)
        identical = diverge is None
        max_gap, mean_gap = logprob_gaps(ref.chosen_logprobs, cand.chosen_logprobs)
        # A gap can cover only a shared prefix or a subset of scored HTTP tokens.
        if identical and all(
            scores and None not in scores for scores in (ref.chosen_logprobs, cand.chosen_logprobs)
        ):
            scores_identical = ref.chosen_logprobs == cand.chosen_logprobs
        kl = _mean_partial_kl(ref, cand)
    return PairMetric(
        prompt_id=reference.prompt_id,
        slot=candidate.slot,
        batch_size_ref=reference.batch_size,
        batch_size_cand=candidate.batch_size,
        identical=identical,
        comparison_basis=basis,
        scores_identical=scores_identical,
        first_divergence=diverge,
        max_abs_logprob=max_gap,
        mean_abs_logprob=mean_gap,
        partial_kl=kl,
        latency_s_ref=reference.latency_s,
        latency_s_cand=candidate.latency_s,
        output_tokens_ref=reference.output_tokens,
        output_tokens_cand=candidate.output_tokens,
    )


def _index_cells(
    records: Sequence[Generation], label: str
) -> dict[tuple[str, int, int], Generation]:
    indexed: dict[tuple[str, int, int], Generation] = {}
    for row in records:
        key = (row.prompt_id, row.batch_size, row.slot)
        if key in indexed:
            raise ValueError(f"duplicate {label} cell {key}: expected one measurement per cell")
        indexed[key] = row
    return indexed


def compare_to_reference(
    records: Sequence[Generation],
    *,
    reference_batch: int = 1,
) -> tuple[PairMetric, ...]:
    """Compare every other row to batch `reference_batch`, slot 0, same prompt."""
    indexed = _index_cells(records, "run")
    pairs: list[PairMetric] = []
    for (prompt_id, width, _), row in indexed.items():
        if width != reference_batch:
            baseline = indexed.get((prompt_id, reference_batch, 0))
            if baseline is not None:
                pairs.append(compare_pair(baseline, row))
    return tuple(pairs)


def compare_runs(
    reference: Sequence[Generation],
    candidate: Sequence[Generation],
    *,
    text_only: bool = False,
    reference_batch_sizes: Sequence[int] | None = None,
) -> tuple[PairMetric, ...]:
    """Match physical cells, allowing a single reference width to serve other widths."""
    indexed = _index_cells(reference, "reference")
    # Losing all rows of one width must not turn a mixed run into a solo baseline.
    widths = reference_batch_sizes or {row.batch_size for row in reference}
    single_width = next(iter(widths)) if len(widths) == 1 else None
    pairs: list[PairMetric] = []
    for (prompt_id, width, slot), row in _index_cells(candidate, "candidate").items():
        ref_width = width if single_width is None else single_width
        ref_slot = 0 if single_width == 1 else slot
        baseline = indexed.get((prompt_id, ref_width, ref_slot))
        if baseline is not None:
            pairs.append(compare_pair(baseline, row, text_only=text_only))
    return tuple(pairs)


def summarize_answer_changes(
    reference: Sequence[Generation],
    candidate: Sequence[Generation],
    *,
    text_only: bool = False,
) -> tuple[AnswerChanges, ...]:
    """Compare each stable candidate answer to both measured reference answers.

    Unlike compare_runs, require the same physical batch and slot in both runs.
    Count candidates that changed between solo and batch separately.
    """
    ref = _index_cells(reference, "reference")
    cand = _index_cells(candidate, "candidate")
    grouped: dict[tuple[int, int, bool], Counter[str]] = defaultdict(Counter)
    for key in ref.keys() & cand.keys():
        prompt_id, batch_size, slot = key
        solo = (prompt_id, 1, 0)
        if batch_size == 1 or solo not in ref or solo not in cand:
            continue
        rows = (ref[solo], ref[key], cand[solo], cand[key])
        if not text_only and len({row.completion.comparison_basis for row in rows}) != 1:
            continue
        use_text = text_only or ref[key].completion.comparison_basis == "text"
        ref_solo, ref_batch, cand_solo, cand_batch = (
            row.completion.text if use_text else row.completion.observed_tokens for row in rows
        )
        same = ref_solo == ref_batch
        counts = grouped[batch_size, slot, same]
        if cand_solo != cand_batch:
            counts["candidate_differs"] += 1
        elif cand_solo == ref_solo:
            counts["both" if same else "solo_only"] += 1
        elif cand_solo == ref_batch:
            counts["batch_only"] += 1
        else:
            counts["neither"] += 1
    return tuple(AnswerChanges(*key, **counts) for key, counts in sorted(grouped.items()))


def summarize_cells(pairs: Sequence[PairMetric]) -> tuple[CellMetric, ...]:
    """Group pairs by physical cell ``(batch_size_cand, slot, batch_size_ref)``."""
    grouped: dict[tuple[int, int, int], list[PairMetric]] = {}
    for pair in pairs:
        key = (pair.batch_size_cand, pair.slot, pair.batch_size_ref)
        grouped.setdefault(key, []).append(pair)
    cells: list[CellMetric] = []
    for (batch_cand, slot, batch_ref), group in sorted(grouped.items()):
        n_pairs = len(group)
        n_identical = sum(1 for pair in group if pair.identical)
        n_unique = len({pair.prompt_id for pair in group})
        ci_low, ci_high = wilson_interval(n_identical, n_pairs)
        gaps = [pair.max_abs_logprob for pair in group if pair.max_abs_logprob is not None]
        kls = [pair.partial_kl for pair in group if pair.partial_kl is not None]
        cells.append(
            CellMetric(
                batch_size_ref=batch_ref,
                batch_size_cand=batch_cand,
                slot=slot,
                n_pairs=n_pairs,
                n_identical=n_identical,
                n_scored=sum(pair.scores_identical is not None for pair in group),
                n_identical_scores=sum(pair.scores_identical is True for pair in group),
                n_unique_prompts=n_unique,
                pct_identical=100.0 * n_identical / n_pairs,
                ci_low=ci_low,
                ci_high=ci_high,
                small_sample=n_unique < SMALL_SAMPLE_THRESHOLD or n_pairs < SMALL_SAMPLE_THRESHOLD,
                max_abs_logprob=None if not gaps else max(gaps),
                mean_partial_kl=None if not kls else sum(kls) / len(kls),
            )
        )
    return tuple(cells)


def summarize_repeat_controls(
    controls: Mapping[str, Sequence[Generation]] | None,
) -> tuple[RepeatControlSummary, ...]:
    """Only report target counts when every trial in a cell measured the target."""
    if not controls:
        return ()
    summaries: list[RepeatControlSummary] = []
    for run_name, records in controls.items():
        totals: dict[tuple[int, int], tuple[int, int, int | None]] = {}
        batch_failures: dict[tuple[int, int], Generation] = {}
        target_failures: dict[tuple[int, int], Generation] = {}
        for record in records:
            ctrl = record.repeat_control
            if ctrl is None:
                continue
            key = (record.batch_size, record.slot)
            matches, trials, target = totals.get(key, (0, 0, 0))
            if target is None or ctrl.target_matches is None:
                target = None
            else:
                target += ctrl.target_matches
            totals[key] = matches + ctrl.matches, trials + ctrl.trials, target
            for failures, count in (
                (batch_failures, ctrl.matches),
                (target_failures, ctrl.target_matches),
            ):
                if count is None or count == ctrl.trials:
                    continue
                if key not in failures or record.prompt_index < failures[key].prompt_index:
                    failures[key] = record
        for key, (matches, trials, target) in sorted(totals.items()):
            batch_size, slot = key
            batch_failure = batch_failures.get(key)
            target_failure = target_failures.get(key) if target is not None else None
            ci_low, ci_high = wilson_interval(matches, trials)
            summaries.append(
                RepeatControlSummary(
                    run=run_name,
                    batch_size=batch_size,
                    slot=slot,
                    matches=matches,
                    target_matches=target,
                    first_batch_mismatch=batch_failure.prompt_id if batch_failure else None,
                    first_target_mismatch=target_failure.prompt_id if target_failure else None,
                    trials=trials,
                    rate=matches / trials,
                    ci_low=ci_low,
                    ci_high=ci_high,
                )
            )
    return tuple(summaries)


def summarize(pairs: Sequence[PairMetric], *, n_candidates: int | None = None) -> Summary:
    """Summarize matched pairs, optionally counting selected rows before matching."""
    if len({pair.comparison_basis for pair in pairs}) > 1:
        raise ValueError("cannot pool comparisons with different token or text evidence")
    n_pairs = len(pairs)
    n_identical = sum(1 for pair in pairs if pair.identical)
    n_unique = len({pair.prompt_id for pair in pairs})
    pct = 0.0 if n_pairs == 0 else 100.0 * n_identical / n_pairs
    ci_low, ci_high = (None, None) if n_pairs == 0 else wilson_interval(n_identical, n_pairs)
    cells = summarize_cells(pairs)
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
        n_candidates=n_candidates,
        n_scored=sum(cell.n_scored for cell in cells),
        n_identical_scores=sum(cell.n_identical_scores for cell in cells),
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
        n_unique_prompts=n_unique,
        ci_low=ci_low,
        ci_high=ci_high,
        pooled_repeats_prompts=n_pairs > n_unique,
        cells=cells,
        small_sample_cells=sum(1 for cell in cells if cell.small_sample),
    )


def _log_softmax(values: Sequence[float]) -> list[float]:
    peak_index = max(range(len(values)), key=values.__getitem__)
    centered = [value - values[peak_index] for value in values]
    # The peak contributes one. log1p preserves a small tail beside a dominant token.
    tail = math.fsum(math.exp(value) for i, value in enumerate(centered) if i != peak_index)
    normalizer = math.log1p(tail)
    return [value - normalizer for value in centered]


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
