"""Report which operator subsets preserved greedy token IDs on a measured workload."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from statistics import mean

from mbi.metrics import compare_runs, compare_to_reference, logprob_gaps, summarize_cells
from mbi.types import Generation


def subsets(operators: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Enumerate stock and every operator combination in increasing cardinality."""
    if len(set(operators)) != len(operators):
        raise ValueError("ablation operators must be distinct")
    return tuple(s for size in range(len(operators) + 1) for s in combinations(operators, size))


def render_ablation(
    operators: Sequence[str],
    runs: Mapping[tuple[str, ...], Sequence[Generation]],
) -> str:
    """Compare each subset's batched generations against its own solo generations."""
    planned = subsets(operators)
    if not operators or set(planned) != runs.keys():
        raise ValueError("the ablation matrix must contain stock and every planned operator subset")

    stock = tuple(r for r in runs[()] if r.batch_size == 1)
    targets = {(r.batch_size, r.slot) for r in runs[()] if r.batch_size > 1}
    if not stock or len(targets) != 1:
        raise ValueError("expected nonempty B=1 references and one candidate batch size and slot")
    ((batch, slot),) = targets
    expected = {
        (r.prompt_id, r.prompt_index, b, s) for r in stock for b, s in ((1, 0), (batch, slot))
    }

    headings = [
        *operators,
        "Same tokens",
        "Same tokens + scores",
        "Solo tokens vs stock",
        "Max logprob gap (first / all)",
        f"Mean tokens (B=1 / B={batch})",
    ]
    lines = [
        "# Operator ablation",
        "",
        f"Each subset compares its own B=1 token IDs with B={batch} at slot {slot}. "
        "The all-off row is stock. Counts refer to whole completions.",
        "",
        "Scores are chosen logprobs. Gaps include shared positions after a token changes.",
        "",
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    minimal: list[tuple[str, ...]] = []
    for subset in planned:
        records = runs[subset]
        if {(r.prompt_id, r.prompt_index, r.batch_size, r.slot) for r in records} != expected:
            raise ValueError(
                f"subset {subset} needs matched solo and candidate cells for every prompt"
            )
        if any(not r.completion.token_ids for r in records):
            raise ValueError(f"subset {subset} requires nonempty output token IDs in every cell")

        pairs = compare_to_reference(records)
        (cell,) = summarize_cells(pairs)
        first = {
            (r.prompt_id, r.batch_size): next(iter(r.completion.chosen_logprobs), None)
            for r in records
        }
        gap, _ = logprob_gaps(
            [first[p.prompt_id, 1] for p in pairs], [first[p.prompt_id, batch] for p in pairs]
        )
        if None in first.values() or gap is None or cell.max_abs_logprob is None:
            raise ValueError("ablation measurements require chosen logprobs")
        solo = tuple(r for r in records if r.batch_size == 1)
        stock_matches = sum(pair.identical for pair in compare_runs(stock, solo))
        exact = sum(p.identical and p.max_abs_logprob == 0 for p in pairs)
        fields = [
            *("on" if op in subset else "off" for op in operators),
            f"{cell.n_identical}/{cell.n_pairs}",
            f"{exact}/{cell.n_pairs}",
            f"{stock_matches}/{cell.n_pairs}",
            f"{gap:.4g} / {cell.max_abs_logprob:.4g}",
            f"{mean(p.output_tokens_ref for p in pairs):.1f} / "
            f"{mean(p.output_tokens_cand for p in pairs):.1f}",
        ]
        lines.append("| " + " | ".join(fields) + " |")
        # Proper subsets have already been visited. Supersets can also fail independently.
        if cell.n_identical == cell.n_pairs and not any(set(s) <= set(subset) for s in minimal):
            minimal.append(subset)

    if cell.small_sample:
        lines.extend(["", f"Small sample ({len(stock)} prompts). Interpret the rates with care."])
    lines.extend(["", "## Minimal sets that matched all token sequences", ""])
    if minimal:
        lines.extend("- " + (", ".join(s) if s else "stock (all operators off)") for s in minimal)
    else:
        lines.append("No tested subset matched its B=1 token IDs for every prompt.")
    return "\n".join(lines) + "\n"
