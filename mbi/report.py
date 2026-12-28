"""Markdown and JSON reports. The text is a function of the pairs."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from mbi.manifest import PARTIAL_KL_UNAVAILABLE, RunManifest
from mbi.metrics import (
    SMALL_SAMPLE_THRESHOLD,
    PairMetric,
    RepeatControlSummary,
    Summary,
    format_rate_ci,
    summarize_repeat_controls,
)
from mbi.types import Generation

if TYPE_CHECKING:
    from mbi.perf import PerfRun

_BYTES_PER_MIB = 1024**2


def render_perf_markdown(run: PerfRun) -> str:
    """Render batch latency in seconds, throughput, observed peaks and paired slowdown."""
    lines = ["# Batch performance", "", f"- Backend: `{run.backend}`"]
    if run.model is not None:
        lines.append(f"- Model: `{run.model}`")
    lines.extend(
        [
            f"- Discarded warm-ups per mode and batch size: {run.warmups}",
            "",
            "| Batch | Mode | Installed operations | Repeats | Output tokens/s | "
            "p50 (s) | p95 (s) | p99 (s) | IQR (s) | Median first token (s) | "
            "Peak MLX memory (MiB) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in run.modes:
        stats = row.summary
        ops = ", ".join(row.swapped_ops).replace("|", "\\|") or "none"
        first = _fmt(stats.first_token_s) or "n/a"
        peak = "n/a" if stats.peak_bytes is None else _fmt(stats.peak_bytes / _BYTES_PER_MIB)
        lines.append(
            f"| {row.batch_size} | {row.mode} | {ops} | {stats.repeats} | "
            f"{_fmt(stats.tokens_per_s)} | {_fmt(stats.p50_s)} | {_fmt(stats.p95_s)} | "
            f"{_fmt(stats.p99_s)} | {_fmt(stats.iqr_s)} | {first} | {peak} |"
        )
    if run.comparisons:
        lines.extend(
            [
                "",
                "## Paired latency slowdown",
                "",
                "A ratio above 1 means invariant mode took longer for the same batch.",
                "",
                "| Batch | Paired repeats | Median on/off ratio | Exact 95% median CI |",
                "| ---: | ---: | ---: | --- |",
            ]
        )
        for comparison in run.comparisons:
            result = comparison.slowdown
            lines.append(
                f"| {comparison.batch_size} | {result.repeats} | {_fmt(result.ratio)} | "
                f"{_fmt(result.ci_low)} to {_fmt(result.ci_high)} |"
            )
    return "\n".join(lines) + "\n"


def render_markdown(
    summary: Summary,
    pairs: Sequence[PairMetric],
    *,
    manifest: RunManifest | None = None,
    candidate_manifest: RunManifest | None = None,
    controls: Mapping[str, Sequence[Generation]] | None = None,
) -> str:
    """Render a Markdown report with Wilson intervals, cell breakdowns, and repeat controls."""
    repeat_rows = summarize_repeat_controls(controls)
    warnings_list = _report_warnings(summary, repeat_rows)
    lines = ["# Batch invariance report", ""]
    if manifest is not None:
        lines.append(f"- Backend: `{manifest.backend}`")
        lines.append(f"- Model: `{manifest.model}`")
        lines.append(f"- Prompts SHA-256: `{manifest.prompts_sha256}`")
        lines.append(f"- Machine: `{manifest.machine}`")
        if manifest.engine is not None:
            lines.extend(f"- {note}" for note in manifest.engine.notes)
        lines.append("")
    basis = pairs[0].comparison_basis if pairs else None
    if basis == "text":
        lines.append("- Equality compares decoded text.")
    elif basis == "token_pieces":
        lines.append("- Equality compares returned token pieces.")
    if any(item is not None and item.http is not None for item in (manifest, candidate_manifest)):
        lines.append("- HTTP batch size and slot describe concurrent client requests.")
    lines.append(_pairs_line(summary))
    lines.append(_identical_line(summary))
    lines.append(f"- Median first divergence: {_fmt(summary.median_first_divergence)}")
    lines.append(f"- Max abs logprob: {_fmt(summary.max_abs_logprob)}")
    unavailable = any(
        item is not None and PARTIAL_KL_UNAVAILABLE in item.notes
        for item in (manifest, candidate_manifest)
    )
    partial_kl = (
        "n/a (backend does not return top-k)" if unavailable else _fmt(summary.mean_partial_kl)
    )
    lines.append(f"- Mean partial KL: {partial_kl}")
    lines.append(f"- Tokens/s reference: {_fmt(summary.tokens_per_s_ref)}")
    lines.append(f"- Tokens/s candidate: {_fmt(summary.tokens_per_s_cand)}")
    lines.append(f"- Slowdown: {_fmt(summary.slowdown)}")
    for warning in warnings_list:
        lines.append(f"- Warning: {warning}")
    lines.append("")
    if summary.cells:
        lines.append("## Cells")
        lines.append("")
        lines.append("| Reference batch | Candidate batch | Slot | Identical | Prompts | Note |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for cell in summary.cells:
            rate = format_rate_ci(cell.n_identical, cell.n_pairs)
            note = f"small sample (n < {SMALL_SAMPLE_THRESHOLD})" if cell.small_sample else ""
            lines.append(
                f"| {cell.batch_size_ref} | {cell.batch_size_cand} | {cell.slot} | {rate} | "
                f"{cell.n_unique_prompts} | {note} |"
            )
        lines.append("")
    if repeat_rows:
        lines.append("## Repeat control")
        lines.append("")
        lines.append("| Run | Batch | Slot | Repeat agreement | Note |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in repeat_rows:
            rate = format_rate_ci(row.matches, row.trials)
            note = "non-deterministic repeat" if row.matches < row.trials else ""
            lines.append(f"| {row.run} | {row.batch_size} | {row.slot} | {rate} | {note} |")
        lines.append("")
    lines.append("## Divergence histogram")
    lines.append("")
    if basis == "text":
        lines.append("A text-only response cannot identify the first divergent token.")
    elif not summary.divergence_hist:
        lines.append("No divergent pairs.")
    else:
        lines.append("| Index | Count |")
        lines.append("| --- | --- |")
        for index, count in summary.divergence_hist:
            lines.append(f"| {index} | {count} |")
    lines.append("")
    lines.append("## Pairs")
    lines.append("")
    lines.append("| Prompt | Slot | Batch | Identical | First divergence | Max abs logprob |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for pair in pairs:
        lines.append(
            "| {pid} | {slot} | {batch} | {same} | {div} | {gap} |".format(
                pid=pair.prompt_id,
                slot=pair.slot,
                batch=pair.batch_size_cand,
                same="yes" if pair.identical else "no",
                div=_fmt(None if pair.first_divergence is None else float(pair.first_divergence)),
                gap=_fmt(pair.max_abs_logprob),
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_json(
    summary: Summary,
    pairs: Sequence[PairMetric],
    *,
    controls: Mapping[str, Sequence[Generation]] | None = None,
) -> str:
    """Render a JSON report with Wilson intervals, per-cell stats, and repeat controls."""
    repeat_rows = summarize_repeat_controls(controls)
    payload = {
        "summary": {
            "n_pairs": summary.n_pairs,
            "comparison_basis": pairs[0].comparison_basis if pairs else None,
            "n_identical": summary.n_identical,
            "n_unique_prompts": summary.n_unique_prompts,
            "pooled_repeats_prompts": summary.pooled_repeats_prompts,
            "pct_identical": summary.pct_identical,
            "ci_low": summary.ci_low,
            "ci_high": summary.ci_high,
            "small_sample_cells": summary.small_sample_cells,
            "divergence_hist": [
                {"index": index, "count": count} for index, count in summary.divergence_hist
            ],
            "median_first_divergence": summary.median_first_divergence,
            "max_abs_logprob": summary.max_abs_logprob,
            "mean_partial_kl": summary.mean_partial_kl,
            "tokens_per_s_ref": summary.tokens_per_s_ref,
            "tokens_per_s_cand": summary.tokens_per_s_cand,
            "mean_latency_s_ref": summary.mean_latency_s_ref,
            "mean_latency_s_cand": summary.mean_latency_s_cand,
            "slowdown": summary.slowdown,
        },
        "cells": [
            {
                "batch_size_ref": cell.batch_size_ref,
                "batch_size_cand": cell.batch_size_cand,
                "slot": cell.slot,
                "n_pairs": cell.n_pairs,
                "n_identical": cell.n_identical,
                "n_unique_prompts": cell.n_unique_prompts,
                "pct_identical": cell.pct_identical,
                "ci_low": cell.ci_low,
                "ci_high": cell.ci_high,
                "small_sample": cell.small_sample,
                "max_abs_logprob": cell.max_abs_logprob,
                "mean_partial_kl": cell.mean_partial_kl,
            }
            for cell in summary.cells
        ],
        "repeat_control": [
            {
                "run": row.run,
                "batch_size": row.batch_size,
                "slot": row.slot,
                "matches": row.matches,
                "trials": row.trials,
                "rate": row.rate,
                "ci_low": row.ci_low,
                "ci_high": row.ci_high,
            }
            for row in repeat_rows
        ],
        "warnings": _report_warnings(summary, repeat_rows),
        "pairs": [
            {
                "prompt_id": pair.prompt_id,
                "slot": pair.slot,
                "batch_size_ref": pair.batch_size_ref,
                "batch_size_cand": pair.batch_size_cand,
                "identical": pair.identical,
                "comparison_basis": pair.comparison_basis,
                "first_divergence": pair.first_divergence,
                "max_abs_logprob": pair.max_abs_logprob,
                "partial_kl": pair.partial_kl,
            }
            for pair in pairs
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_report(
    directory: Path,
    summary: Summary,
    pairs: Sequence[PairMetric],
    *,
    manifest: RunManifest | None = None,
    candidate_manifest: RunManifest | None = None,
    controls: Mapping[str, Sequence[Generation]] | None = None,
    stem: str = "report",
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    markdown = directory / f"{stem}.md"
    document = directory / f"{stem}.json"
    markdown.write_text(
        render_markdown(
            summary,
            pairs,
            manifest=manifest,
            candidate_manifest=candidate_manifest,
            controls=controls,
        ),
        encoding="utf-8",
    )
    document.write_text(render_json(summary, pairs, controls=controls), encoding="utf-8")
    return markdown, document


def _pairs_line(summary: Summary) -> str:
    if summary.n_pairs == 0:
        return "- Pairs: 0"
    if summary.pooled_repeats_prompts:
        return (
            f"- Pairs: {summary.n_pairs} counted pairs across "
            f"{summary.n_unique_prompts} unique prompts (prompts repeat across cells)"
        )
    return f"- Pairs: {summary.n_pairs} ({summary.n_unique_prompts} unique prompts)"


def _identical_line(summary: Summary) -> str:
    if summary.n_pairs == 0:
        return f"- Identical: 0/0 ({summary.pct_identical:.2f}%)"
    rate = format_rate_ci(summary.n_identical, summary.n_pairs)
    if summary.pooled_repeats_prompts:
        return (
            f"- Identical: {rate} "
            f"(pooled over {summary.n_pairs} counted pairs; "
            f"{summary.n_unique_prompts} unique prompts repeat across cells — see per-cell CIs)"
        )
    return f"- Identical: {rate}"


def _report_warnings(
    summary: Summary,
    repeat_rows: Sequence[RepeatControlSummary],
) -> list[str]:
    messages: list[str] = []
    if summary.small_sample_cells > 0:
        messages.append(
            f"small sample (n < {SMALL_SAMPLE_THRESHOLD}) in "
            f"{summary.small_sample_cells}/{len(summary.cells)} physical cells; "
            "confidence intervals are wide"
        )
    if summary.pooled_repeats_prompts:
        messages.append(
            f"pooled rate spans {summary.n_pairs} counted pairs over "
            f"{summary.n_unique_prompts} repeated prompts; use per-cell intervals for inference"
        )
    noisy = [row for row in repeat_rows if row.matches < row.trials]
    if noisy:
        shapes = ", ".join(f"{row.run}(B={row.batch_size},slot={row.slot})" for row in noisy)
        messages.append(f"repeat control below 100% for {shapes}")
    return messages


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"
