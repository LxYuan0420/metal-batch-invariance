"""Markdown and JSON reports. The text is a function of the pairs."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from mbi.manifest import PARTIAL_KL_UNAVAILABLE, RunManifest
from mbi.metrics import (
    SMALL_SAMPLE_THRESHOLD,
    AnswerChanges,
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
            "| Batch | Mode | Selected operations | Repeats | Output tokens/s | "
            "p50 (s) | p95 (s) | p99 (s) | IQR (s) | Median first token (s) | "
            "Peak MLX memory (MiB) |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in run.modes:
        stats = row.summary
        ops = ", ".join(row.swapped_ops).replace("|", "\\|") or "none"
        first = _fmt(stats.first_token_s)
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
                "A ratio above 1 means the on configuration took longer for the same batch.",
                "",
                "| Batch | Paired repeats | Median on/off ratio | Exact 95% median CI | Window |",
                "| ---: | ---: | ---: | --- | --- |",
            ]
        )
        for comparison in run.comparisons:
            for window, result in (
                ("Full call", comparison.slowdown),
                ("After first token", comparison.after_first_slowdown),
            ):
                if result is not None:
                    lines.append(
                        f"| {comparison.batch_size} | {result.repeats} | {_fmt(result.ratio)} | "
                        f"{_fmt(result.ci_low)} to {_fmt(result.ci_high)} | {window} |"
                    )
    return "\n".join(lines) + "\n"


def _prompt_literal(prompt_id: str) -> str:
    """Keep a recorded ID inside a single Markdown code span and table cell."""
    literal = json.dumps(prompt_id, ensure_ascii=False)[1:-1]
    return literal.replace("`", r"\u0060").replace("|", r"\u007c")


def repeat_cells(row: RepeatControlSummary) -> str:
    """Show the first affected prompt in corpus order for each measured rate."""

    def rate(matches: int | None, first: str | None) -> str:
        if matches is None:
            return "n/a"
        result = format_rate_ci(matches, row.trials)
        if first is not None:
            result += f" (first mismatch for `{_prompt_literal(first)}`)"
        return result

    batch = rate(row.matches, row.first_batch_mismatch)
    target = rate(row.target_matches, row.first_target_mismatch)
    return f"{batch} | {target}"


def _repeat_table(rows: Sequence[RepeatControlSummary]) -> list[str]:
    lines = [
        "## Repeat control",
        "",
        "| Run | Batch | Slot | Whole batch | Target | Note |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        note = "non-deterministic repeat" if row.matches < row.trials else ""
        if note and row.target_matches == row.trials:
            note = "only neighboring rows changed"
        lines.append(
            f"| {row.run} | {row.batch_size} | {row.slot} | {repeat_cells(row)} | {note} |"
        )
    return [*lines, ""]


def render_markdown(
    summary: Summary,
    pairs: Sequence[PairMetric],
    *,
    manifest: RunManifest | None = None,
    candidate_manifest: RunManifest | None = None,
    controls: Mapping[str, Sequence[Generation]] | None = None,
    answer_changes: Sequence[AnswerChanges] = (),
) -> str:
    """Render a Markdown report with Wilson intervals, cell breakdowns, and repeat controls."""
    repeat_rows = summarize_repeat_controls(controls)
    warnings_list = _report_warnings(summary, repeat_rows, manifest, candidate_manifest)
    lines = ["# Batch invariance report", ""]
    if manifest is not None:
        lines.append(f"- Backend: `{manifest.backend}`")
        lines.append(f"- Model: `{manifest.model}`")
        if candidate_manifest is None:
            if manifest.target_id is not None:
                lines.append(f"- Target: `{_prompt_literal(manifest.target_id)}`")
            if manifest.invariant.swapped_ops:
                lines.append(f"- Operations: {', '.join(manifest.invariant.swapped_ops)}")
        elif manifest.invariant.swapped_ops or candidate_manifest.invariant.swapped_ops:
            for name, run in (("Reference", manifest), ("Candidate", candidate_manifest)):
                operations = ", ".join(run.invariant.swapped_ops) or "stock"
                lines.append(f"- {name} operations: {operations}")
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
    if not pairs and repeat_rows and candidate_manifest is None:
        lines.append("- No solo comparison.")
        lines.extend(f"- Warning: {warning}" for warning in warnings_list)
        return "\n".join([*lines, "", *_repeat_table(repeat_rows)])
    lines.append(f"- Pairs: {summary.n_pairs}")
    lines.append(f"- Unique prompts: {summary.n_unique_prompts}")
    lines.append(_identical_line(summary))
    if score_line := score_agreement(summary, basis):
        lines.append(f"- {score_line}")
    lines.append(f"- Median first divergence: {_fmt(summary.median_first_divergence)}")
    lines.append(f"- Max abs logprob: {_fmt(summary.max_abs_logprob)}")
    unavailable = basis != "text" and any(
        item is not None and PARTIAL_KL_UNAVAILABLE in item.notes
        for item in (manifest, candidate_manifest)
    )
    partial_kl = (
        "n/a (backend does not return top-k)" if unavailable else _fmt(summary.mean_partial_kl)
    )
    lines.append(f"- Mean partial KL: {partial_kl}")
    lines.append(f"- Target tokens/s reference: {_fmt(summary.tokens_per_s_ref)}")
    lines.append(f"- Target tokens/s candidate: {_fmt(summary.tokens_per_s_cand)}")
    lines.append(f"- Slowdown: {_fmt(summary.slowdown)}")
    for warning in warnings_list:
        lines.append(f"- Warning: {warning}")
    lines.append("")
    if summary.cells:
        lines.append("## Cells")
        lines.append("")
        lines.append(
            "| Reference batch | Candidate batch | Slot | Identical | Prompts | "
            "Equal scores | Note |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for cell in summary.cells:
            rate = format_rate_ci(cell.n_identical, cell.n_pairs)
            scores = f"{cell.n_identical_scores}/{cell.n_scored}" if cell.n_scored else "n/a"
            note = f"small sample (n < {SMALL_SAMPLE_THRESHOLD})" if cell.small_sample else ""
            lines.append(
                f"| {cell.batch_size_ref} | {cell.batch_size_cand} | {cell.slot} | {rate} | "
                f"{cell.n_unique_prompts} | {scores} | {note} |"
            )
        lines.append("")
    if answer_changes:
        lines.extend(
            [
                "## Answer changes",
                "",
                "Compare the candidate's answer with the reference solo and batch answers. "
                "If the candidate differs across placements, count it only in the last column.",
                "",
                "| Batch | Slot | Reference solo vs batch | Complete targets | Both | "
                "Solo only | Batch only | Neither | Candidate differs |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for change in answer_changes:
            reference = "Same" if change.reference_identical else "Different"
            lines.append(
                f"| {change.batch_size} | {change.slot} | {reference} | {change.n_pairs} | "
                f"{change.both} | {change.solo_only} | {change.batch_only} | "
                f"{change.neither} | {change.candidate_differs} |"
            )
        lines.append("")
    if repeat_rows:
        lines.extend(_repeat_table(repeat_rows))
    lines.append("## Divergence histogram")
    lines.append("")
    if basis == "text":
        lines.append("Text comparisons do not identify the first divergent token.")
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
    manifest: RunManifest | None = None,
    candidate_manifest: RunManifest | None = None,
    controls: Mapping[str, Sequence[Generation]] | None = None,
    answer_changes: Sequence[AnswerChanges] = (),
) -> str:
    """Render a JSON report with Wilson intervals, per-cell stats, and repeat controls."""
    repeat_rows = summarize_repeat_controls(controls)
    payload = {
        "summary": {
            "n_pairs": summary.n_pairs,
            "n_candidates": summary.n_candidates,
            "comparison_basis": pairs[0].comparison_basis if pairs else None,
            "n_identical": summary.n_identical,
            "n_scored": summary.n_scored,
            "n_identical_scores": summary.n_identical_scores,
            "n_unique_prompts": summary.n_unique_prompts,
            "pooled_repeats_prompts": summary.pooled_repeats_prompts,
            "pct_identical": summary.pct_identical if summary.n_pairs else None,
            "ci_low": summary.ci_low,
            "ci_high": summary.ci_high,
            "small_sample_cells": summary.small_sample_cells,
            "divergence_hist": [
                {"index": index, "count": count} for index, count in summary.divergence_hist
            ],
            "median_first_divergence": summary.median_first_divergence,
            "max_abs_logprob": summary.max_abs_logprob,
            "mean_partial_kl": summary.mean_partial_kl,
            "token_rate_scope": "target",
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
                "n_scored": cell.n_scored,
                "n_identical_scores": cell.n_identical_scores,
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
        "answer_changes": [asdict(row) | {"n_pairs": row.n_pairs} for row in answer_changes],
        "repeat_control": [asdict(row) for row in repeat_rows],
        "warnings": _report_warnings(summary, repeat_rows, manifest, candidate_manifest),
        "pairs": [
            {
                "prompt_id": pair.prompt_id,
                "slot": pair.slot,
                "batch_size_ref": pair.batch_size_ref,
                "batch_size_cand": pair.batch_size_cand,
                "identical": pair.identical,
                "scores_identical": pair.scores_identical,
                "comparison_basis": pair.comparison_basis,
                "first_divergence": pair.first_divergence,
                "max_abs_logprob": pair.max_abs_logprob,
                "partial_kl": pair.partial_kl,
            }
            for pair in pairs
        ],
    }
    if candidate_manifest is None and manifest is not None and manifest.target_id is not None:
        payload["target_id"] = manifest.target_id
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
    """Write both report formats under a shared directory and filename stem."""
    markdown = directory / f"{stem}.md"
    document = directory / f"{stem}.json"
    write_report_files(
        markdown,
        document,
        summary,
        pairs,
        manifest=manifest,
        candidate_manifest=candidate_manifest,
        controls=controls,
    )
    return markdown, document


def write_report_files(
    markdown: Path,
    document: Path | None,
    summary: Summary,
    pairs: Sequence[PairMetric],
    *,
    manifest: RunManifest | None = None,
    candidate_manifest: RunManifest | None = None,
    controls: Mapping[str, Sequence[Generation]] | None = None,
    answer_changes: Sequence[AnswerChanges] = (),
) -> None:
    """Render Markdown and optional JSON with the same comparison inputs."""
    for path, render in ((markdown, render_markdown), (document, render_json)):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            render(
                summary,
                pairs,
                manifest=manifest,
                candidate_manifest=candidate_manifest,
                controls=controls,
                answer_changes=answer_changes,
            ),
            encoding="utf-8",
        )


def _identical_line(summary: Summary) -> str:
    if summary.n_pairs == 0:
        return "- Identical: n/a (no comparison pairs)"
    rate = format_rate_ci(summary.n_identical, summary.n_pairs)
    pooled = " (pooled)" if summary.pooled_repeats_prompts else ""
    return f"- Identical: {rate}{pooled}"


def score_agreement(summary: Summary, basis: str | None) -> str | None:
    """Report complete score matches separately from incomplete observations."""
    if not summary.n_identical or basis == "text":
        return None
    if not summary.n_scored:
        return "No identical answers have complete chosen logprobs."
    line = (
        f"Equal chosen logprobs on {summary.n_identical_scores}/{summary.n_scored} "
        "fully scored identical answers."
    )
    if missing := summary.n_identical - summary.n_scored:
        line += f" Missing or incomplete scores on {missing} more."
    return line


def comparison_warnings(
    reference: RunManifest | None, candidate: RunManifest | None, summary: Summary
) -> list[str]:
    """Flag partial matches and settings that can change the meaning of a comparison."""
    messages: list[str] = []
    if summary.placement_mismatch is not None:
        actual, expected = summary.placement_mismatch
        messages.append(
            f"Missing or duplicate placements. Found {actual} rows for {expected} declared "
            "placements. Check prompt indices, batch sizes and slots."
        )
    if reference is None or candidate is None:
        return messages
    if summary.n_candidates is not None and summary.n_pairs < summary.n_candidates:
        coverage = f"Matched {summary.n_pairs}/{summary.n_candidates} candidate rows."
        if summary.cells and all(cell.batch_size_cand == 1 for cell in summary.cells):
            coverage += " Only solo candidate rows matched."
        messages.append(f"{coverage} Check prompt IDs, batch sizes and slots.")
    settings = [
        ("Backend", reference.backend, candidate.backend),
        ("Model", reference.model, candidate.model),
        ("Quantization", reference.quantization, candidate.quantization),
    ]
    # HTTP manifests describe the client machine. Only local engines share a known stack.
    backends = {reference.backend, candidate.backend}
    if backends <= {"mlx-lm", "vllm-metal"}:
        settings.append(("Chip", reference.chip, candidate.chip))
        packages = ["mlx", "mlx-lm"]
        if backends == {"vllm-metal"}:
            packages.extend(("vllm", "vllm-metal"))
        for package in packages:
            ref, cand = reference.package(package), candidate.package(package)
            settings.append((package, ref and ref.label(), cand and cand.label()))
    for name, left, right in settings:
        if left != right:
            messages.append(
                f"{name} differs (reference {left or 'unspecified'}, "
                f"candidate {right or 'unspecified'})."
            )
    if reference.prompts_sha256 != candidate.prompts_sha256:
        messages.append(
            "Prompt file SHA-256 differs "
            f"(reference {reference.prompts_sha256}, candidate {candidate.prompts_sha256}). "
            "Check that matching prompt IDs have the same text."
        )
    ref_limit, cand_limit = reference.sampling.max_tokens, candidate.sampling.max_tokens
    if ref_limit != cand_limit:
        messages.append(
            f"--max-tokens differs (reference {ref_limit}, candidate {cand_limit}). "
            "The shorter limit can truncate an otherwise identical answer."
        )
    return messages


def _report_warnings(
    summary: Summary,
    repeat_rows: Sequence[RepeatControlSummary],
    manifest: RunManifest | None,
    candidate_manifest: RunManifest | None,
) -> list[str]:
    messages = comparison_warnings(manifest, candidate_manifest, summary)
    if summary.small_sample_cells > 0:
        messages.append(
            f"small sample (n < {SMALL_SAMPLE_THRESHOLD}) in "
            f"{summary.small_sample_cells}/{len(summary.cells)} physical cells; "
            "confidence intervals are wide"
        )
    if summary.pooled_repeats_prompts:
        messages.append("Some prompts repeat across cells. Use per-cell intervals for inference.")
    noisy = [row for row in repeat_rows if row.matches < row.trials]
    if noisy:
        shapes = ", ".join(f"{row.run}(B={row.batch_size},slot={row.slot})" for row in noisy)
        messages.append(f"whole-batch repeat control below 100% for {shapes}")
    return messages


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6g}"
