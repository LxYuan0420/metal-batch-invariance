"""Markdown and JSON reports. The text is a function of the pairs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from mbi.manifest import PARTIAL_KL_UNAVAILABLE, RunManifest
from mbi.metrics import PairMetric, Summary


def render_markdown(
    summary: Summary,
    pairs: Sequence[PairMetric],
    *,
    manifest: RunManifest | None = None,
    candidate_manifest: RunManifest | None = None,
) -> str:
    lines = ["# Batch invariance report", ""]
    if manifest is not None:
        lines.append(f"- Backend: `{manifest.backend}`")
        lines.append(f"- Model: `{manifest.model}`")
        lines.append(f"- Prompts SHA-256: `{manifest.prompts_sha256}`")
        lines.append(f"- Machine: `{manifest.machine}`")
        if manifest.engine is not None:
            lines.extend(f"- {note}" for note in manifest.engine.notes)
        lines.append("")
    lines.append(f"- Pairs: {summary.n_pairs}")
    lines.append(f"- Identical: {summary.n_identical} ({summary.pct_identical:.2f}%)")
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
    lines.append("")
    lines.append("## Divergence histogram")
    lines.append("")
    if not summary.divergence_hist:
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


def render_json(summary: Summary, pairs: Sequence[PairMetric]) -> str:
    payload = {
        "summary": {
            "n_pairs": summary.n_pairs,
            "n_identical": summary.n_identical,
            "pct_identical": summary.pct_identical,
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
        "pairs": [
            {
                "prompt_id": pair.prompt_id,
                "slot": pair.slot,
                "batch_size_ref": pair.batch_size_ref,
                "batch_size_cand": pair.batch_size_cand,
                "identical": pair.identical,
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
    stem: str = "report",
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    markdown = directory / f"{stem}.md"
    document = directory / f"{stem}.json"
    markdown.write_text(render_markdown(summary, pairs, manifest=manifest), encoding="utf-8")
    document.write_text(render_json(summary, pairs), encoding="utf-8")
    return markdown, document


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"
