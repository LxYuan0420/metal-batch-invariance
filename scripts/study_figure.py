"""Regenerate the worker study's prompt-level comparison from archived generations."""

from __future__ import annotations

from pathlib import Path

from mbi.metrics import summarize_answer_changes
from scripts.reproduce_engine import read_paired_run
from scripts.result_sources import verify_source

_GRID_SIDE = 10  # A fixed 100-target corpus, one square per prompt.


def answer_figure(root: Path) -> str:
    """Each mark represents a target, grouped by outcome rather than corpus order."""
    stock, reference = read_paired_run(verify_source(root / "acceptance/off.jsonl.gz"))
    fixed, candidate = read_paired_run(verify_source(root / "projection-schedules/tile32.jsonl.gz"))
    if stock.prompts_sha256 != fixed.prompts_sha256 or stock.sampling != fixed.sampling:
        raise ValueError("worker study requires the same prompts and decoding settings")
    changes = summarize_answer_changes(tuple(reference.values()), tuple(candidate.values()))
    by_agreement = {row.reference_identical: row for row in changes}
    if set(by_agreement) != {False, True} or any(row.candidate_differs for row in changes):
        raise ValueError("expected both stock groups and a stable candidate")
    same, different = by_agreement[True], by_agreement[False]
    total = same.n_pairs + different.n_pairs
    if (
        not (total == stock.prompt_count == fixed.prompt_count == _GRID_SIDE**2)
        or different.neither
    ):
        raise ValueError("the four study outcomes must account for every prompt")

    groups = (
        (same.both, "#006d61", "Kept the shared answer"),
        (same.neither, "#b34b22", "Changed both placements"),
        (different.solo_only, "#2454a6", "Matched stock solo"),
        (different.batch_only, "#8152a2", "Matched stock batch"),
    )
    colors = [color for count, color, _ in groups for _ in range(count)]
    marks = [
        f'<rect x="{28 + i % _GRID_SIDE * 24}" y="{83 + i // _GRID_SIDE * 24}" width="19" '
        f'height="19" rx="4" fill="{color}"/>'
        for i, color in enumerate(colors)
    ]
    for (count, color, label), y in zip(groups, (125, 161, 253, 289), strict=True):
        marks.append(
            f'<text x="296" y="{y}" fill="{color}" font-weight="700">{count}</text>'
            f'<text x="335" y="{y}">{label}</text>'
        )
    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 634 350" '
            'role="img" aria-labelledby="title detail">',
            '<title id="title">Which stock answers did the fixed worker keep?</title>',
            f'<desc id="detail">One square per prompt. {same.neither} previously stable '
            f"answers changed. {different.solo_only} matched solo only and "
            f"{different.batch_only} matched batch only.</desc>",
            '<rect width="634" height="350" fill="#ffffff"/>',
            '<g font-family="Arial, sans-serif" fill="#192f41" font-size="19">',
            f'<text x="28" y="34" font-size="23" font-weight="700">All {total} fixed '
            "answers matched across batch sizes</text>",
            '<text x="28" y="59" font-size="16">One square per target, grouped by '
            "agreement with the original worker</text>",
            f'<text x="296" y="92" font-weight="700">Stock agreed on {same.n_pairs}</text>',
            '<path d="M296 187H607" stroke="#cfd8dc"/>',
            f'<text x="296" y="220" font-weight="700">Stock differed on {different.n_pairs}</text>',
            *marks,
            "</g>",
            "</svg>",
            "",
        ]
    )
