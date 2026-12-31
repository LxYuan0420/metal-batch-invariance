"""Render the complete leaderboard before optional browser-side filtering."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.leaderboard import Entry

_OPERATIONS = {
    "vllm_metal.paged_decode": "Paged decode",
    "vllm_metal.qmm": "16-row QMM",
    "vllm_metal.qmm_tile32": "32-row QMM",
}


def _row(row: Entry) -> str:
    """Use the validated digest for the download and escape all measured labels."""
    mode = " + ".join(_OPERATIONS.get(op, op) for op in row.operations) or "Stock"
    changed = "n/a" if row.changed_solo is None else f"{row.changed_solo}/{row.pairs}"
    ratio = "n/a" if row.time_vs_stock is None else f"{row.time_vs_stock:.3f}\u00d7"
    engine, model, chip = map(escape, (row.backend, row.model, row.chip))
    return (
        f'<tr data-engine="{engine}" data-model="{model}" data-chip="{chip}" '
        f'data-seconds="{row.seconds}">'
        f"<td><strong>{escape(mode)}</strong><br>{model} · {escape(row.quantization)}<br>"
        f"{engine} {escape(row.version)} · {chip} · MLX {escape(row.mlx)}<br>"
        f"{escape(row.recorded_at[:10])} UTC · "
        f'<a download href="./{escape(row.sha256)}.json" '
        f'aria-label="Download {escape(mode)} for {model} on {chip}">Comparisons (JSON)</a></td>'
        f'<td data-label="Matches"><strong>{row.matches}/{row.pairs}</strong></td>'
        f'<td data-label="Batch time">{row.seconds:.2f}&nbsp;s<br>{ratio}</td>'
        f'<td data-label="Solo changes">{changed}</td></tr>'
    )


def render(markdown: str, rows: Sequence[Entry]) -> str:
    """Keep every row and download available when JavaScript is disabled."""
    table = (
        '<table id="runs" aria-label="Batch invariance results">'
        '<thead><tr><th scope="col">Run</th>'
        '<th scope="col" aria-sort="descending">Matches</th>'
        '<th scope="col">Batch time</th><th scope="col">Solo changes</th></tr></thead>'
        "<tbody>" + "".join(map(_row, rows)) + "</tbody></table>"
    )
    return markdown.replace("<!-- leaderboard -->", table)
