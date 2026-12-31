"""Summarize each sweep cell against its measured batch-one reference."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mbi.manifest import RunManifest
from mbi.metrics import (
    SMALL_SAMPLE_THRESHOLD,
    RepeatControlSummary,
    compare_runs,
    format_rate_ci,
    summarize,
    summarize_repeat_controls,
)
from mbi.report import repeat_cells
from mbi.store import read_run
from mbi.sweep import Cell, complete_cell, manifest_hash
from mbi.types import Generation


@dataclass(frozen=True)
class CellResult:
    cell: Cell
    pairs: int
    pct_identical: float | None
    max_abs_logprob: float | None
    n_identical: int = 0
    ci_low: float | None = None
    ci_high: float | None = None
    small_sample: bool = False
    repeat_control: tuple[RepeatControlSummary, ...] = ()
    first_divergence_histogram: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> CellResult:
        """Restore a verified sweep-report JSON row for Markdown rendering."""
        fields = dict(row)
        cell = Cell(**fields.pop("cell"))
        controls = tuple(RepeatControlSummary(**entry) for entry in fields.pop("repeat_control"))
        return cls(cell=cell, repeat_control=controls, **fields)


@dataclass(frozen=True)
class SweepCellRun:
    """One indexed cell with verified measurement settings and complete generation rows."""

    cell: Cell
    digest: str
    manifest: RunManifest
    rows: tuple[Generation, ...]


def read_sweep_cells(directory: Path) -> Iterator[SweepCellRun]:
    """Read completed sweep cells, validating their hashes and target/slot coverage."""
    index = directory / "index.json"
    if not index.is_file():
        raise ValueError(f"no completed sweep index at {index}")
    data = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list) or not data["cells"]:
        raise ValueError("sweep index must contain a nonempty cells list")
    seen: set[str] = set()
    for entry in data["cells"]:
        try:
            cell = Cell(**entry["cell"])
            digest = entry["manifest_hash"]
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid cell in sweep index") from exc
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid manifest hash in sweep index")
        if digest in seen:
            raise ValueError(f"duplicate sweep cell {digest}")
        seen.add(digest)
        path = directory / f"{digest}.jsonl"
        if not path.is_file():
            raise ValueError(f"missing sweep cell {path.name}")
        manifest, rows = read_run(path)
        if (
            manifest.prompt_count <= 0
            or manifest_hash(cell, manifest) != digest
            or not complete_cell(manifest, rows, cell)
        ):
            raise ValueError(f"incomplete or mismatched sweep cell {path.name}")
        validate_target_ids(manifest.prompt_count, rows)
        yield SweepCellRun(cell, digest, manifest, rows)


def validate_target_ids(count: int, rows: tuple[Generation, ...]) -> None:
    """Require a consistent one-to-one mapping between target indices and prompt IDs."""
    targets = {(r.prompt_index, r.prompt_id) for r in rows}
    if len(targets) != count or len({pid for _, pid in targets}) != count:
        raise ValueError("ambiguous or missing prompt IDs across batch shapes")


def _read_results(directory: Path) -> list[CellResult]:
    results = []
    for run in read_sweep_cells(directory):
        cell, manifest, rows = run.cell, run.manifest, run.rows
        controls = summarize_repeat_controls({"cell": rows})
        if cell.batch_size == 1:
            # The cell contains only the reference. A repeat, if present, is a separate control.
            results.append(
                CellResult(
                    cell=cell,
                    pairs=0,
                    pct_identical=None,
                    max_abs_logprob=None,
                    repeat_control=controls,
                )
            )
            continue
        reference = [r for r in rows if r.batch_size == 1]
        candidate = [r for r in rows if r.batch_size == cell.batch_size]
        metrics = summarize(compare_runs(reference, candidate))
        if metrics.n_pairs != manifest.prompt_count:
            raise ValueError(f"missing matched prompt in {run.digest}.jsonl")
        results.append(
            CellResult(
                cell=cell,
                pairs=metrics.n_pairs,
                pct_identical=metrics.pct_identical,
                max_abs_logprob=metrics.max_abs_logprob,
                n_identical=metrics.n_identical,
                ci_low=metrics.ci_low,
                ci_high=metrics.ci_high,
                small_sample=metrics.n_pairs < SMALL_SAMPLE_THRESHOLD,
                repeat_control=controls,
                first_divergence_histogram={
                    str(index): count for index, count in metrics.divergence_hist
                },
            )
        )
    return results


def markdown_label(text: str) -> str:
    """Escape a recorded label for Markdown table display."""
    return " ".join(text.splitlines()).replace("|", "\\|")


def render_sweep_report(results: list[CellResult]) -> str:
    """Render sweep cells as a complete Markdown document."""
    small_count = sum(1 for result in results if result.small_sample)
    lines = ["# Batch invariance by sweep cell", ""]
    if small_count:
        compared = sum(result.pairs > 0 for result in results)
        lines.append(
            f"- Warning: small sample (n < {SMALL_SAMPLE_THRESHOLD}) in "
            f"{small_count}/{compared} cells; confidence intervals are wide."
        )
        lines.append("")
    lines.extend(
        [
            "| Model | Quantization | Prompt tokens | Batch | Slot | Identical | 95% CI | "
            "Worst logprob gap | Note |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for result in results:
        c = result.cell
        columns = (
            f"| {markdown_label(c.model)} | {markdown_label(c.quantization)} | {c.length} | "
            f"{c.batch_size} | {c.slot} |"
        )
        if result.pct_identical is None:
            lines.append(f"{columns} — | — | — | solo reference |")
            continue
        level = "🟩" if result.pct_identical == 100 else "🟥" if result.pct_identical == 0 else "🟨"
        gap = "n/a" if result.max_abs_logprob is None else f"{result.max_abs_logprob:.6g}"
        interval = format_rate_ci(result.n_identical, result.pairs)
        note = f"small sample (n < {SMALL_SAMPLE_THRESHOLD})" if result.small_sample else ""
        lines.append(
            f"{columns} {level} {result.pct_identical:.1f}% | {interval} | {gap} | {note} |"
        )
    repeat_entries = [(result.cell, row) for result in results for row in result.repeat_control]
    if repeat_entries:
        lines.extend(
            [
                "",
                "## Repeat control",
                "",
                "| Model | Quantization | Prompt tokens | Batch | Slot | Whole batch | Target |",
                "| --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for cell, row in repeat_entries:
            lines.append(
                f"| {markdown_label(cell.model)} | {markdown_label(cell.quantization)} | "
                f"{cell.length} | "
                f"{row.batch_size} | {row.slot} | {repeat_cells(row)} |"
            )
    return "\n".join(lines) + "\n"


def write_sweep_report(directory: Path) -> int:
    """Write one Markdown and JSON row per indexed measurement."""
    results = _read_results(directory)
    with TemporaryDirectory(dir=directory) as tmp:
        for name, content in (
            ("sweep-report.md", render_sweep_report(results)),
            ("sweep-report.json", json.dumps([asdict(r) for r in results], indent=2) + "\n"),
        ):
            path = Path(tmp) / name
            path.write_text(content, encoding="utf-8")
            path.replace(directory / name)
    return len(results)
