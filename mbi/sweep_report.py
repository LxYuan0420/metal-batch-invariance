"""Summarize each sweep cell against its measured batch-one reference."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from mbi.metrics import (
    SMALL_SAMPLE_THRESHOLD,
    RepeatControlSummary,
    compare_runs,
    format_rate_ci,
    summarize,
    summarize_repeat_controls,
)
from mbi.store import read_run
from mbi.sweep import Cell, complete_cell, manifest_hash


@dataclass(frozen=True)
class CellResult:
    cell: Cell
    pairs: int
    pct_identical: float
    max_abs_logprob: float | None
    n_identical: int = 0
    ci_low: float | None = None
    ci_high: float | None = None
    small_sample: bool = False
    repeat_control: tuple[RepeatControlSummary, ...] = ()


def _read_results(directory: Path) -> list[CellResult]:
    index = directory / "index.json"
    if not index.is_file():
        raise ValueError(f"no completed sweep index at {index}")
    data = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list) or not data["cells"]:
        raise ValueError("sweep index must contain a nonempty cells list")
    results = []
    for entry in data["cells"]:
        try:
            cell = Cell(**entry["cell"])
            digest = entry["manifest_hash"]
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid cell in sweep index") from exc
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid manifest hash in sweep index")
        path = directory / f"{digest}.jsonl"
        if not path.is_file():
            raise ValueError(f"missing sweep cell {path.name}")
        manifest, rows = read_run(path)
        if manifest_hash(cell, manifest) != digest or not complete_cell(manifest, rows, cell):
            raise ValueError(f"incomplete or mismatched sweep cell {path.name}")
        reference = [r for r in rows if r.batch_size == 1]
        candidate = [r for r in rows if r.batch_size == cell.batch_size]
        metrics = summarize(compare_runs(reference, candidate))
        if metrics.n_pairs != manifest.prompt_count:
            raise ValueError(f"missing matched prompt in {path.name}")
        controls = summarize_repeat_controls({"cell": rows})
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
            )
        )
    return results


def _label(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", "\\|")


def write_sweep_report(directory: Path) -> int:
    """Write one Markdown and JSON row per indexed measurement."""
    results = _read_results(directory)
    small_count = sum(1 for result in results if result.small_sample)
    lines = ["# Batch invariance by sweep cell", ""]
    if small_count:
        lines.append(
            f"- Warning: small sample (n < {SMALL_SAMPLE_THRESHOLD}) in "
            f"{small_count}/{len(results)} cells; confidence intervals are wide."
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
        level = "🟩" if result.pct_identical == 100 else "🟥" if result.pct_identical == 0 else "🟨"
        gap = "n/a" if result.max_abs_logprob is None else f"{result.max_abs_logprob:.6g}"
        interval = format_rate_ci(result.n_identical, result.pairs)
        note = f"small sample (n < {SMALL_SAMPLE_THRESHOLD})" if result.small_sample else ""
        lines.append(
            f"| {_label(c.model)} | {_label(c.quantization)} | {c.length} | {c.batch_size} | "
            f"{c.slot} | {level} {result.pct_identical:.1f}% | {interval} | {gap} | {note} |"
        )
    repeat_entries = [(result.cell, row) for result in results for row in result.repeat_control]
    if repeat_entries:
        lines.extend(
            [
                "",
                "## Repeat control",
                "",
                "| Model | Quantization | Prompt tokens | Batch | Slot | Repeat agreement |",
                "| --- | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for cell, row in repeat_entries:
            rate = format_rate_ci(row.matches, row.trials)
            lines.append(
                f"| {_label(cell.model)} | {_label(cell.quantization)} | {cell.length} | "
                f"{row.batch_size} | {row.slot} | {rate} |"
            )
    with TemporaryDirectory(dir=directory) as tmp:
        for name, content in (
            ("sweep-report.md", "\n".join(lines)),
            ("sweep-report.json", json.dumps([asdict(r) for r in results], indent=2)),
        ):
            path = Path(tmp) / name
            path.write_text(content + "\n", encoding="utf-8")
            path.replace(directory / name)
    return len(results)
