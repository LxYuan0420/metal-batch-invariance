"""Summarize each sweep cell against its measured batch-one reference."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from mbi.metrics import compare_runs, summarize
from mbi.store import read_run
from mbi.sweep import Cell, complete_cell, manifest_hash


@dataclass(frozen=True)
class CellResult:
    cell: Cell
    pairs: int
    pct_identical: float
    max_abs_logprob: float | None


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
        results.append(
            CellResult(cell, metrics.n_pairs, metrics.pct_identical, metrics.max_abs_logprob)
        )
    return results


def _label(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", "\\|")


def write_sweep_report(directory: Path) -> int:
    """Write one Markdown and JSON row per indexed measurement."""
    results = _read_results(directory)
    lines = [
        "# Batch invariance by sweep cell",
        "",
        "| Model | Quantization | Prompt tokens | Batch | Slot | Identical | Worst logprob gap |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        c = result.cell
        level = "🟩" if result.pct_identical == 100 else "🟥" if result.pct_identical == 0 else "🟨"
        gap = "n/a" if result.max_abs_logprob is None else f"{result.max_abs_logprob:.6g}"
        lines.append(
            f"| {_label(c.model)} | {_label(c.quantization)} | {c.length} | {c.batch_size} | "
            f"{c.slot} | {level} {result.pct_identical:.1f}% | {gap} |"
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
