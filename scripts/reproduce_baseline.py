"""Rebuild the Apple Silicon baseline from verified aggregate statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mbi.baseline_report import render_summary
from mbi.sweep_report import CellResult, render_sweep_report
from scripts.result_sources import read_json
from scripts.result_tables import Table, embedded

_BASELINE = "baseline-2027-01"
_HEADLINE_BATCH = 32
_HEADLINE_LENGTH = 128
_BOUNDARY_MODEL = "Qwen2.5-0.5B-Instruct"
_BOUNDARY_LENGTHS = (511, 512, 513)


def _headlines(cells: list[CellResult]) -> list[str]:
    """Use the slot-zero measurements before pooling slots for the summary."""
    lines = []
    for result in cells:
        cell = result.cell
        if (cell.batch_size, cell.length, cell.slot) != (_HEADLINE_BATCH, _HEADLINE_LENGTH, 0):
            continue
        histogram = result.first_divergence_histogram
        positions = sorted(int(i) for i, count in histogram.items() for _ in range(count))
        differences = ", ".join(map(str, positions)) or "none"
        if result.max_abs_logprob is None:
            raise ValueError(f"missing chosen-token scores for {cell}")
        lines.append(
            f"| {cell.model} | {cell.quantization} | {result.n_identical}/{result.pairs} | "
            f"{differences} | {result.max_abs_logprob:.6g} |"
        )
    return lines


def _lengths(comparisons: list[dict[str, Any]]) -> list[str]:
    """Count placements, including each prompt at all measured slots."""
    totals: dict[int, Counter[str]] = defaultdict(Counter)
    columns = ("pairs", "identical_pairs", "identical_pairs_with_logprobs")
    for row in comparisons:
        totals[row["prompt_tokens"]].update({key: row[key] for key in columns})
    return [
        f"| {length:,} | " + " | ".join(f"{counts[key]:,}" for key in columns) + " |"
        for length, counts in sorted(totals.items())
    ]


def _boundary(comparisons: list[dict[str, Any]]) -> list[str]:
    """Take the worst chosen-token gap over batch sizes and slots for each format."""
    labels = {"4bit": "4-bit", "8bit": "8-bit", "bf16": "BF16"}
    lines = []
    for quant, label in labels.items():
        gaps = []
        for length in _BOUNDARY_LENGTHS:
            worst = max(
                row["max_abs_chosen_logprob_gap"]
                for row in comparisons
                if row["model"] == _BOUNDARY_MODEL
                and row["quantization"] == quant
                and row["prompt_tokens"] == length
            )
            gaps.append(f"{worst:.5f}")
        lines.append(f"| {label} | " + " | ".join(gaps) + " |")
    return lines


def _packages(runtimes: list[dict[str, Any]]) -> list[str]:
    """Include the repeat control when checking the common measured versions."""
    lines = []
    for label in ("vLLM", "vLLM-Metal", "MLX", "MLX-LM", "NumPy"):
        versions = {r["packages"][label.lower()]["version"] for r in runtimes}
        if len(versions) != 1 or None in versions:
            raise ValueError(f"expected one measured {label} version across baseline runs")
        lines.append(f"| {label} | `{versions.pop()}` |")
    return lines


def summary(root: Path) -> dict[str, Any]:
    """Read the verified baseline counts and measured runtime versions."""
    return read_json(root / _BASELINE / "summary.json")


def documents(root: Path) -> Iterator[tuple[Path, str]]:
    """Render the headline tables and both detailed reports from the same inputs."""
    destination = root / _BASELINE
    report = summary(root)
    cells = [CellResult.from_dict(row) for row in read_json(destination / "sweep-report.json.gz")]
    rows = report["comparisons"]
    tables = (
        Table(
            "Model | Weights | Identical sequences | First differences | Largest logprob gap",
            lambda _: _headlines(cells),
        ),
        Table(
            "Input tokens | Compared pairs | All token IDs match | "
            "All IDs and chosen logprobs match",
            lambda _: _lengths(rows),
        ),
        Table("Weights | 511 tokens | 512 tokens | 513 tokens", lambda _: _boundary(rows)),
        Table("Package | Measured version", lambda _: _packages(report["runtimes"])),
    )
    readme = destination / "README.md"
    yield readme, embedded(root, readme, tables)
    yield destination / "summary.md", render_summary(report)
    yield destination / "sweep-report.md", render_sweep_report(cells)
