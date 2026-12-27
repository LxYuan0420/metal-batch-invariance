"""Plots of the pair metrics. The backend is set before pyplot is imported."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from mbi.metrics import PairMetric

if TYPE_CHECKING:
    from mbi.perf import PerfRun


def plot_slowdown(run: PerfRun, path: Path) -> None:
    """Plot paired median latency ratios and their 95% intervals against batch size."""
    if not run.comparisons:
        raise ValueError("a slowdown plot requires paired off/on measurements")
    comparisons = sorted(run.comparisons, key=lambda row: row.batch_size)
    positions = range(len(comparisons))
    estimates = [row.slowdown for row in comparisons]
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    try:
        axis.axhline(1, color="0.5", linewidth=1, linestyle="--", label="Equal latency")
        axis.vlines(
            positions,
            [result.ci_low for result in estimates],
            [result.ci_high for result in estimates],
            label="Exact 95% median CI",
        )
        axis.scatter(positions, [result.ratio for result in estimates], label="Median paired ratio")
        axis.set_xticks(list(positions), labels=[str(row.batch_size) for row in comparisons])
        axis.set_xlabel("Batch size")
        axis.set_ylabel("Latency ratio (invariant / stock)")
        axis.legend()
        figure.tight_layout()
        figure.savefig(path, format=path.suffix.lstrip(".") or "png")
    finally:
        plt.close(figure)


def write_plots(directory: Path, pairs: Sequence[PairMetric]) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    divergence = directory / "divergence.png"
    identical = directory / "identical.png"
    latency = directory / "latency.png"
    _divergence(divergence, pairs)
    _identical(identical, pairs)
    _latency(latency, pairs)
    return divergence, identical, latency


def _divergence(path: Path, pairs: Sequence[PairMetric]) -> None:
    indexes = [pair.first_divergence for pair in pairs if pair.first_divergence is not None]
    figure, axis = plt.subplots()
    if indexes:
        axis.hist(indexes, bins=range(0, max(indexes) + 2), align="left")
    axis.set_xlabel("first divergent token")
    axis.set_ylabel("pairs")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _identical(path: Path, pairs: Sequence[PairMetric]) -> None:
    grouped: dict[int, list[bool]] = defaultdict(list)
    for pair in pairs:
        grouped[pair.batch_size_cand].append(pair.identical)
    batches = sorted(grouped)
    rates = [100.0 * sum(grouped[batch]) / len(grouped[batch]) for batch in batches]
    figure, axis = plt.subplots()
    axis.bar([str(batch) for batch in batches], rates)
    axis.set_ylim(0, 100)
    axis.set_xlabel("batch size")
    axis.set_ylabel("identical sequences (%)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _latency(path: Path, pairs: Sequence[PairMetric]) -> None:
    grouped: dict[int, list[float]] = defaultdict(list)
    for pair in pairs:
        grouped[pair.batch_size_cand].append(pair.latency_s_cand)
    batches = sorted(grouped)
    means = [sum(grouped[batch]) / len(grouped[batch]) for batch in batches]
    figure, axis = plt.subplots()
    axis.bar([str(batch) for batch in batches], means)
    axis.set_xlabel("batch size")
    axis.set_ylabel("mean latency (s)")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
