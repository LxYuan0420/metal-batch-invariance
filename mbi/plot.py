"""Plots of the pair metrics. The backend is set before pyplot is imported."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from mbi.metrics import PairMetric

if TYPE_CHECKING:
    from matplotlib.lines import Line2D

    from mbi.bisect import OpComparison
    from mbi.microbench.qmm_compare import QmmSeries, QmmStudy
    from mbi.perf import PerfRun


def plot_ratios(deviations: Sequence[float], path: Path) -> None:
    """Show how often the trainer raises or lowers the sampled token probability."""
    # Center the middle bin on zero so exact matches do not appear on one side.
    bins_per_side = 10
    extent = max(map(abs, deviations)) or 1.0
    figure, axis = plt.subplots()
    try:
        axis.hist(
            deviations,
            bins=2 * bins_per_side + 1,
            range=(-extent, extent),
            color="#186a79",
            edgecolor="white",
        )
        axis.axvline(0, linestyle="--", color="#a83915", label="Same probability")
        axis.set_xlabel("Trainer / sampler probability - 1")
        axis.set_ylabel("Token count")
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend()
        figure.tight_layout()
        figure.savefig(path, format=path.suffix.lstrip(".") or "png")
    finally:
        plt.close(figure)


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


def plot_qmm(study: QmmStudy, path: Path) -> None:
    """Plot bitwise drift from M=1, with separate panels for each shape and dtype."""
    panels: dict[tuple[int, int, str], list[QmmSeries]] = defaultdict(list)
    for series in study.series:
        if series.rows:
            case = series.case
            panels[case.k, case.n, case.dtype].append(series)
    if not panels:
        raise ValueError("a QMM plot requires measured rows")

    columns = min(2, len(panels))
    rows = (len(panels) + columns - 1) // columns
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(5.5 * columns, 3 * rows + 1), layout="constrained")
    try:
        traces: dict[tuple[int, int], Line2D] = {}
        boundary = None
        for index, ((k, n, dtype), group) in enumerate(sorted(panels.items()), start=1):
            axis = figure.add_subplot(
                rows, columns, index, sharey=figure.axes[0] if figure.axes else None
            )
            axis.set_title(f"K={k}, N={n} · {dtype}")
            sizes: set[int] = set()
            limits: set[int] = set()
            for series in group:
                observed = sorted(series.rows, key=lambda row: row.m)
                m = [row.m for row in observed]
                sizes.update(m)
                key = (series.case.bits, series.case.group_size)
                color = traces[key].get_color() if key in traces else f"C{len(traces)}"
                (trace,) = axis.plot(
                    m,
                    [series.mismatch_fraction(row) for row in observed],
                    color=color,
                    marker=".",
                    markersize=3,
                    linewidth=1,
                    label=f"{key[0]}-bit, group {key[1]}",
                )
                traces[key] = trace
                if series.vector_limit is not None and m[0] <= series.vector_limit <= m[-1]:
                    limits.add(series.vector_limit)
            for limit in sorted(limits):
                boundary = axis.axvline(
                    limit,
                    color="0.4",
                    linestyle="--",
                    linewidth=1,
                    zorder=1,
                    label="Predicted vector limit (MLX source)",
                )
            if len(sizes) <= 6:
                axis.set_xticks(sorted(sizes))
            axis.grid(axis="y", alpha=0.2)
        figure.axes[0].set_ylim(bottom=0)
        figure.supxlabel("Rows in input matrix (M)")
        figure.supylabel("Fraction of probe output words differing from M=1")
        handles = [traces[key] for key in sorted(traces)]
        if boundary is not None:
            handles.append(boundary)
        figure.legend(
            handles=handles, loc="outside upper center", ncols=min(2 * columns, len(handles))
        )
        figure.savefig(path, format=path.suffix.lstrip(".") or "png")
    finally:
        plt.close(figure)


def plot_paths(directory: Path) -> tuple[Path, Path, Path]:
    """Report destinations for preflight checks before rendering."""
    return directory / "divergence.png", directory / "identical.png", directory / "latency.png"


def write_plots(directory: Path, pairs: Sequence[PairMetric]) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    divergence, identical, latency = plot_paths(directory)
    _divergence(divergence, pairs)
    _identical(identical, pairs)
    _latency(latency, pairs)
    return divergence, identical, latency


def _divergence(path: Path, pairs: Sequence[PairMetric]) -> None:
    indexes = [pair.first_divergence for pair in pairs if pair.first_divergence is not None]
    figure, axis = plt.subplots()
    if pairs and pairs[0].comparison_basis == "text":
        axis.set_axis_off()
        axis.text(0.5, 0.5, "Token positions unavailable for decoded text", ha="center")
    else:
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


def plot_op_differences(rows: Sequence[OpComparison], path: Path) -> None:
    """Show the largest probe-vector difference at each tap in execution order."""
    figure, axis = plt.subplots(figsize=(9, 3.5), layout="constrained")
    try:
        axis.plot(range(len(rows)), [row.max_abs_diff for row in rows], linewidth=1)
        axis.set_xlabel("Operator in execution order (zero-based)")
        axis.set_ylabel("Maximum absolute difference")
        axis.set_ylim(bottom=0)
        first = next((i for i, row in enumerate(rows) if not row.bitwise_equal), None)
        if first is not None:
            axis.axvline(first, color="C1", linestyle="--", label=rows[first].name)
            axis.legend()
        figure.savefig(path, format="png")
    finally:
        plt.close(figure)
