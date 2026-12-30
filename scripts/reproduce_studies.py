"""Rebuild the standalone operator reports from archived CPU-readable records."""

from __future__ import annotations

from pathlib import Path

from mbi.microbench.cost import CostCell, ProjectionCost, ProjectionShape
from mbi.microbench.cost_report import render_cost
from mbi.microbench.paired import PairedLatency
from mbi.microbench.row_report import render_row_report
from mbi.microbench.sdpa_report import render_table
from scripts.result_sources import read_json

# The published dense timing protocol samples seven pairs at these three row counts.
_TIMED_ROWS = {1, 32, 256}
_REPEATS = 7


def row_ops(root: Path) -> str:
    """Render bitwise agreement for each row-wise operator."""
    return render_row_report(read_json(root / "row-ops-m2-max-mlx-0.32.4.json.gz"))


def sdpa(root: Path) -> str:
    """Group the recorded attention mismatches by mask, shape and batch size."""
    return render_table(read_json(root / "sdpa-m2-max-mlx-0.32.4.json.gz"))


def _timings(samples: dict[str, list[float]]) -> PairedLatency:
    return PairedLatency(tuple(samples["stock_ms"]), tuple(samples["fixed_ms"]))


def _cost_cells(root: Path) -> list[CostCell]:
    """Recompute predictions from the original paired timings and layer call counts."""
    study = read_json(root / "projection-cost-m2-max-mlx-0.32.5.json.gz")
    cells = []
    for cell in study["cells"]:
        projections = tuple(
            ProjectionCost(
                ProjectionShape(**p["shape"]), p["calls_by_layer"], _timings(p["timing"])
            )
            for p in cell["projections"]
        )
        cells.append(CostCell(cell["batch_size"], projections, _timings(cell["step"])))
    return sorted(cells, key=lambda cell: cell.batch_size)


def projection_cost(root: Path) -> str:
    """Render the full cached decode and per-projection timing report."""
    return render_cost(_cost_cells(root))


def cached_decode(root: Path) -> list[str]:
    """Render the shorter comparison in the results index."""
    return [
        f"| {cell.batch_size} | {cell.predicted_ratio:.3f}\u00d7 | "
        f"{cell.measured_ratio:.3f}\u00d7 | {cell.residual_ratio:+.3f}\u00d7 |"
        for cell in _cost_cells(root)
    ]


def locked_matmul(root: Path) -> str:
    """Recount exact row comparisons and divide the recorded per-arm median latencies."""
    study = read_json(root / "locked-matmul-m2-max-mlx-0.32.4.json.gz")
    device = study["runtime"]["device_name"].removeprefix("Apple ")
    shapes = 0
    rows = []
    for series in study["series"]:
        measured = series["measurements"]
        shapes += len(measured)
        if not all(r["locked_bitwise_equal"] and r["locked_mismatches"] == 0 for r in measured):
            raise ValueError("fixed-order projection did not match every singleton")
        if {r["m"] for r in measured if "timing" in r} != _TIMED_ROWS:
            raise ValueError("unexpected timed row counts for fixed-order projection")
        for row in measured:
            if "timing" not in row:
                continue
            timing = row["timing"]
            if timing["repeats"] != _REPEATS:
                raise ValueError("unexpected repeat count for fixed-order projection")
            stock, fixed = timing["stock_median_ms"], timing["locked_median_ms"]
            rows.append(
                f"| {series['dtype']} | {series['k']} | {series['n']} | {row['m']} | "
                f"{stock:.4f} | {fixed:.4f} | {fixed / stock:.2f} |"
            )
    return (
        f"# Fixed-order dense matmul on {device}\n\n"
        "The built-in projection matched every row's independently evaluated singleton "
        f"across {shapes:,} shapes.\n"
        "A separate probe moved through the first, middle and last physical rows, "
        "including the singleton reference.\n"
        f"All {study['same_probe_positions']:,} distinct shape and slot combinations returned "
        "identical fp16 or bf16 storage words.\n\n"
        "For each input width K, output width N and dtype, the table reports seven synchronized "
        "stock and fixed-order calls per arm at three batch sizes M.\n"
        "Both arms were warmed on the same resident arrays. Their execution order alternated "
        "by pair.\n"
        "The ratio is fixed-order median time divided by stock median time. Device and runtime "
        "provenance are in the JSON.\n\n"
        "| Dtype | K | N | M | Stock (ms) | Fixed order (ms) | Ratio |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(rows) + "\n"
    )
