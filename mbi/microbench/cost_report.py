"""Render projection timings and compare predicted and measured cached decode costs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from mbi.microbench.cost import CostCell, ProjectionShape


def _ordered(cells: Sequence[CostCell]) -> list[CostCell]:
    if not cells:
        raise ValueError("a projection cost report requires measured cells")
    return sorted(cells, key=lambda cell: cell.batch_size)


def _operation(shape: ProjectionShape) -> str:
    """Keep the original QMM label for affine measurements and older archives."""
    return shape.op if shape.mode in (None, "affine") else f"{shape.op}/{shape.mode}"


def render_cost(cells: Sequence[CostCell]) -> str:
    """Report median step and isolated projection latencies in milliseconds."""
    rows = _ordered(cells)
    lines = [
        "# Cached decode cost",
        "",
        "Only the MLX-LM projections change. Attention, normalization, cache updates and",
        "sampling stay stock. Both arms start from a fresh stock prefill.",
        "",
        "The prediction adds each projection group's median paired change to the median",
        "stock step. Measured slowdown is the median of the paired fixed/stock ratios.",
        "The residual is measured minus predicted slowdown. Times per token divide batch",
        "latency by the number of prompts.",
        "",
        "| Batch | Stock ms | Fixed ms | Predicted ms | Predicted ms/token | "
        "Fixed ms/token | Predicted slowdown | Measured slowdown | Residual |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in rows:
        lines.append(
            f"| {cell.batch_size} | {median(cell.step.stock_ms):.4f} | "
            f"{median(cell.step.fixed_ms):.4f} | {cell.predicted_ms:.4f} | "
            f"{cell.predicted_ms / cell.batch_size:.4f} | "
            f"{median(cell.step.fixed_ms) / cell.batch_size:.4f} | {cell.predicted_ratio:.3f}x | "
            f"{cell.measured_ratio:.3f}x | {cell.residual_ratio:+.3f}x |"
        )
    lines.extend(
        [
            "",
            "## Isolated projections",
            "",
            "Each shape is timed as a group using all its original inputs and weights.",
            "Per-call times divide the median group duration by the number of calls.",
            "",
            "| Batch | Operation | K x N | Dtype | Bias | Weights | Calls/step | "
            "Stock median ms/call | Fixed median ms/call |",
            "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for cell in rows:
        for projection in cell.projections:
            shape, timing = projection.shape, projection.timing
            weights = (
                "dense" if shape.bits is None else f"{shape.bits}-bit, group {shape.group_size}"
            )
            lines.append(
                f"| {cell.batch_size} | {_operation(shape)} | {shape.k} x {shape.n} | "
                f"{shape.dtype} | "
                f"{'yes' if shape.bias else 'no'} | {weights} | {projection.calls} | "
                f"{median(timing.stock_ms):.4f} | {median(timing.fixed_ms):.4f} |"
            )
    return "\n".join(lines) + "\n"


def _step_cost(cell: CostCell, op: str | None) -> tuple[float, float]:
    if op is None:
        return median(cell.step.stock_ms), median(cell.step.fixed_ms)
    stock = fixed = 0.0
    for projection in cell.projections:
        if _operation(projection.shape) == op:
            stock += projection.calls * median(projection.timing.stock_ms)
            fixed += projection.calls * median(projection.timing.fixed_ms)
    return stock, fixed


def _cost_figure(cells: Sequence[CostCell]) -> Figure:
    from matplotlib.figure import Figure

    rows = _ordered(cells)
    batches = [str(cell.batch_size) for cell in rows]
    ops = sorted({_operation(p.shape) for cell in rows for p in cell.projections})
    columns = len(ops) + 1
    figure = Figure(figsize=(4 * columns, 3.8), layout="constrained")
    figure.supxlabel("Batch size")
    figure.supylabel("Latency per step (ms)")
    for index, op in enumerate([*ops, None], start=1):
        axis = figure.add_subplot(1, columns, index)
        axis.set_title("Cached step (measured)" if op is None else f"{op} (estimated)")
        costs = [_step_cost(cell, op) for cell in rows]
        axis.plot(batches, [stock for stock, _ in costs], "o-", label="Stock")
        axis.plot(batches, [fixed for _, fixed in costs], "^--", label="Fixed")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
        if index == 1:
            axis.legend()
    return figure


def plot_cost(cells: Sequence[CostCell], path: Path) -> None:
    """Plot call-weighted operation costs and measured whole steps by batch size."""
    figure = _cost_figure(cells)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format=path.suffix.lstrip(".") or "png")
