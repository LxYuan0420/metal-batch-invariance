"""Render the measured row-operator evidence table."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mbi.microbench.row_ops import RowOpsStudy


def render_row_report(study: RowOpsStudy) -> str:
    """Report the first tested mismatch and count of differing native words per series."""
    runtime = study["runtime"]
    device = runtime["device_name"] or "an unreported device"
    counts = sorted({row["m"] for series in study["series"] for row in series["measurements"]})
    lines = [
        "# Row operator invariance",
        "",
        f"Measured on {device} with MLX {runtime['mlx_version']} and "
        f"MLX Metal {runtime['mlx_metal_version'] or 'unreported'}.",
        f"Tested row counts were {', '.join(map(str, counts))}.",
        "",
        "Each selected row is compared with its own M=1 output. Slots are first, middle and last.",
        "An equal series covers only the listed shapes, dtypes and runtime.",
        "",
        "| Operator | Hidden width | Dtype | Output width | First tested M with different bits "
        "| Unequal / compared words | Verdict |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for series in study["series"]:
        observations = series["measurements"]
        first = series["first_tested_mismatch_M"]
        width = series["output_width"]
        unequal = sum(sum(row["mismatches"]) for row in observations)
        compared = sum(len(row["slots"]) * width for row in observations)
        verdict = "No kernel needed for tested slots" if first is None else "Different bits"
        lines.append(
            f"| {series['op']} | {series['hidden_size']} | {series['dtype']} | {width} | "
            f"{'none' if first is None else first} | {unequal}/{compared} | {verdict} |"
        )
    return "\n".join(lines) + "\n"
