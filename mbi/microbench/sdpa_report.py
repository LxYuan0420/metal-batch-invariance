"""Render the stock scaled dot-product attention study."""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mbi.microbench.sdpa_study import SdpaCase, SdpaStudy


def _configuration(case: SdpaCase) -> tuple[str, str, int, int, int]:
    return case["mode"], case["mask"], case["length"], case["head_dim"], case["gqa"]


def render_table(study: SdpaStudy) -> str:
    """Show which batch sizes changed any output word for each configuration."""
    runtime = study["runtime"]
    lines = [
        "# Scaled dot-product attention",
        "",
        f"Measured {study['dtype']} on {runtime['device_name']} with MLX {runtime['mlx_version']}.",
        f"Every row is compared to its own batch-1 output. The window includes the most recent "
        f"{study['window_size']} keys, including the current token.",
        "The 512- and 513-token boundary rows are in bold.",
        "",
        "| Mode | Mask | KV length | Head dimension | GQA ratio | Equal batch sizes "
        "| Different batch sizes | Unequal / compared words |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    cases = sorted(study["cases"], key=lambda case: (_configuration(case), case["batch_size"]))
    for (mode, mask, length, dim, ratio), group in groupby(cases, _configuration):
        equal: list[str] = []
        different: list[str] = []
        unequal_words = compared_words = 0
        for case in group:
            changes = sum(case["row_mismatches"])
            (different if changes else equal).append(str(case["batch_size"]))
            unequal_words += changes
            compared_words += case["batch_size"] * case["words_per_row"]
        length_text = f"**{length}**" if length in (512, 513) else str(length)
        lines.append(
            f"| {mode} | {mask} | {length_text} | {dim} | {ratio} | "
            f"{', '.join(equal) or 'none'} | {', '.join(different) or 'none'} | "
            f"{unequal_words}/{compared_words} |"
        )
    return "\n".join(lines) + "\n"
