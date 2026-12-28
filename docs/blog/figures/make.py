"""Draw the paged-decode article's address example and measured dispatch boundary."""

from __future__ import annotations

import gzip
import json
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
TRANSITION = HERE.parents[2] / "results" / "paged-decode-transition-m2-max-v0.34.0.json.gz"
INK = "#203344"
TEAL = "#00706d"
RUST = "#a24423"
MUTED = "#526573"
PAGE_COLORS = ("#deeee9", "#e4eaf5", "#ffdfca")


def block(ax: Axes, x: float, y: float, label: str, color: str) -> None:
    ax.add_patch(Rectangle((x - 0.44, y - 0.23), 0.88, 0.46, facecolor=color, edgecolor=INK))
    ax.text(x, y, label, ha="center", va="center", color=INK, fontsize=11)


def draw_block_table() -> None:
    """Trace one request's logical blocks to their physical pages."""
    fig, ax = plt.subplots(figsize=(8.4, 3.7), layout="constrained")
    ax.set(xlim=(-1.3, 4.6), ylim=(-0.5, 2.65))
    ax.set_axis_off()
    ax.set_title("Finding token 9 in a paged KV cache", loc="left", weight="bold", color=INK)
    table = (4, 1, 3)
    ax.text(-1.25, 1.95, "Logical block", color=MUTED)
    ax.text(-1.25, 0.35, "Physical page", color=MUTED)
    for logical, physical in enumerate(table):
        x = 1.5 * logical + 0.45
        color = PAGE_COLORS[logical]
        block(ax, x, 2, f"{logical}", color)
        ax.annotate(
            "",
            xy=(physical, 0.65),
            xytext=(x, 1.74),
            arrowprops={"arrowstyle": "-|>", "color": TEAL if logical == 2 else MUTED, "lw": 1.8},
        )
    for page in range(5):
        color = PAGE_COLORS[table.index(page)] if page in table else "#f3f4f5"
        block(ax, page, 0.4, f"{page}", color)
    ax.text(0, -0.3, "4 tokens per block     •     logical block 2 → page 3, offset 1", color=INK)
    fig.savefig(HERE / "paged-kv-address.png", dpi=160)
    plt.close(fig)


def draw_dispatch() -> None:
    """Plot both block sizes directly from the native per-row comparisons."""
    data = json.loads(gzip.decompress(TRANSITION.read_bytes()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), sharey=True, layout="constrained")
    fig.suptitle("Rows with different fp16 output from their solo run", weight="bold", color=INK)
    for ax, block_size in zip(axes, (16, 32), strict=True):
        for length, color, marker in ((512, TEAL, "o"), (513, RUST, "x")):
            points = sorted(
                (
                    cell["batch_size"],
                    len(cell["mismatching_rows"]) / cell["batch_size"] * 100,
                    cell["batched_dispatch"]["family"],
                )
                for cell in data["cells"]
                if cell["sequence_length"] == length and cell["block_size"] == block_size
            )
            if [size for size, _, _ in points] != list(range(1, 33)):
                raise ValueError(f"incomplete batch grid for {length=} and {block_size=}")
            x, y, families = zip(*points, strict=True)
            ax.scatter(x, y, s=24, marker=marker, c=color, label=f"{length} tokens", zorder=3)
            for (left, before), (right, after) in pairwise(zip(x, families, strict=True)):
                if before != after:
                    ax.axvline(
                        (left + right) / 2,
                        ls="--",
                        lw=1,
                        color=MUTED,
                        label=f"Kernel switch at {right}",
                    )
        ax.set(
            title=f"KV block size {block_size}",
            xlabel="Requests in the batch",
            xlim=(0, 33),
            ylim=(-10, 112),
            xticks=(1, 8, 16, 24, 32),
            yticks=(0, 50, 100),
        )
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Changed rows (%)")
    axes[0].legend(loc="center left", facecolor="white", edgecolor="none", framealpha=1)
    fig.savefig(HERE / "paged-decode-boundary.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw_block_table()
    draw_dispatch()
