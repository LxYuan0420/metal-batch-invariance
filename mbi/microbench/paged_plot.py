"""Visualize measured paged-decode row comparisons against solo calls."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from mbi.microbench.paged_decode import PagedDecodeCell


def _heatmap(rows: Sequence[PagedDecodeCell]) -> Figure:
    if not rows:
        raise ValueError("a paged decode heatmap requires measured cells")
    cells = {(r.block_size, r.batch_size, r.sequence_length): r for r in rows}
    blocks = sorted({r.block_size for r in rows})
    batches = sorted({r.batch_size for r in rows})
    lengths = sorted({r.sequence_length for r in rows})
    columns = min(2, len(blocks))
    panel_rows = (len(blocks) + columns - 1) // columns
    panel_width = max(4, 0.68 * len(lengths) + 1)
    panel_height = max(2.5, 0.42 * len(batches) + 1)
    figure = Figure(
        figsize=(columns * panel_width + 1.6, panel_rows * panel_height + 0.85),
        layout="constrained",
    )
    norm = Normalize(0, 1)
    scale = ScalarMappable(norm=norm, cmap=colormaps["Blues"].with_extremes(bad="0.86"))
    figure.suptitle("Paged decode compared with the same row run alone")
    figure.supxlabel(
        "Cell labels give partitions (batched / solo). A dash marks an unmeasured cell.",
        fontsize=9,
    )
    for i, block in enumerate(blocks, start=1):
        axis = figure.add_subplot(panel_rows, columns, i)
        rates = []
        for y, batch in enumerate(batches):
            row_rates = []
            for x, length in enumerate(lengths):
                cell = cells.get((block, batch, length))
                if cell is None:
                    rate, label = float("nan"), "—"
                else:
                    rate = len(cell.mismatching_rows) / batch
                    label = f"{cell.batched_dispatch.partitions} / {cell.solo_dispatch.partitions}"
                row_rates.append(rate)
                axis.text(
                    x,
                    y,
                    label,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if rate >= 0.64 else "#172a39",
                )
            rates.append(row_rates)
        axis.imshow(rates, cmap=scale.cmap, norm=norm, aspect="auto", interpolation="nearest")
        axis.set_title(f"KV block size {block} tokens")
        axis.set_xticks(range(len(lengths)), labels=[str(n) for n in lengths])
        axis.set_yticks(range(len(batches)), labels=[str(b) for b in batches])
        axis.set_xlabel("Sequence length (tokens)")
        axis.set_ylabel("Batch size")
    figure.colorbar(scale, ax=figure.axes[:], label="Fraction of mismatching rows", shrink=0.85)
    return figure


def plot_paged_decode(rows: Sequence[PagedDecodeCell], path: Path) -> None:
    """Write batch-by-length mismatch rates and selected partition counts for each block size."""
    figure = _heatmap(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format=path.suffix.lstrip(".") or "png")
