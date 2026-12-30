"""Plot measured token-ID agreement from the baseline report's summary.json."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from typing import NamedTuple, TypedDict

from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mbi.batch import parse_batch_sizes


class Series(NamedTuple):
    model: str
    quantization: str
    runtime: int
    checkpoint: str


class Comparison(TypedDict):
    model: str
    quantization: str
    runtime: int
    checkpoint: str
    batch_size: int
    prompt_tokens: int
    identical_pairs: int
    pairs: int


def agreement_figure(rows: list[Comparison], batch_sizes: tuple[int, ...]) -> Figure:
    """Show the same length and batch axes for every checkpoint and runtime."""
    counts: dict[Series, dict[tuple[int, int], tuple[int, int]]] = {}
    batches = set(batch_sizes)
    for row in rows:
        series = Series(row["model"], row["quantization"], row["runtime"], row["checkpoint"])
        size, length = row["batch_size"], row["prompt_tokens"]
        if (
            size < 2
            or length < 1
            or not 0 <= row["identical_pairs"] <= row["pairs"]
            or not row["pairs"]
        ):
            raise ValueError("invalid comparison counts, candidate batch size or prompt length")
        observations = counts.setdefault(series, {})
        if (length, size) in observations:
            raise ValueError(
                f"duplicate comparison for {series} at {length} tokens and batch {size}"
            )
        observations[length, size] = row["identical_pairs"], row["pairs"]
        batches.add(size)

    if not rows:
        figure = Figure(figsize=(8, 2))
        figure.text(0.5, 0.5, "No candidate batch comparisons were measured.", ha="center")
        return figure

    # Batch one supplies the reference. It has no candidate rate of its own.
    columns = sorted(batches - {1})
    lengths = sorted({row["prompt_tokens"] for row in rows})
    series_list = sorted(counts)
    names = Counter(
        (s.model, s.quantization, s.runtime, Path(s.checkpoint).name) for s in series_list
    )
    across = min(3, len(series_list))
    down = ceil(len(series_list) / across)
    width = max(8, across * max(5, 1.2 + 0.88 * len(columns)))
    height = 1.5 + down * (1.5 + 0.52 * len(lengths))
    figure = Figure(figsize=(width, height))
    figure.suptitle(
        "Token-ID agreement with batch size 1",
        x=0.03,
        y=1 - 0.10 / height,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.03,
        1 - 0.58 / height,
        "Blue means all sequences matched. Yellow to red shows increasing mismatch rates.",
        fontsize=10,
        color="#425266",
    )
    palette = colormaps["YlOrRd"]
    for panel, series in enumerate(series_list, start=1):
        axis = figure.add_subplot(down, across, panel)
        short = Path(series.checkpoint).name
        if names[series.model, series.quantization, series.runtime, short] > 1:
            short = series.checkpoint
        axis.set_title(
            f"{series.model} · {series.quantization}\nR{series.runtime} · {short}",
            fontsize=10,
            pad=8,
        )
        axis.set_xlim(-0.5, len(columns) - 0.5)
        axis.set_ylim(len(lengths) - 0.5, -0.5)
        axis.set_xticks(range(len(columns)), [str(size) for size in columns])
        axis.set_yticks(range(len(lengths)), [str(length) for length in lengths])
        axis.set_xlabel("Candidate batch size", fontsize=9)
        axis.set_ylabel("Prompt tokens", fontsize=9)
        axis.tick_params(axis="both", length=0, labelsize=9, pad=5)
        axis.spines[:].set_visible(False)
        for y, length in enumerate(lengths):
            for x, size in enumerate(columns):
                observed = counts[series].get((length, size))
                if observed is None:
                    fill, ink, label = "#f1f3f5", "#717d88", "—"
                else:
                    matches, total = observed
                    rate = matches / total
                    fill = "#16528b" if matches == total else palette(1 - rate)
                    ink = "white" if matches == total or rate < 0.3 else "#142a43"
                    label = f"{rate:.1%}\n{matches:,} / {total:,}"
                axis.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5), 1, 1, facecolor=fill, edgecolor="white", linewidth=2
                    )
                )
                axis.text(x, y, label, ha="center", va="center", color=ink, fontsize=9)

    figure.text(
        0.03,
        0.14 / height,
        "Counts show identical sequences / observed prompt pairs. Each slot counts separately."
        "\nA dash means no comparison was reported. R identifies the runtime in the summary.",
        fontsize=8.5,
        color="#425266",
        va="bottom",
    )
    figure.tight_layout(rect=(0.01, 0.48 / height, 0.99, 1 - 0.48 / height))
    return figure


def main() -> None:
    """Read a baseline summary and write its observed agreement counts as a PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--batch-sizes",
        type=parse_batch_sizes,
        default=(),
        help="additional batch columns to show, including unmeasured sizes",
    )
    args = parser.parse_args()
    source = json.loads(args.summary.read_text(encoding="utf-8"))
    figure = agreement_figure(source["comparisons"], args.batch_sizes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, format="png", dpi=160, bbox_inches="tight", pad_inches=0.15)


if __name__ == "__main__":
    main()
