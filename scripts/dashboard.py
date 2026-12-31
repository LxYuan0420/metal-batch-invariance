"""Build the two CPU-only charts embedded in the results dashboard."""

from __future__ import annotations

import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

_HISTORY = Path(__file__).resolve().parents[1] / "results/history/m2-max.json"
_INK = "#172c45"
_TEAL = "#08776d"
_CLAY = "#b44727"


def _bars(
    ax: Axes, labels: list[str], values: list[float], title: str, color: str, fmt: str
) -> None:
    """Draw a zero-based comparison with a direct label even for zero values."""
    bars = ax.barh(range(len(labels)), values, height=0.54, color=color)
    ax.set_yticks(range(len(labels)), labels, fontsize=11, color=_INK)
    ax.yaxis.set_inverted(True)
    ax.set_xlim(0, (max(values) or 1) * 1.35)
    ax.tick_params(length=0, pad=9)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.axvline(0, color="#b1c0cb", linewidth=1.2)
    ax.set_title(title, loc="left", pad=10, color=_INK, fontsize=11, weight="bold")
    ax.bar_label(bars, fmt=fmt, padding=6, color=_INK, fontsize=11)


def _image(figure: Figure, description: str) -> str:
    """Keep build artifacts in the site and out of the source tree."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=170, facecolor="white")
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="{description}" src="data:image/png;base64,{encoded}">'


def render(markdown: str) -> str:
    """Keep baseline placements separate from paired batch-32 worker measurements."""
    history = json.loads(_HISTORY.read_text(encoding="utf-8"))
    workers = history["workers"]
    schedules = [row["name"] for row in workers]
    (prompts,) = {row["pairs"] for row in workers}
    costs = Figure(figsize=(9, 2.1), layout="constrained")
    drift, time = costs.subplots(ncols=2, sharey=True)
    _bars(
        drift,
        schedules,
        [r["pairs"] - r["matches"] for r in workers],
        f"Answers changed out of {prompts}",
        _CLAY,
        "%d",
    )
    _bars(
        time, schedules, [r["time_vs_stock"] for r in workers], "Time vs stock", _TEAL, "%.3f\u00d7"
    )
    checkpoints = history["baseline"]["checkpoints"]
    sweep = Figure(figsize=(9, 4.2), layout="constrained")
    _bars(
        sweep.subplots(),
        [f"{r['model']}   {r['weights']}" for r in checkpoints],
        [100 * (r["pairs"] - r["matches"]) / r["pairs"] for r in checkpoints],
        "Changed answers by checkpoint",
        _CLAY,
        "%.2f%%",
    )
    table = [
        "| UTC | Schedule | Same as solo | Changed solo vs stock | Batch time |",
        "| --- | --- | ---: | ---: | ---: |",
        *(
            f"| {row['recorded_at'][:16].replace('T', ' ')} | {row['name']} | "
            f"{row['matches']}/{row['pairs']} | {row['changed_solo']}/{row['pairs']} | "
            f"{row['seconds']:.2f} s |"
            for row in workers
        ),
    ]
    return markdown.replace(
        "<!-- workers -->",
        _image(costs, "Batch-32 answer changes and time relative to stock")
        + "\n\n"
        + "\n".join(table),
    ).replace(
        "<!-- baseline -->", _image(sweep, "Share of placements with changed tokens by checkpoint")
    )
