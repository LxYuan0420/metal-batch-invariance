"""Render the training log as a standalone SVG without a plotting dependency."""

from collections.abc import Sequence
from math import fsum


def render_chart(reward: Sequence[float], stock: Sequence[float], matched: Sequence[float]) -> str:
    """Plot rewards and maximum absolute importance-ratio deviations by training step."""
    count = len(reward)
    if not count or len(stock) != count or len(matched) != count:
        raise ValueError("expected one reward and two ratio deviations per step")
    window = min(20, count)
    trend = []
    for end in range(1, count + 1):
        recent = reward[max(0, end - window) : end]
        trend.append(fsum(recent) / len(recent))

    left, width, height = 88, 760, 134
    first_key, second_key = 490, 640
    raw, mean, off, on = "#95accb", "#204892", "#b64a14", "#007562"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 476" role="img">',
        "<title>Reward and importance-ratio drift during training</title>",
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="sans-serif" font-size="14" fill="#21334a">',
    ]

    def x(index: int) -> float:
        return left + width * (index / (count - 1) if count > 1 else 0.5)

    def axes(top: int, title: str, maximum: float) -> None:
        svg.append(f'<text x="24" y="{top - 24}" font-size="19" font-weight="bold">{title}</text>')
        for fraction in (0, 0.5, 1):
            y = top + height * (1 - fraction)
            svg.append(f'<path d="M{left} {y:g}h{width}" stroke="#d9e0e8"/>')
            label = f"{maximum * fraction:.3g}"
            svg.append(f'<text x="{left - 12}" y="{y + 5:g}" text-anchor="end">{label}</text>')
        for i in sorted({max(0, round(k * count / 4) - 1) for k in range(5)}):
            svg.append(
                f'<text x="{x(i):.2f}" y="{top + height + 23}" text-anchor="middle">{i + 1}</text>'
            )

    def series(
        top: int,
        maximum: float,
        values: Sequence[float],
        color: str,
        label: str,
        key: int,
        line: int,
        dashed: bool = False,
    ) -> None:
        style = f'stroke="{color}" stroke-width="{line}" stroke-linejoin="round" fill="none"'
        if dashed:
            style += ' stroke-dasharray="7 4"'
        svg.append(f'<path d="M{key} {top - 29}h28" {style}/>')
        svg.append(f'<text x="{key + 36}" y="{top - 24}">{label}</text>')
        points = " ".join(
            f"{x(i):.2f},{top + height * (1 - value / maximum):.2f}"
            for i, value in enumerate(values)
        )
        if count == 1:
            cx, cy = points.split(",")
            radius = 6 if key == first_key else 3
            svg.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{color}"/>')
        else:
            svg.append(f'<polyline points="{points}" {style}/>')

    reward_top, drift_top = 60, 278
    axes(reward_top, "Reward", 1.0)
    series(reward_top, 1.0, reward, raw, "Each step", first_key, 2)
    series(reward_top, 1.0, trend, mean, f"{window}-step trailing mean", second_key, 3)

    maximum = max(max(stock), max(matched)) or 0.01
    axes(drift_top, "Maximum |ratio - 1|", maximum)
    series(drift_top, maximum, stock, off, "Stock", first_key, 3)
    series(drift_top, maximum, matched, on, "Matched", second_key, 2, dashed=True)
    svg.extend(
        ['<text x="468" y="462" text-anchor="middle">Training step</text>', "</g>", "</svg>"]
    )
    return "\n".join(svg) + "\n"
