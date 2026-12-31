"""Recompute the learning curve and per-step ratio errors from sampled actions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from examples.rl.chart import render_chart

DIGITS = range(2, 10)  # Keep the two answer tokens out of the operands.


@dataclass(frozen=True)
class Report:
    summary: str
    csv: str
    chart: str
    exact: bool


def report(run: dict[str, Any]) -> Report:
    """Use the same actions and sampling probabilities as the policy loss."""
    count = run["config"]["steps"]
    size = run["config"]["group_size"]
    if count < 1 or size < 2 or len(run["steps"]) != count:
        raise ValueError("incomplete training run")
    rewards: list[float] = []
    errors: dict[str, list[float]] = {"stock": [], "matched": []}
    exact = dict.fromkeys(errors, 0)
    rows = ["step,reward,stock_max_abs_ratio_error,matched_max_abs_ratio_error"]
    for step, row in enumerate(run["steps"], 1):
        actions, digit = row["actions"], row["digit"]
        if row["step"] != step or type(digit) is not int or digit not in DIGITS:
            raise ValueError(f"expected the training prompt for step {step}")
        if len(actions) != size or any(type(x) is not int or x not in (0, 1) for x in actions):
            raise ValueError(f"step {step} needs {size} binary actions")
        rewards.append(sum(x == digit % 2 for x in actions) / size)
        for name in ("sampler", *errors):
            scores = row[name]
            if len(scores) != size or any(
                type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in scores
            ):
                raise ValueError(f"step {step} needs one finite {name} logprob per action")
        for name, series in errors.items():
            gaps = []
            for old, new in zip(row["sampler"], row[name], strict=True):
                exact[name] += float(old).hex() == float(new).hex()
                gaps.append(abs(math.expm1(new - old)))
            series.append(max(gaps))
        rows.append(f"{step},{rewards[-1]},{errors['stock'][-1]},{errors['matched'][-1]}")

    window = min(40, count)
    start = math.fsum(rewards[:window]) / window
    end = math.fsum(rewards[-window:]) / window
    lines = [f"Mean reward (first and last {window} steps)  {start:.2%} / {end:.2%}"]
    for name, series in errors.items():
        lines.append(
            f"{name:7} {exact[name]}/{count * size} exact logprobs, "
            f"max |ratio - 1| {max(series):.9g}"
        )
    return Report(
        "\n".join(lines),
        "\n".join(rows) + "\n",
        render_chart(rewards, errors["stock"], errors["matched"]),
        exact["matched"] == count * size,
    )
