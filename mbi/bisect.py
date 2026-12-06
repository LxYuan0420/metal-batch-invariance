"""First transformer block whose hidden state moves past a tolerance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class LayerActivation:
    name: str
    index: int
    values: tuple[float, ...]


def first_diverging_layer(
    left: Sequence[LayerActivation],
    right: Sequence[LayerActivation],
    *,
    tol: float,
) -> int | None:
    if tol < 0:
        raise ValueError("tolerance must be >= 0")
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index].index != right[index].index:
            return index
        if _max_abs(left[index].values, right[index].values) > tol:
            return index
    if len(left) != len(right):
        return limit
    return None


def _max_abs(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return float("inf")
    if not left:
        return 0.0
    return max(abs(a - b) for a, b in zip(left, right, strict=True))
