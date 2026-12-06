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


class FakeLayerSource:
    """Hidden states that move at one block when the prompt is not alone."""

    def __init__(self, *, n_layers: int = 4, diverge_at: int = 1) -> None:
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not 0 <= diverge_at < n_layers:
            raise ValueError("diverge_at is outside the stack")
        self.n_layers = n_layers
        self.diverge_at = diverge_at

    def capture(self, prompts: Sequence[str]) -> tuple[tuple[LayerActivation, ...], ...]:
        if not prompts:
            raise ValueError("no prompts")
        rows: list[tuple[LayerActivation, ...]] = []
        batched = len(prompts) > 1
        for _prompt in prompts:
            layers = []
            for index in range(self.n_layers):
                value = float(index)
                if batched and index == self.diverge_at:
                    value += 1.0
                layers.append(LayerActivation(f"layer.{index}", index, (value,)))
            rows.append(tuple(layers))
        return tuple(rows)


def _max_abs(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return float("inf")
    if not left:
        return 0.0
    return max(abs(a - b) for a, b in zip(left, right, strict=True))
