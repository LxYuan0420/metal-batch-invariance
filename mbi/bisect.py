"""First transformer block whose hidden state moves past a tolerance."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mbi.op_taps import OpVector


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


@dataclass(frozen=True)
class OpComparison:
    name: str
    dtype: str
    bitwise_equal: bool
    max_abs_diff: float


def compare_ops(solo: Sequence[OpVector], grouped: Sequence[OpVector]) -> tuple[OpComparison, ...]:
    """Compare native words and numerical distance in the order the modules ran."""
    if len(solo) != len(grouped) or not solo:
        raise ValueError("solo and batched traces must have the same nonzero number of ops")
    result = []
    for left, right in zip(solo, grouped, strict=True):
        if (left.name, left.dtype, len(left.values)) != (
            right.name,
            right.dtype,
            len(right.values),
        ):
            raise ValueError(f"incompatible solo and batched traces at {left.name} / {right.name}")
        pairs = zip(left.values, right.values, strict=True)
        distances = (abs(a - b) for a, b in pairs)
        maximum = 0.0
        for distance in distances:
            if not math.isfinite(distance):
                raise ValueError(f"non-finite activation at {left.name}")
            maximum = max(maximum, distance)
        result.append(OpComparison(left.name, left.dtype, left.words == right.words, maximum))
    return tuple(result)
