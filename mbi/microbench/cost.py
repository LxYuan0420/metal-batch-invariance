"""Predict the latency change of a cached decode step from measured projections."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import median
from typing import Any

from mbi.microbench.paired import PairedLatency


@dataclass(frozen=True)
class ProjectionShape:
    """Projection of B rows from width K to N, including any output bias."""

    op: str
    k: int
    n: int
    dtype: str
    bias: bool
    bits: int | None
    group_size: int | None
    mode: str | None = None


@dataclass(frozen=True)
class ProjectionCost:
    """Amortized call timings for each shape and its observed use in each layer."""

    shape: ProjectionShape
    calls_by_layer: dict[str, int]
    timing: PairedLatency

    @property
    def calls(self) -> int:
        return sum(self.calls_by_layer.values())


@dataclass(frozen=True)
class CostCell:
    """Compare a complete MLX-LM decode step with the projected change at this batch."""

    batch_size: int
    projections: tuple[ProjectionCost, ...]
    step: PairedLatency

    @property
    def predicted_ms(self) -> float:
        """Replace the projection costs in the measured stock step, holding other work fixed."""
        delta = sum(p.calls * p.timing.median_delta_ms for p in self.projections)
        return median(self.step.stock_ms) + delta

    @property
    def predicted_ratio(self) -> float:
        return self.predicted_ms / median(self.step.stock_ms)

    @property
    def measured_ratio(self) -> float:
        return self.step.median_ratio

    @property
    def residual_ratio(self) -> float:
        return self.measured_ratio - self.predicted_ratio

    def report(self) -> dict[str, Any]:
        """Include raw paired samples and the per-layer projection sums in batch milliseconds."""
        layers: dict[str, dict[str, float]] = {}
        for projection in self.projections:
            stock = median(projection.timing.stock_ms)
            fixed = median(projection.timing.fixed_ms)
            for layer, count in projection.calls_by_layer.items():
                row = layers.setdefault(layer, {"stock_ms": 0.0, "fixed_ms": 0.0})
                row["stock_ms"] += count * stock
                row["fixed_ms"] += count * fixed
        return {
            **asdict(self),
            "layer_projections": layers,
            "predicted_ms": self.predicted_ms,
            "predicted_ms_per_token": self.predicted_ms / self.batch_size,
            "fixed_ms_per_token": median(self.step.fixed_ms) / self.batch_size,
            "predicted_ratio": self.predicted_ratio,
            "measured_ratio": self.measured_ratio,
            "residual_ratio": self.residual_ratio,
        }
