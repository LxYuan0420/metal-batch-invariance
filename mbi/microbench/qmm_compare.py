"""Bitwise comparison of a quantized matmul probe against its single-row output."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from mbi.microbench.qmm_dispatch import QmmRuntime


@dataclass(frozen=True)
class QmmCase:
    k: int
    n: int
    bits: int
    group_size: int
    dtype: str


@dataclass(frozen=True)
class QmmRow:
    m: int
    slots: tuple[int, ...]
    mismatches: tuple[int, ...]


def compare_probe(
    m: int, slots: tuple[int, ...], expected: np.ndarray, actual: np.ndarray
) -> QmmRow:
    """Count unequal output words in each selected row, including sign bits on zero."""
    if expected.dtype.kind != "u" or actual.dtype != expected.dtype:
        raise ValueError("probe outputs must use matching unsigned word dtypes")
    if expected.ndim != 1 or actual.shape != (len(slots), expected.size):
        raise ValueError("expected one reference vector and one output vector per probe slot")
    counts = np.count_nonzero(actual != expected, axis=1)
    return QmmRow(m, slots, tuple(int(count) for count in counts))


@dataclass(frozen=True)
class QmmSeries:
    case: QmmCase
    vector_limit: int | None
    rows: tuple[QmmRow, ...]

    def mismatch_fraction(self, row: QmmRow) -> float:
        """Fraction of output words that differ over the distinct probe slots at M."""
        return sum(row.mismatches) / (len(row.slots) * self.case.n)

    def summary(self) -> dict[str, object]:
        """Render measured equality alongside the source-predicted dispatch boundary."""
        equal = {row.m for row in self.rows if not any(row.mismatches)}
        first = min((row.m for row in self.rows if row.m not in equal), default=None)
        at_limit = None
        if first is not None and self.vector_limit is not None:
            if first < self.vector_limit or self.vector_limit in equal:
                at_limit = False
            elif first == self.vector_limit and all(m in equal for m in range(1, first)):
                at_limit = True
        return {
            **asdict(self.case),
            "first_divergent_M": first,
            "bitwise_equal_M": sorted(equal),
            "predicted_vector_limit": self.vector_limit,
            "first_divergence_at_vector_limit": at_limit,
            "measurements": [
                {**asdict(row), "mismatch_fraction": self.mismatch_fraction(row)}
                for row in self.rows
            ],
        }


@dataclass(frozen=True)
class QmmStudy:
    runtime: QmmRuntime
    series: tuple[QmmSeries, ...]
    input_seed: int
    weight_seed: int

    def summary(self) -> dict[str, object]:
        """Report one table per weight format, output dtype and matrix shape."""
        return {
            "op": "quantized_matmul",
            "reference_M": 1,
            "probe_layout": "one_probe_per_call",
            "input_seed": self.input_seed,
            "weight_seed": self.weight_seed,
            "runtime": asdict(self.runtime),
            "series": [series.summary() for series in self.series],
        }
