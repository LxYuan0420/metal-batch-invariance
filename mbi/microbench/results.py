"""What one operator measurement records.

`bitwise_equal` is the row-wise comparison against the same row run alone.
Timings are milliseconds of the batched call after the caller has warmed up.
No number in this module is a published benchmark; it is the schema.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchRow:
    op: str
    shape: str
    note: str
    bitwise_equal: bool
    median_ms: float
    stdev_ms: float
    repeats: int

    def __post_init__(self) -> None:
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if self.median_ms < 0 or self.stdev_ms < 0:
            raise ValueError("timings must be >= 0")


def timing_stats(samples_ms: Sequence[float]) -> tuple[float, float]:
    if not samples_ms:
        raise ValueError("no timing samples")
    if any(sample < 0 for sample in samples_ms):
        raise ValueError("timing sample is negative")
    median = float(statistics.median(samples_ms))
    stdev = float(statistics.pstdev(samples_ms)) if len(samples_ms) > 1 else 0.0
    return median, stdev


def write_rows(path: Path, rows: Sequence[BenchRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "op": row.op,
            "shape": row.shape,
            "note": row.note,
            "bitwise_equal": row.bitwise_equal,
            "median_ms": row.median_ms,
            "stdev_ms": row.stdev_ms,
            "repeats": row.repeats,
        }
        for row in rows
    ]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
