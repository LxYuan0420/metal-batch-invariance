"""Evaluate paired latency limits only when both modes completed the same work."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mbi.perf import PerfRun
    from mbi.perf_stats import Slowdown

Verdict = Literal["pass", "exceeded", "inconclusive", "incomplete"]
EXCEEDED = 3
UNRESOLVED = 4


@dataclass(frozen=True)
class Budget:
    """Maximum median on/off ratios for generation and worker projections."""

    generation: float
    qmm_tile32: float

    @classmethod
    def read(cls, path: Path) -> Budget:
        """Reject a missing limit or misspelled key before starting a benchmark."""
        with path.open("rb") as stream:
            limits = tomllib.load(stream)
        if limits.keys() != {"generation", "qmm_tile32"}:
            raise ValueError("budget requires exactly generation and qmm_tile32")
        for name, value in limits.items():
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive ratio")
        return cls(**limits)

    def generation_checks(self, run: PerfRun) -> dict[int, Verdict]:
        """A shorter decode may appear faster even if each step costs more."""
        incomplete = {
            mode.batch_size
            for mode in run.modes
            if any(
                t.output_tokens != mode.batch_size * run.sampling.max_tokens for t in mode.trials
            )
        }
        return {
            row.batch_size: (
                "incomplete"
                if row.batch_size in incomplete
                else assess(row.slowdown, self.generation)
            )
            for row in run.comparisons
        }


def assess(result: Slowdown, limit: float) -> Verdict:
    """A sustained regression puts even the lower 95% endpoint above the limit."""
    if result.ci_low > limit:
        return "exceeded"
    if result.ci_high <= limit:
        return "pass"
    return "inconclusive"


def exit_code(verdicts: Collection[Verdict]) -> int:
    """Keep measured regressions distinct from missing or inconclusive evidence."""
    if "exceeded" in verdicts:
        return EXCEEDED
    if not verdicts or any(verdict != "pass" for verdict in verdicts):
        return UNRESOLVED
    return 0
