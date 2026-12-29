"""What a generation backend has to do.

It returns one completion per input row, in order. It does not know which row
is the prompt under test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from mbi.manifest import EngineManifest, FakeManifest, HttpManifest, InvariantManifest
from mbi.types import Generation, ObservedCompletion, Sampling


def batch_size(prompts: list[str]) -> int:
    """Return the number of generation rows, rejecting an empty request."""
    if not prompts:
        raise ValueError("generation requires at least one prompt")
    return len(prompts)


class Backend(Protocol):
    name: str

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[ObservedCompletion, ...]:
        """Generate one completion per prompt in input order. Reject an empty list."""

    def close(self) -> None:
        """Release a loaded model. Must be safe to call twice."""


@runtime_checkable
class PreparesSweep(Protocol):
    def prepare(self, batch_size: int, sampling: Sampling) -> None:
        """Initialize the backend before measuring the first generation."""


@runtime_checkable
class ReportsInvariant(Protocol):
    def invariant_manifest(self) -> InvariantManifest:
        """Describe the effective mode, including model-local replacements."""


@runtime_checkable
class ReportsEngine(Protocol):
    def engine_manifest(self, records: Sequence[Generation], sampling: Sampling) -> EngineManifest:
        """Describe the initialized engine and any gaps in this sweep's measurements."""


@runtime_checkable
class ReportsFake(Protocol):
    def fake_manifest(self) -> FakeManifest:
        """Describe synthetic divergence settings for replay."""


@runtime_checkable
class ReportsHttp(Protocol):
    def http_manifest(self) -> HttpManifest:
        """Record client settings and server observations for this run."""
