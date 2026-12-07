"""What a generation backend has to do.

It returns one completion per input row, in order. It does not know which row
is the prompt under test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from mbi.manifest import EngineManifest
from mbi.types import Completion, Generation, Sampling


class Backend(Protocol):
    name: str

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        """Generate one completion per prompt."""

    def close(self) -> None:
        """Release a loaded model. Must be safe to call twice."""


@runtime_checkable
class PreparesSweep(Protocol):
    def prepare(self, batch_size: int, sampling: Sampling) -> None:
        """Initialize the backend before measuring the first generation."""


@runtime_checkable
class ReportsEngine(Protocol):
    def engine_manifest(self, records: Sequence[Generation], sampling: Sampling) -> EngineManifest:
        """Describe the initialized engine and any gaps in this sweep's measurements."""
