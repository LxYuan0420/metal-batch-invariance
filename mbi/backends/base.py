"""What a generation backend has to do.

It returns one completion per input row, in order. It does not know which row
is the prompt under test.
"""

from __future__ import annotations

from typing import Protocol

from mbi.types import Completion, Sampling


class Backend(Protocol):
    name: str

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        """Generate one completion per prompt."""

    def close(self) -> None:
        """Release a loaded model. Must be safe to call twice."""
