"""Portable inputs shared by the canonical vectors and the kernel test harness."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

# Numerical Recipes 32-bit linear congruential generator.
_MULTIPLIER = 1664525
_INCREMENT = 1013904223
_WORD_MASK = (1 << 32) - 1
_OUTPUT_BLOCK = 8


def lcg(seed: int) -> Iterator[int]:
    """Yield each unsigned state after advancing the generator once."""
    state = seed & _WORD_MASK
    while True:
        state = (_MULTIPLIER * state + _INCREMENT) & _WORD_MASK
        yield state


@dataclass(frozen=True)
class KernelShape:
    m: int
    n: int
    k: int
    group_size: int

    @classmethod
    def aligned(cls, *, rows: int, group_size: int, groups: int, output_blocks: int) -> KernelShape:
        """Build a projection from whole affine groups and eight-wide output blocks."""
        return cls(rows, _OUTPUT_BLOCK * output_blocks, group_size * groups, group_size)


def probe_batch(probe: int, batch_size: int, slot: int) -> list[int]:
    """Place a valid pool ID at a validated physical slot among ordered filler IDs."""
    rows = [i for i in range(batch_size) if i != probe][: batch_size - 1]
    rows.insert(slot, probe)
    return rows
