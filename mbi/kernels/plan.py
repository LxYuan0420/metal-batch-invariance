# SPDX-License-Identifier: MIT
# Provenance: Project fixed-tile and KV-chunk reference from caa262d.

"""Where a batch-invariant implementation is allowed to look.

A tile always has the same row count, including the last tile, which is
zero-padded. A KV split always has the same chunk size. Neither function
reads the batch size.
"""

from __future__ import annotations

__all__ = ["kv_chunks", "tile_spans"]

# One Apple GPU SIMD group owns a dot product, independent of the batch and chip.
SPLIT_K_LANES = 32


def tile_spans(rows: int, tile: int) -> tuple[tuple[int, int], ...]:
    """Return half-open row tiles, padding only the last tile to its full width."""
    if rows < 1 or tile < 1:
        raise ValueError("rows and tile must be >= 1")
    padded = rows + (tile - rows % tile) % tile
    return tuple((start, start + tile) for start in range(0, padded, tile))


def kv_chunks(seq_len: int, split: int) -> tuple[tuple[int, int], ...]:
    """Return half-open KV chunks, stopping at the last valid token."""
    if seq_len < 1 or split < 1:
        raise ValueError("sequence length and split must be >= 1")
    return tuple((start, min(start + split, seq_len)) for start in range(0, seq_len, split))
