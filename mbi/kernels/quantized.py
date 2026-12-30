# SPDX-License-Identifier: MIT
# Provenance: Project fixed-row schedule for affine MLX projections.

"""Batch-independent strategies for one shared, transposed affine weight matrix."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Literal, TypeAlias

from .metal_ops import locked_matmul
from .plan import tile_spans

__all__ = ["invariant_qmm"]

TileRows: TypeAlias = Literal[16, 32]
DEFAULT_TILE_ROWS: TileRows = 16


def validate_affine_format(group_size: int, bits: int) -> None:
    """Check a checkpoint's affine format without submitting a projection."""
    if bits not in (4, 8) or group_size not in (32, 64, 128):
        raise ValueError("affine QMM requires 4 or 8 bits and group size 32, 64 or 128")


def invariant_qmm(
    x: Any,
    w: Any,
    scales: Any,
    biases: Any,
    *,
    group_size: int,
    bits: int,
    strategy: Literal["padded", "dequant_locked"] = "padded",
    tile_rows: int = DEFAULT_TILE_ROWS,
) -> Any:
    """Project x[M,K] with affine packed w[N,K*bits/32], returning x.dtype[M,N].

    Fix tile_rows for the lifetime of the model, including solo calls. The dense
    alternative materializes dequantized weights and uses a sequential fp32
    reduction. Each strategy defines its own singleton reference.
    """
    mx = import_module("mlx.core")
    if strategy not in ("padded", "dequant_locked"):
        raise ValueError(f"unknown invariant QMM strategy: {strategy!r}")
    if tile_rows not in (16, 32):
        raise ValueError("tile_rows must be 16 or 32")
    validate_affine_format(group_size, bits)
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("expected two matrices x[M,K] and packed w[N,K*bits/32]")
    m, k = x.shape
    n, words = w.shape
    if k % group_size or words != k * bits // 32:
        raise ValueError("packed weight width or group size does not match input K")
    if scales.shape != (n, k // group_size) or biases.shape != scales.shape:
        raise ValueError("expected one scale and one bias per output and input group")
    if w.dtype != mx.uint32 or x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("expected uint32 packed weights and float16 or bfloat16 inputs")
    if x.dtype != scales.dtype or x.dtype != biases.dtype:
        raise ValueError("activations, scales and biases must share a dtype")
    if 0 in (m, n, k):
        return mx.zeros((m, n), dtype=x.dtype)

    if strategy == "dequant_locked":
        weight = mx.dequantize(w, scales, biases, group_size=group_size, bits=bits)
        return locked_matmul(x, weight.T)

    # Rounding the whole batch up once still lets MLX choose different split-K
    # counts. Fix the physical M on every call, including each complete tile.
    w, scales, biases = mx.contiguous(w), mx.contiguous(scales), mx.contiguous(biases)
    tiles = []
    for start, stop in tile_spans(m, tile_rows):
        block = x[start:stop]
        rows = block.shape[0]
        if rows < tile_rows:
            block = mx.pad(block, ((0, tile_rows - rows), (0, 0)))
        result = mx.quantized_matmul(
            mx.contiguous(block),
            w,
            scales,
            biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        tiles.append(result[:rows])
    return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=0)
