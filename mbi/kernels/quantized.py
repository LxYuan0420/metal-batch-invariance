# SPDX-License-Identifier: MIT
# Provenance: Project fixed-row schedule for quantized MLX projections.

"""Batch-independent strategies for one shared, transposed quantized weight matrix."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Literal, TypeAlias

from .metal_ops import locked_matmul, project
from .plan import SPLIT_K_LANES, tile_spans

__all__ = ["invariant_qmm"]

TileRows: TypeAlias = Literal[16, 32]
DEFAULT_TILE_ROWS: TileRows = 16

# MLX weight-only formats, in (mode, bits per weight, elements per scale) order.
QMM_FORMATS = (
    *(("affine", bits, group) for bits in (1, 2, 3, 4, 5, 6, 8) for group in (32, 64, 128)),
    ("mxfp4", 4, 32),
    ("mxfp8", 8, 32),
    ("nvfp4", 4, 16),
)


def validate_qmm_format(mode: str, bits: int, group_size: int) -> None:
    """Check the packed format independently of the serving startup policy."""
    if (mode, bits, group_size) not in QMM_FORMATS:
        raise ValueError(f"unsupported QMM format {mode}, {bits} bits, group size {group_size}")


def invariant_qmm(
    x: Any,
    w: Any,
    scales: Any,
    biases: Any = None,
    *,
    group_size: int,
    bits: int,
    mode: str = "affine",
    strategy: Literal["padded", "dequant_locked", "split_k"] = "padded",
    tile_rows: int = DEFAULT_TILE_ROWS,
) -> Any:
    """Project x[M,K] with packed w[N,K*bits/32], returning x.dtype[M,N].

    Affine weights use a scale and bias per group. Floating-point formats
    use just an encoded byte scale per group.
    Fix tile_rows for the lifetime of the model, including solo calls. The dense
    alternative materializes dequantized weights and uses a sequential fp32
    reduction. The split_k variant unpacks 4- or 8-bit affine weights in
    registers. Each strategy defines its own singleton reference.
    """
    mx = import_module("mlx.core")
    if strategy not in ("padded", "dequant_locked", "split_k"):
        raise ValueError(f"unknown invariant QMM strategy: {strategy!r}")
    if strategy == "split_k" and (mode != "affine" or bits not in (4, 8)):
        raise ValueError("split_k requires 4- or 8-bit affine weights")
    if tile_rows not in (16, 32):
        raise ValueError("tile_rows must be 16 or 32")
    validate_qmm_format(mode, bits, group_size)
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("expected two matrices x[M,K] and packed w[N,K*bits/32]")
    m, k = x.shape
    n, words = w.shape
    if k % group_size or words != k * bits // 32:
        raise ValueError("packed weight width or group size does not match input K")
    if scales.shape != (n, k // group_size):
        raise ValueError("expected one scale per output and input group")
    if w.dtype != mx.uint32 or x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("expected uint32 packed weights and float16 or bfloat16 inputs")
    if mode == "affine":
        if biases is None or biases.shape != scales.shape:
            raise ValueError("expected one scale and one bias per output and input group")
        if x.dtype != scales.dtype or x.dtype != biases.dtype:
            raise ValueError("activations, scales and biases must share a dtype")
    elif scales.dtype != mx.uint8 or biases is not None:
        raise ValueError(f"{mode} requires uint8 scales and no biases")
    if 0 in (m, n, k):
        return mx.zeros((m, n), dtype=x.dtype)

    if strategy == "split_k":
        return project([x, w, scales, biases], n, SPLIT_K_LANES, bits=bits, group=group_size)

    if strategy == "dequant_locked":
        weight = mx.dequantize(
            w, scales, biases, group_size=group_size, bits=bits, mode=mode, dtype=x.dtype
        )
        return locked_matmul(x, weight.T)

    # Rounding the whole batch up once still lets MLX choose different split-K
    # counts. Fix the physical M on every call, including each complete tile.
    w, scales = mx.contiguous(w), mx.contiguous(scales)
    if biases is not None:
        biases = mx.contiguous(biases)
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
            mode=mode,
        )
        tiles.append(result[:rows])
    return tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=0)
