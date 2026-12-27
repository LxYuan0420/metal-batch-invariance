"""Shapes that change Metal kernel dispatch.

Quantized matmul and dense matmul pick a kernel from the row count M, and
sometimes from K. Attention split-KV, in the vllm-metal decoder, also depends
on how many rows share the step. These lists are the shapes the bench runs.
They do not themselves prove a kernel is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MatmulShape:
    rows: int
    k: int
    n: int
    note: str


@dataclass(frozen=True)
class DecodeShape:
    batch: int
    seq: int
    heads: int
    dim: int
    block_size: int
    note: str


def quant_shapes(*, quick: bool) -> tuple[MatmulShape, ...]:
    rows = (1, 2, 4) if quick else (1, 2, 4, 8, 16, 32, 64)
    width = 64 if quick else 256
    note = "M selects qmv, qmv_wide, or a split-K quant kernel"
    return tuple(MatmulShape(row, width, width, note) for row in rows)


def dense_shapes(*, quick: bool) -> tuple[MatmulShape, ...]:
    width = 64 if quick else 256
    long_k = 128 if quick else 512
    return (
        MatmulShape(1, width, width, "M=1 is the gemv path"),
        MatmulShape(4, width, width, "few rows can select gemv_wide on supported GPUs"),
        MatmulShape(32, width, width, "M=32 probes the tiled GEMM families"),
        MatmulShape(2, long_k, width, "small M and long K can select split-K"),
    )


def decode_shapes(*, quick: bool) -> tuple[DecodeShape, ...]:
    heads = 2 if quick else 4
    dim = 16 if quick else 32
    block = 8 if quick else 16
    seqs = (16, 40) if quick else (64, 128, 640)
    batches = (1, 2) if quick else (1, 2, 4)
    note = "MLX SDPA on gathered KV pages; use --op paged_decode to measure native dispatch"
    shapes: list[DecodeShape] = []
    for batch in batches:
        for seq in seqs:
            shapes.append(DecodeShape(batch, seq, heads, dim, block, note))
    return tuple(shapes)
