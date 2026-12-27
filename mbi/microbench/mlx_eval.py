"""Run the stock MLX operators. This file executes only on Apple Silicon.

The comparisons are row versus the same row run alone. A failure here is the
dispatch bug. A pass means that shape happened to be stable on this chip and
this MLX build; it is not a proof about other shapes.
"""

from __future__ import annotations

import importlib
import math
import time
from typing import Any

import numpy as np

from mbi.microbench.cases import DecodeShape, MatmulShape, decode_shapes, dense_shapes, quant_shapes
from mbi.microbench.results import BenchRow, timing_stats


def output_bits(mx: Any, output: Any) -> Any:
    """Materialize the whole projection before exposing its stored output words."""
    mx.eval(output)
    words = {mx.float16: mx.uint16, mx.bfloat16: mx.uint16, mx.float32: mx.uint32}
    return output.view(words[output.dtype])


def evaluate(*, quick: bool, repeats: int) -> tuple[BenchRow, ...]:
    mx = importlib.import_module("mlx.core")
    mx.random.seed(0)
    rows: list[BenchRow] = []
    for shape in quant_shapes(quick=quick):
        rows.append(_quant(mx, shape, repeats))
    for shape in dense_shapes(quick=quick):
        rows.append(_dense(mx, shape, repeats))
    for shape in decode_shapes(quick=quick):
        rows.append(_decode(mx, shape, repeats))
    return tuple(rows)


def _quant(mx: object, shape: MatmulShape, repeats: int) -> BenchRow:
    weight = _uniform(mx, (shape.n, shape.k))
    packed = _quantize(mx, weight)
    x = _uniform(mx, (shape.rows, shape.k))

    def call(mat: object) -> object:
        return _qmm(mx, mat, packed)

    return _row_row(mx, "quantized_matmul", _matmul_shape(shape), shape.note, x, call, repeats)


def _dense(mx: object, shape: MatmulShape, repeats: int) -> BenchRow:
    weight = _uniform(mx, (shape.n, shape.k))
    x = _uniform(mx, (shape.rows, shape.k))

    def call(mat: object) -> object:
        return _matmul(mx, mat, _transpose(mx, weight))

    return _row_row(mx, "dense_matmul", _matmul_shape(shape), shape.note, x, call, repeats)


def _decode(mx: object, shape: DecodeShape, repeats: int) -> BenchRow:
    rng = np.random.default_rng(shape.batch * 1000 + shape.seq)
    q = rng.standard_normal((shape.batch, shape.heads, 1, shape.dim), dtype=np.float32)
    k = rng.standard_normal((shape.batch, shape.heads, shape.seq, shape.dim), dtype=np.float32)
    v = rng.standard_normal((shape.batch, shape.heads, shape.seq, shape.dim), dtype=np.float32)
    gathered_k, gathered_v = _page_and_gather(k, v, shape.block_size)
    scale = 1.0 / math.sqrt(shape.dim)

    def batched() -> object:
        return _sdpa(mx, _as_mx(mx, q), _as_mx(mx, gathered_k), _as_mx(mx, gathered_v), scale)

    _eval(mx, batched())
    median, stdev = _time(mx, batched, repeats)
    full = _to_numpy(mx, batched())
    equal = True
    for index in range(shape.batch):
        solo = _to_numpy(
            mx,
            _sdpa(
                mx,
                _as_mx(mx, q[index : index + 1]),
                _as_mx(mx, gathered_k[index : index + 1]),
                _as_mx(mx, gathered_v[index : index + 1]),
                scale,
            ),
        )
        if full[index : index + 1].tobytes() != solo.tobytes():
            equal = False
    label = f"B={shape.batch},S={shape.seq},H={shape.heads},D={shape.dim}"
    return BenchRow("paged_decode", label, shape.note, equal, median, stdev, repeats)


def _row_row(
    mx: object,
    op: str,
    label: str,
    note: str,
    x: object,
    call: object,
    repeats: int,
) -> BenchRow:
    if not callable(call):
        raise RuntimeError("operator call is not callable")
    _eval(mx, call(x))
    median, stdev = _time(mx, lambda: call(x), repeats)
    full = _to_numpy(mx, call(x))
    equal = True
    rows = int(full.shape[0])
    for index in range(rows):
        solo = _to_numpy(mx, call(_slice_row(mx, x, index)))
        if full[index : index + 1].tobytes() != solo.tobytes():
            equal = False
    return BenchRow(op, label, note, equal, median, stdev, repeats)


def _time(mx: object, fn: object, repeats: int) -> tuple[float, float]:
    if not callable(fn):
        raise RuntimeError("timed call is not callable")
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        _eval(mx, fn())
        samples.append((time.perf_counter() - started) * 1000.0)
    return timing_stats(samples)


def _page_and_gather(k: np.ndarray, v: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    batch, heads, seq, dim = k.shape
    if seq % block != 0:
        raise ValueError("sequence length is not a multiple of the block size")
    blocks = seq // block
    cache_k = np.zeros((batch * blocks, block, heads, dim), dtype=np.float32)
    cache_v = np.zeros_like(cache_k)
    tables = np.zeros((batch, blocks), dtype=np.int32)
    for row in range(batch):
        for blk in range(blocks):
            phys = row * blocks + blk
            tables[row, blk] = phys
            start = blk * block
            # (block, heads, dim) from (heads, block, dim)
            cache_k[phys] = np.transpose(k[row, :, start : start + block, :], (1, 0, 2))
            cache_v[phys] = np.transpose(v[row, :, start : start + block, :], (1, 0, 2))
    out_k = np.zeros_like(k)
    out_v = np.zeros_like(v)
    for row in range(batch):
        for token in range(seq):
            phys = int(tables[row, token // block])
            within = token % block
            out_k[row, :, token, :] = cache_k[phys, within]
            out_v[row, :, token, :] = cache_v[phys, within]
    return out_k, out_v


def _attr(value: object, name: str) -> object:
    return getattr(value, name)


def _call(fn: object, *args: object, **kwargs: object) -> object:
    if not callable(fn):
        raise RuntimeError("MLX entry point is not callable")
    return fn(*args, **kwargs)


def _uniform(mx: object, shape: tuple[int, ...]) -> object:
    return _call(_attr(_attr(mx, "random"), "uniform"), shape=shape)


def _quantize(mx: object, weight: object) -> tuple[object, object, object | None]:
    packed = _call(_attr(mx, "quantize"), weight, group_size=64, bits=4, mode="affine")
    if not isinstance(packed, (tuple, list)) or len(packed) < 2:
        kind = type(packed).__name__
        raise RuntimeError(f"mx.quantize did not return weights and scales (got {kind})")
    biases = packed[2] if len(packed) > 2 else None
    return packed[0], packed[1], biases


def _qmm(mx: object, mat: object, packed: tuple[object, object, object | None]) -> object:
    weight, scales, biases = packed
    return _call(
        _attr(mx, "quantized_matmul"),
        mat,
        weight,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=64,
        bits=4,
    )


def _matmul(mx: object, left: object, right: object) -> object:
    return _call(getattr(left, "__matmul__", None), right)


def _transpose(mx: object, weight: object) -> object:
    return _attr(weight, "T")


def _sdpa(mx: object, q: object, k: object, v: object, scale: float) -> object:
    fast = _attr(mx, "fast")
    return _call(_attr(fast, "scaled_dot_product_attention"), q, k, v, scale=scale)


def _as_mx(mx: object, value: np.ndarray) -> object:
    return _call(_attr(mx, "array"), value)


def _eval(mx: object, value: object) -> None:
    _call(_attr(mx, "eval"), value)


def _to_numpy(mx: object, value: object) -> np.ndarray:
    _eval(mx, value)
    return np.array(value, copy=True)


def _slice_row(mx: object, value: object, index: int) -> object:
    return _call(getattr(value, "__getitem__", None), slice(index, index + 1))


def _matmul_shape(shape: MatmulShape) -> str:
    return f"M={shape.rows},K={shape.k},N={shape.n}"
