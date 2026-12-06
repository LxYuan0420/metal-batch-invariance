"""NumPy reference for the invariant reductions.

These are the algorithms the Metal kernels are supposed to match. A row of a
batch is computed by the same loop as that row alone, so the bits match in
float64. Online softmax in fixed chunks matches a single softmax up to
rounding.
"""

from __future__ import annotations

import math

import numpy as np
from mbi.kernels.plan import kv_chunks, tile_spans


def sequential_matmul(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """x is (M, K), weight is (K, N). The sum over K is one sequential loop."""
    rows, k = x.shape
    n = weight.shape[1]
    if weight.shape[0] != k:
        raise ValueError("weight K does not match x")
    out = np.zeros((rows, n), dtype=np.float64)
    for i in range(rows):
        for j in range(n):
            acc = 0.0
            for t in range(k):
                acc += float(x[i, t]) * float(weight[t, j])
            out[i, j] = acc
    return out


def apply_row_tiles(x: np.ndarray, tile: int, op: object) -> np.ndarray:
    """Run `op` on tiles of exactly `tile` rows. `op` maps (tile, K) to (tile, N)."""
    if not callable(op):
        raise TypeError("op must be callable")
    rows = int(x.shape[0])
    spans = tile_spans(rows, tile)
    padded = spans[-1][1]
    work = x
    if padded != rows:
        pad = np.zeros((padded - rows, x.shape[1]), dtype=x.dtype)
        work = np.concatenate([x, pad], axis=0)
    parts = [np.asarray(op(work[start:end]), dtype=np.float64) for start, end in spans]
    return np.concatenate(parts, axis=0)[:rows]


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x * np.reciprocal(np.sqrt(var + eps)) * weight


def softmax_last(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def naive_decode(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """q is (B, H, D), k and v are (B, H, S, D)."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = np.einsum("bhd,bhsd->bhs", q, k) * scale
    weights = softmax_last(scores)
    return np.einsum("bhs,bhsd->bhd", weights, v)


def fixed_split_decode(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    split: int = 512,
) -> np.ndarray:
    """Online softmax over KV chunks of `split`. The chunking ignores batch size."""
    _b, _h, seq, dim = k.shape
    scale = 1.0 / math.sqrt(dim)
    acc = np.zeros_like(q, dtype=np.float64)
    running_max = np.full(q.shape[:-1], -np.inf, dtype=np.float64)
    running_sum = np.zeros(q.shape[:-1], dtype=np.float64)
    for start, end in kv_chunks(seq, split):
        scores = np.einsum("bhd,bhsd->bhs", q, k[:, :, start:end, :]) * scale
        chunk_max = np.max(scores, axis=-1)
        new_max = np.maximum(running_max, chunk_max)
        old_scale = np.exp(running_max - new_max)
        weights = np.exp(scores - new_max[..., None])
        running_sum = running_sum * old_scale + np.sum(weights, axis=-1)
        chunk = v[:, :, start:end, :]
        acc = acc * old_scale[..., None] + np.einsum("bhs,bhsd->bhd", weights, chunk)
        running_max = new_max
    return acc / running_sum[..., None]
