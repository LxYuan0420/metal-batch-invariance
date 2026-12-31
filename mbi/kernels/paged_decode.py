# SPDX-License-Identifier: MIT
# Provenance: Project implementation of fixed-partition online softmax over paged KV.

"""One-token grouped-query attention with a per-request reduction order."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any

__all__ = ["fixed_paged_decode"]

_CHUNK = 512
_SIMD_WIDTH = 32
_GROUPS = 8  # Each SIMD group streams at most 64 tokens.
_THREADS = _GROUPS * _SIMD_WIDTH
_STATS = 2  # Maximum logit and exponential sum, following the D numerator channels.

_PARTIALS = """
    // Adjacent query heads share a KV page in grouped-query attention.
    const uint head = threadgroup_position_in_grid.x;
    const uint part = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const int length = lengths[row * lengths_strides[0]];
    if (length <= 0) return;
    // Anchor the reduction at the first visible token, even inside a page.
    const uint first = uint(max(length - window, 0));
    const uint start = first + part * CHUNK;
    // Only live partitions are read by the merge. All threads exit together.
    if (start >= uint(length)) return;
    const uint end = min(start + CHUNK, uint(length));
    const uint kv_head = head / (query_shape[1] / keys_shape[2]);
    const size_t q_head = size_t(row) * query_shape[1] + head;
    const size_t dst = (q_head * threadgroups_per_grid.y + part) * (D + 2);
    constexpr uint channels = D / WIDTH;

    const auto q_base = row * query_strides[0] + head * query_strides[1];
    float q[channels];
    float numerator[channels] = {};
    for (uint i = 0; i < channels; ++i) {
        q[i] = float(query[q_base + (i * WIDTH + lane) * query_strides[2]]);
    }
    float peak = -INFINITY;
    float mass = 0.0f;
    for (uint token = start + group; token < end; token += GROUPS) {
        const uint logical = token / BLOCK;
        const int page = logical < uint(tables_shape[1])
            ? tables[row * tables_strides[0] + logical * tables_strides[1]] : -1;
        // A stale active mapping must never become an out-of-bounds cache read.
        if (page < 0 || page >= keys_shape[0]) {
            mass = NAN;
            break;
        }
        // K and V can be views into a shared allocation with distinct strides.
        const uint slot = token % BLOCK;
        const auto k_base = page * keys_strides[0] + slot * keys_strides[1]
                          + kv_head * keys_strides[2];
        const auto v_base = page * values_strides[0] + slot * values_strides[1]
                          + kv_head * values_strides[2];
        float dot = 0.0f;
        for (uint i = 0; i < channels; ++i) {
            dot = fma(q[i], float(keys[k_base + (i * WIDTH + lane) * keys_strides[3]]), dot);
        }
        if constexpr (CANONICAL_TREE) {
            // All lanes consume the score. The XOR butterfly gives each
            // lane the split-K tree's sum without a separate broadcast.
            for (ushort step = WIDTH / 2; step > 0; step >>= 1) {
                dot += simd_shuffle_xor(dot, step);
            }
        } else {
            dot = simd_sum(dot);
        }
        const float score = dot * scale;
        // Only the smaller of the two logits needs rescaling.
        const float correction = exp(-abs(score - peak));
        const float keep = score > peak ? correction : 1.0f;
        const float add = score > peak ? 1.0f : correction;
        mass = fma(keep, mass, add);
        for (uint i = 0; i < channels; ++i) {
            const float v = float(values[v_base + (i * WIDTH + lane) * values_strides[3]]);
            numerator[i] = fma(add, v, keep * numerator[i]);
        }
        peak = max(peak, score);
    }

    threadgroup float peaks[GROUPS];
    threadgroup float masses[GROUPS];
    threadgroup float sums[GROUPS * D];
    if (lane == 0) {
        peaks[group] = peak;
        masses[group] = mass;
    }
    for (uint i = 0; i < channels; ++i) {
        sums[group * D + i * WIDTH + lane] = numerator[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
        float top = peaks[0];
        for (uint g = 1; g < GROUPS; ++g) top = max(top, peaks[g]);
        float total = 0.0f;
        float channel = 0.0f;
        for (uint g = 0; g < GROUPS; ++g) {
            const float weight = exp(peaks[g] - top);
            total = fma(weight, masses[g], total);
            channel = fma(weight, sums[g * D + tid], channel);
        }
        partials[dst + tid] = channel;
        if (tid == 0) {
            partials[dst + D] = top;
            partials[dst + D + 1] = total;
        }
    }
"""

_MERGE = """
    const uint channel = thread_position_in_grid.x;
    const uint head = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const size_t q_head = size_t(row) * partials_shape[1] + head;
    const size_t dst = q_head * D + channel;
    const int length = lengths[row];
    if (length <= 0 || length > limit) {
        out[dst] = T(NAN);
        return;
    }
    const uint visible = uint(min(length, window));
    const uint count = (visible + CHUNK - 1) / CHUNK;
    const size_t base = q_head * partials_shape[2] * (D + 2);
    // Rescale every chunk exactly once, even if the largest logit comes last.
    float peak = partials[base + D];
    for (uint part = 1; part < count; ++part) {
        peak = max(peak, partials[base + size_t(part) * (D + 2) + D]);
    }
    float mass = 0.0f;
    float numerator = 0.0f;
    for (uint part = 0; part < count; ++part) {
        const size_t offset = base + size_t(part) * (D + 2);
        const float weight = exp(partials[offset + D] - peak);
        mass = fma(weight, partials[offset + D + 1], mass);
        numerator = fma(weight, partials[offset + channel], numerator);
    }
    out[dst] = T(numerator / mass);
"""


@cache
def _kernels() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Create both MLX dispatchers lazily so the base install stays CPU-only."""
    mx = import_module("mlx.core")
    produce = mx.fast.metal_kernel(
        name="mbi_paged_partials",
        input_names=["query", "keys", "values", "tables", "lengths", "scale", "window"],
        output_names=["partials"],
        source=_PARTIALS,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    )
    merge = mx.fast.metal_kernel(
        name="mbi_paged_merge",
        input_names=["partials", "lengths", "limit", "window"],
        output_names=["out"],
        source=_MERGE,
        compile_options={"math_mode": "safe"},
    )
    return produce, merge


def fixed_paged_decode(
    query: Any,
    key: Any,
    value: Any,
    block_tables: Any,
    context_lens: Any,
    *,
    max_context_len: int,
    scale: float,
    sliding_window: int | None = None,
    canonical_tree: bool = False,
) -> Any:
    """Attend one query per row to its populated KV cache, including the current token.

    Query and output have shape [rows, heads, dim]. Both caches use
    [pages, block, kv_heads, dim] and can share strided storage without
    copying the page pool. The int32 tables map logical blocks to
    physical pages. Each int32 context length must be in [1, max_context_len].
    Invalid lengths and out-of-range live pages yield NaN for that row on
    device. Inactive slots are ignored. The caller supplies the QK scale.
    A positive sliding window counts the current token. Tables still use
    absolute logical block indices, but fully evicted pages are never read.
    Set canonical_tree to combine query-key partials at lane distances
    16, 8, 4, 2 and 1. Exponentiation and division still use Metal math.
    """
    if query.ndim != 3 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("expected query [rows,heads,dim] and matching 4D key/value caches")
    rows, heads, dim = query.shape
    pages, block, kv_heads, cache_dim = key.shape
    if min(rows, heads, pages, kv_heads) < 1 or heads % kv_heads:
        raise ValueError("expected positive dimensions and query heads divisible by KV heads")
    if dim != cache_dim or dim not in (64, 128) or block not in (16, 32):
        raise ValueError("expected matching head dimensions of 64 or 128 and blocks of 16 or 32")
    if block_tables.ndim != 2 or block_tables.shape[0] != rows or context_lens.shape != (rows,):
        raise ValueError("expected a block table and a context length per request")
    if type(max_context_len) is not int or not 0 < max_context_len <= block_tables.shape[1] * block:
        raise ValueError("block table must cover the positive maximum context length")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("expected a finite positive attention scale")
    if sliding_window is not None and (type(sliding_window) is not int or sliding_window < 1):
        raise ValueError("expected a positive integer sliding window")

    mx = import_module("mlx.core")
    if (
        query.dtype not in (mx.float16, mx.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        raise ValueError("query and caches must share a float16 or bfloat16 dtype")
    if block_tables.dtype != mx.int32 or context_lens.dtype != mx.int32:
        raise ValueError("block tables and context lengths must be int32")

    visible = min(sliding_window, max_context_len) if sliding_window else max_context_len
    chunks = (visible + _CHUNK - 1) // _CHUNK
    produce, merge = _kernels()
    common = [("D", dim), ("CHUNK", _CHUNK)]
    partials = produce(
        inputs=[query, key, value, block_tables, context_lens, float(scale), visible],
        template=[
            *common,
            ("BLOCK", block),
            ("WIDTH", _SIMD_WIDTH),
            ("GROUPS", _GROUPS),
            ("CANONICAL_TREE", canonical_tree),
        ],
        grid=(_THREADS * heads, chunks, rows),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows, heads, chunks, dim + _STATS)],
        output_dtypes=[mx.float32],
    )[0]
    return merge(
        inputs=[partials, context_lens, max_context_len, visible],
        template=[*common, ("T", query.dtype)],
        grid=(dim, heads, rows),
        threadgroup=(dim, 1, 1),
        output_shapes=[query.shape],
        output_dtypes=[query.dtype],
    )[0]
