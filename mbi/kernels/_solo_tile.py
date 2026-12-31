# SPDX-License-Identifier: MIT
# Provenance: Project FP16 matrix layout for the single-word affine Q4 reduction.

"""Run the solo Q4 reduction with a 16-row by 32-channel output tile."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any

_ROWS = 16
_CHANNELS = 32
_SIMD = 32
_GROUPS = 8  # Two pairs of native lane contributions, then one 8x8 fragment per group.

_WORD = 8  # Number of Q4 digits packed in a uint32.
_SUM_THREADS = 128  # Four SIMD groups, one activation word per lane.

# Every output channel uses the same activation sum for its affine bias.
# Compute it once, with the solo path's two FP32 dot4 reductions intact.
_SUM_SOURCE = """
    const uint i = thread_position_in_grid.x;
    const auto r = x + size_t(i) * 8;
    const float4 first(r[0], r[1], r[2], r[3]);
    const float4 last(r[4], r[5], r[6], r[7]);
    word_sums[i] = dot(first, float4(1)) + dot(last, float4(1));
"""

_SOURCE = """
    // Each Apple 8x8 matrix fragment assigns two consecutive values to a lane.
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y * 16;
    const uint col = threadgroup_position_in_grid.x * 32;
    const uint m = ((lane >> 1) & 3) + ((lane >> 2) & 4);
    const uint n = (lane & 1) * 2 + ((lane >> 1) & 4);
    x += size_t(row + n) * K;
    word_sums += size_t(row + n) * (K / 8);
    weight += size_t(col + m) * (K / 8);
    scales += size_t(col + m) * (K / GS);
    biases += size_t(col + m) * (K / GS);
    using Input = simdgroup_matrix<half, 8, 8>;
    using Acc = simdgroup_matrix<float, 8, 8>;
    // Eight fragments, 16 pairs of lane contributions, 32 lanes. Exactly 32 KiB.
    threadgroup float2 partial[8][16][32];
    #pragma clang loop unroll(disable)
    for (uint block = group; block < 16; block += 8) {
        float2 pair[2][2][4] = {};
        // Adjacent lanes cover 16 inputs in the same affine group (32, 64 or 128).
        // Share the group index but keep each lane's accumulation in native K order.
        for (uint k = block * 16; k < K; k += 256) {
            #pragma clang loop unroll(full)
            for (uint side = 0; side < 2; ++side) {
                const uint pos = k + 8 * side;
                Input a[2];
                float2 sums[2];
                for (uint i = 0; i < 2; ++i) {
                    for (uint t = 0; t < 2; ++t) {
                        const auto r = x + size_t(8 * i + t) * K + pos;
                        a[i].thread_elements()[t] = r[m];
                        sums[i][t] = word_sums[size_t(8 * i + t) * (K / 8) + pos / 8];
                    }
                }
                // W times X-transpose lets a lane reuse one scale and bias for two rows.
                for (uint j = 0; j < 4; ++j) {
                    Input lo, hi;
                    const size_t channel = 8 * j;
                    const uint word = weight[channel * (K / 8) + pos / 8];
                    const float scale = scales[channel * (K / GS) + k / GS];
                    const float bias = biases[channel * (K / GS) + k / GS];
                    for (uint t = 0; t < 2; ++t) {
                        const half digit = half((word >> (4 * (n + t))) & 15u);
                        lo.thread_elements()[t] = n < 4 ? digit : half(0);
                        hi.thread_elements()[t] = n < 4 ? half(0) : digit;
                    }
                    for (uint i = 0; i < 2; ++i) {
                        // The native word has two independent four-product reductions.
                        // A single eight-product accumulation changes rounded logits.
                        Acc left = make_filled_simdgroup_matrix<float, 8, 8>(0);
                        Acc right = make_filled_simdgroup_matrix<float, 8, 8>(0);
                        simdgroup_multiply_accumulate(left, lo, a[i], left);
                        simdgroup_multiply_accumulate(right, hi, a[i], right);
                        const float2 q =
                            float2(left.thread_elements()[0], left.thread_elements()[1]) +
                            float2(right.thread_elements()[0], right.thread_elements()[1]);
                        pair[side][i][j] += scale * q + bias * sums[i];
                    }
                }
            }
        }
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 4; ++j)
                partial[4 * i + j][block][lane] = pair[0][i][j] + pair[1][i][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Finish one fragment per group in the same adjacent-pair order as
    // the native SIMD reduction. Each lane writes two request rows.
    auto const p = partial[group];
    float2 sums[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uint j = 4 * i;
        sums[i] = (p[j][lane] + p[j + 1][lane]) + (p[j + 2][lane] + p[j + 3][lane]);
    }
    const float2 result = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    const size_t r = row + 8 * (group / 4) + n;
    const uint c = col + 8 * (group % 4) + m;
    out[r * N + c] = half(result.x);
    out[(r + 1) * N + c] = half(result.y);
"""


@cache
def _kernels() -> tuple[Callable[..., list[Any]], Callable[..., list[Any]]]:
    mx = import_module("mlx.core")
    reduce_words = mx.fast.metal_kernel(
        name="mbi_solo_q4_sums",
        input_names=["x"],
        output_names=["word_sums"],
        source=_SUM_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )
    tile = mx.fast.metal_kernel(
        name="mbi_solo_q4_tile",
        input_names=["x", "weight", "scales", "biases", "word_sums"],
        output_names=["out"],
        source=_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )
    return reduce_words, tile


@cache
def verified_architecture() -> bool:
    """Keep the vector path until the matrix layout and sum order match on other GPUs."""
    mx = import_module("mlx.core")
    return mx.device_info(mx.gpu).get("architecture") == "applegpu_g14s"


def supports_tile(batch: int, k: int, n: int) -> bool:
    """Share complete tiles on expanding projections with one Q4 word per SIMD lane."""
    return batch % _ROWS == 0 and n % _CHANNELS == 0 and k % 512 != 0 and n >= k


def project(x: Any, weight: Any, scales: Any, biases: Any, group_size: int) -> Any:
    """Run a validated FP16 projection with no partial rows or channels."""
    batch, _, k = x.shape
    n = weight.shape[0]
    threads = _GROUPS * _SIMD
    reduce_words, tile = _kernels()
    words = k // _WORD
    word_sums = reduce_words(
        inputs=[x],
        grid=(batch * words, 1, 1),
        threadgroup=(_SUM_THREADS, 1, 1),
        output_shapes=[(batch, words)],
        output_dtypes=[import_module("mlx.core").float32],
    )[0]
    return tile(
        inputs=[x, weight, scales, biases, word_sums],
        template=[("K", k), ("N", n), ("GS", group_size)],
        grid=(n // _CHANNELS * threads, batch // _ROWS, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, 1, n)],
        output_dtypes=[x.dtype],
    )[0]
