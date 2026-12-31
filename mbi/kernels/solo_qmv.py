# SPDX-License-Identifier: MIT
# Provenance: Project four-request projection matching the MLX affine QMV reduction.

"""Share packed weights across requests without combining their reductions."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any

from . import _solo_tile
from .quantized import validate_qmm_format

# Each SIMD group keeps eight FP32 accumulators per lane. Two groups write
# adjacent pairs of output channels, using one weight load for four requests.
_ROWS = 4
_CHANNELS = 2
_GROUPS = 2
_SIMD = 32
_OUTPUT_TILE = _CHANNELS * _GROUPS
_SHORT_K = 128  # MLX can use a different reduction (qmv_quad) for K=64 or 128.

_SOURCE = """
    // The solo Q4 vector kernel uses two packed words per lane for complete
    // 512-value tiles and one otherwise. Finish each lane before the SIMD sum.
    constexpr uint words = K % 512 == 0 ? 2 : 1;
    constexpr uint step = 8 * words;
    constexpr uint chunks = 2 * words;
    const uint lane = thread_index_in_simdgroup;
    const uint channel = (thread_position_in_grid.x / 32) * C;
    const uint start = thread_position_in_grid.y * R;
    const uint rows = x_shape[0];
    // Keep full-width addresses for the matrix bases. Inside this tile
    // only the R activation rows can span more than UINT_MAX elements.
    using RowIndex = conditional_t<(K > UINT_MAX / R), size_t, uint>;
    x += size_t(start) * K;
    weight += size_t(channel) * (K / 8);
    scales += size_t(channel) * (K / GS);
    biases += size_t(channel) * (K / GS);
    float acc[R][C] = {};

    for (uint k = lane * step; k < K; k += 32 * step) {
        // Each masked nibble is exactly representable in half, including
        // the largest (15 * 4096). Widen before the FP32 dot product.
        half4 digits[C][chunks];
        float scale[C], bias[C];
        for (uint j = 0; j < C; ++j) {
            for (uint p = 0; p < words; ++p) {
                const uint4 packed = uint4(weight[j * (K / 8) + k / 8 + p]);
                constexpr uint4 masks = uint4(0x000f, 0x00f0, 0x0f00, 0xf000);
                digits[j][2*p] = half4(packed & masks);
                digits[j][2*p+1] = half4((packed >> 16) & masks);
            }
            const uint group = j * (K / GS) + k / GS;
            scale[j] = float(scales[group]);
            bias[j] = float(biases[group]);
        }
        for (uint r = 0; r < R; ++r) {
            const RowIndex row = min(r, rows - 1 - start);
            float sum = 0;
            float q[C] = {};
            for (uint i = 0; i < chunks; ++i) {
                const auto v = x + row * K + k + 4*i;
                const float4 values = float4(v[0], v[1], v[2], v[3]);
                sum += dot(values, float4(1.0f));
                // Match solo Q4 even when downscaling tiny BF16 values
                // flushes them to zero before the product.
                const float4 scaled = values / float4(1, 16, 256, 4096);
                for (uint j = 0; j < C; ++j) q[j] += dot(scaled, float4(digits[j][i]));
            }
            for (uint j = 0; j < C; ++j) acc[r][j] += scale[j] * q[j] + bias[j] * sum;
        }
    }
    for (uint r = 0; r < R; ++r) {
        for (uint j = 0; j < C; ++j) {
            const float y = simd_sum(acc[r][j]);
            const size_t row = start + r;
            if (lane == 0 && row < rows) out[row * N + channel + j] = T(y);
        }
    }
"""


@cache
def _kernel() -> Callable[..., list[Any]]:
    """Reassociation changes the last bits of the native solo result."""
    return import_module("mlx.core").fast.metal_kernel(
        name="mbi_solo_qmv",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["out"],
        source=_SOURCE,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def supports_solo_qmv(k: int, n: int) -> bool:
    """Only use the standard vector reduction with complete output tiles."""
    return k > _SHORT_K and n > 0 and n % _OUTPUT_TILE == 0


def solo_qmv(x: Any, weight: Any, scales: Any, biases: Any, *, group_size: int) -> Any:
    """Project [B,1,K] by affine Q4 weights [N,K/8] into [B,1,N] on Metal."""
    mx = import_module("mlx.core")
    validate_qmm_format("affine", 4, group_size)
    if x.ndim != 3 or weight.ndim != 2:
        raise ValueError("expected [B,1,K] activations and a packed weight matrix")
    batch, width, k = x.shape
    n, packed = weight.shape
    if batch < 1 or width != 1 or not supports_solo_qmv(k, n):
        raise ValueError("expected one token per row, K > 128 and a multiple of four outputs")
    if weight.dtype != mx.uint32 or packed * 8 != k or k % group_size:
        raise ValueError("expected packed uint32 weights with complete affine groups")
    if biases is None or scales.shape != (n, k // group_size) or biases.shape != scales.shape:
        raise ValueError("expected one scale and bias per output and input group")
    if (
        x.dtype not in (mx.float16, mx.bfloat16)
        or x.dtype != scales.dtype
        or x.dtype != biases.dtype
    ):
        raise ValueError("expected matching float16 or bfloat16 inputs, scales and biases")
    if (
        x.dtype == mx.float16
        and _solo_tile.supports_tile(batch, k, n)
        and _solo_tile.verified_architecture()
    ):
        return _solo_tile.project(x, weight, scales, biases, group_size)
    return _kernel()(
        inputs=[x, weight, scales, biases],
        template=[
            ("T", x.dtype),
            ("K", k),
            ("N", n),
            ("GS", group_size),
            ("R", _ROWS),
            ("C", _CHANNELS),
        ],
        grid=(n // _CHANNELS * _SIMD, (batch + _ROWS - 1) // _ROWS, 1),
        threadgroup=(_SIMD * _GROUPS, 1, 1),
        output_shapes=[(batch, 1, n)],
        output_dtypes=[x.dtype],
    )[0]
