# SPDX-License-Identifier: MIT
# Provenance: Project fixed-order dense projection for Apple Metal.

"""Fixed-order matrix multiplication on MLX Metal arrays."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any

from .plan import SPLIT_K_LANES

__all__ = ["locked_matmul", "split_k_matmul", "supports_matmul"]

_TREE = """
    template <int Lanes>
    inline float combine_partials(float value) {
        for (ushort step = Lanes / 2; step > 0; step >>= 1) {
            value += simd_shuffle_down(value, step);
        }
        return value;
    }
"""
_SOURCE = """
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const auto a_start = row * lhs_strides[0];
    const auto b_start = col * rhs_strides[1];
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float x = float(lhs[a_start + k * lhs_strides[1]]);
        const float w = float(rhs[b_start + k * rhs_strides[0]]);
        acc = fma(x, w, acc);
    }
    out[size_t(row) * N + col] = T(acc);
"""

_SPLIT_DENSE = """
    const uint col = thread_position_in_grid.x / LANES;
    const uint lane = thread_position_in_grid.x % LANES;
    const uint row = thread_position_in_grid.y;
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K; k += LANES) {
        const float x = float(lhs[size_t(row) * K + k]);
        const float weight = float(w[size_t(col) * K + k]);
        acc = fma(x, weight, acc);
    }
    acc = combine_partials<LANES>(acc);
    if (lane == 0) out[size_t(row) * N + col] = T(acc);
"""

_SPLIT_AFFINE = """
    const uint col = thread_position_in_grid.x / LANES;
    const uint lane = thread_position_in_grid.x % LANES;
    const uint row = thread_position_in_grid.y;
    constexpr int per_word = 32 / BITS;
    constexpr uint mask = (1u << BITS) - 1;
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < K; k += LANES) {
        const size_t group = size_t(col) * (K / GROUP) + k / GROUP;
        const uint packed = w[size_t(col) * (K / per_word) + k / per_word];
        const uint q = (packed >> ((lane % per_word) * BITS)) & mask;
        const T weight = fma(T(q), scales[group], biases[group]);
        const float x = float(lhs[size_t(row) * K + k]);
        acc = fma(x, float(weight), acc);
    }
    acc = combine_partials<LANES>(acc);
    if (lane == 0) out[size_t(row) * N + col] = T(acc);
"""


def supports_matmul(shape: tuple[int, ...], dtype: str, quant: str | None = None) -> bool:
    """Accept (M, N, K) for two-dimensional unquantized fp16 or bf16 inputs."""
    return (
        len(shape) == 3 and min(shape) >= 0 and dtype in {"float16", "bfloat16"} and quant is None
    )


@cache
def _kernel(lanes: int, affine: bool) -> Callable[..., list[Any]]:
    """Create the dispatcher once. MLX caches compiled pipelines by template and dtype."""
    mx = import_module("mlx.core")
    try:
        if affine:
            return mx.fast.metal_kernel(
                name="mbi_split_k_affine",
                input_names=["lhs", "w", "scales", "biases"],
                output_names=["out"],
                header=_TREE,
                source=_SPLIT_AFFINE,
                ensure_row_contiguous=True,
                compile_options={"math_mode": "safe"},
            )
        if lanes == SPLIT_K_LANES:
            return mx.fast.metal_kernel(
                name="mbi_split_k_matmul",
                input_names=["lhs", "w"],
                output_names=["out"],
                header=_TREE,
                source=_SPLIT_DENSE,
                ensure_row_contiguous=True,
                compile_options={"math_mode": "safe"},
            )
        return mx.fast.metal_kernel(
            name="mbi_locked_matmul",
            input_names=["lhs", "rhs"],
            output_names=["out"],
            source=_SOURCE,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
    except TypeError as exc:
        raise RuntimeError(
            f"MLX rejected the fixed-order kernel's safe math configuration: {exc}"
        ) from exc


def locked_matmul(a: Any, b: Any) -> Any:
    """Multiply MLX arrays a[M,K] and b[K,N] using one sequential fp32 FMA per K.

    Inputs must share an fp16 or bf16 dtype. Strides are in elements, so a
    transposed weight view can go directly to Metal. The result has the input
    dtype. Each output rounds once after its full dot product.
    """
    return _dense(a, b, lanes=1)


def split_k_matmul(a: Any, b: Any) -> Any:
    """Multiply like locked_matmul with 32 striped fp32 sums and a fixed tree."""
    return _dense(a, b, lanes=SPLIT_K_LANES)


def _dense(a: Any, b: Any, *, lanes: int) -> Any:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul requires two matrices")
    m, k = a.shape
    weight_k, n = b.shape
    if k != weight_k:
        raise ValueError(f"matmul inner dimensions differ: {k} and {weight_k}")
    mx = import_module("mlx.core")
    if a.dtype != b.dtype or a.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("matmul requires matching float16 or bfloat16 inputs")
    if 0 in (m, n, k):
        return mx.zeros((m, n), dtype=a.dtype)
    # Split lanes stream along K. A transposed linear weight is already in that layout.
    return project([a, b if lanes == 1 else b.T], n, lanes)


def project(inputs: list[Any], n: int, lanes: int, *, bits: int = 0, group: int = 0) -> Any:
    """Dispatch a validated dense or packed projection with a fixed lane count."""
    a = inputs[0]
    m, k = a.shape
    template = [("T", a.dtype), ("K", k), ("N", n), ("LANES", lanes)]
    if bits:
        template.extend([("BITS", bits), ("GROUP", group)])
    return _kernel(lanes, affine=bool(bits))(
        inputs=inputs,
        template=template,
        grid=(n * lanes, m, 1),
        threadgroup=(SPLIT_K_LANES, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[a.dtype],
    )[0]
