# SPDX-License-Identifier: MIT
# Provenance: Project fixed-order dense projection for Apple Metal.

"""Fixed-order matrix multiplication on MLX Metal arrays."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import Any

__all__ = ["locked_matmul", "supports_matmul"]

# Each thread owns one output, so the threadgroup size affects scheduling only.
_THREADS = 32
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


def supports_matmul(shape: tuple[int, ...], dtype: str, quant: str | None = None) -> bool:
    """Accept (M, N, K) for two-dimensional unquantized fp16 or bf16 inputs."""
    return (
        len(shape) == 3 and min(shape) >= 0 and dtype in {"float16", "bfloat16"} and quant is None
    )


@cache
def _kernel() -> Callable[..., list[Any]]:
    """Create the dispatcher once. MLX caches compiled pipelines by template and dtype."""
    mx = import_module("mlx.core")
    try:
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
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("locked_matmul requires two matrices")
    m, k = a.shape
    weight_k, n = b.shape
    if k != weight_k:
        raise ValueError(f"locked_matmul inner dimensions differ: {k} and {weight_k}")
    mx = import_module("mlx.core")
    if a.dtype != b.dtype or a.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("locked_matmul requires matching float16 or bfloat16 inputs")
    if 0 in (m, n, k):
        return mx.zeros((m, n), dtype=a.dtype)
    return _kernel()(
        inputs=[a, b],
        template=[("T", a.dtype), ("K", k), ("N", n)],
        grid=(n, m, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[a.dtype],
    )[0]
