"""Compare Metal compiler settings on the locked dense projection body."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
from itertools import product
from typing import Any

import numpy as np
from mbi.kernels.metal_ops import _SOURCE
from mbi.kernels.reference import sequential_fma32
from mbi.manifest import apple_chip
from mbi.metal_probe import metal_status

ROWS, COLUMNS = 32, 32
WIDTHS = (257, 896)  # An uneven reduction and a Qwen2.5-0.5B projection width.
MODES = ("safe", "relaxed", "fast")
EXPRESSIONS = ("fma", "implicit", "separate")


def projection(mx: Any, mode: str, expression: str, optimize: bool) -> Any:
    """Change only the compiler settings and the multiply-add expression."""
    body = _SOURCE
    if expression != "fma":
        before, marker, after = body.partition("fma(x, w, acc)")
        if not marker:
            raise ValueError("locked matmul no longer contains the expected FMA")
        body = before + "x * w + acc" + after
    if expression == "separate":
        body = "#pragma clang fp contract(off)\n" + body
    return mx.fast.metal_kernel(
        name=f"study_{mode}_{expression}_{int(optimize)}",
        input_names=["lhs", "rhs"],
        output_names=["out"],
        header="" if optimize else "#pragma clang optimize off\n",
        source=body,
        ensure_row_contiguous=False,
        compile_options={"math_mode": mode},
    )


def words(mx: Any, values: Any) -> np.ndarray:
    """Return stored words without converting signed zero or rounding scores."""
    return np.asarray(values.view(mx.uint32 if values.dtype == mx.float32 else mx.uint16))


def project(mx: Any, kernel: Any, x: Any, weight: Any) -> np.ndarray:
    """Use the locked projection's grid and transposed weight layout."""
    m, k = x.shape
    n = weight.shape[1]
    (out,) = kernel(
        inputs=[x, weight],
        template=[("T", x.dtype), ("K", k), ("N", n)],
        grid=(n, m, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )
    return words(mx, out)


def study(mx: Any, dtype: Any, k: int) -> None:
    """Separate differences from the FMA oracle from changes caused by batching."""
    rng = np.random.default_rng(296)
    a = rng.standard_normal((ROWS, k), dtype=np.float32)
    b = rng.standard_normal((COLUMNS, k), dtype=np.float32)
    # The first FP32 dot product is -2^-46 when fused and +0 when rounded twice.
    a[0, 2:] = b[0, 2:] = 0
    a[0, :2] = [-1, 1 + 2**-23]
    b[0, :2] = [1, 1 - 2**-23]
    x, weight = mx.array(a, dtype=dtype), mx.array(b, dtype=dtype).T
    acc = sequential_fma32(np.asarray(x.astype(mx.float32)), np.asarray(weight.astype(mx.float32)))
    expected = words(mx, mx.array(acc, dtype=dtype))
    print(f"\n{dtype} K={k} ({expected.size} words)")
    print("math optimization expression oracle_changes solo_changes first_word")
    for mode, optimize, expression in product(MODES, (True, False), EXPRESSIONS):
        kernel = projection(mx, mode, expression, optimize)
        batched = project(mx, kernel, x, weight)
        solo = np.vstack([project(mx, kernel, row[None], weight) for row in x])
        print(
            mode,
            "default" if optimize else "off",
            expression,
            np.count_nonzero(batched != expected),
            np.count_nonzero(batched != solo),
            hex(int(batched[0, 0])),
        )


def main() -> None:
    """Run the probe locally without loading a model."""
    available, reason = metal_status()
    if not available:
        raise SystemExit(reason)
    mx = import_module("mlx.core")
    print(f"{apple_chip()} / MLX {version('mlx')}")
    with mx.stream(mx.gpu):
        for k, dtype in product(WIDTHS, (mx.float16, mx.bfloat16, mx.float32)):
            study(mx, dtype, k)


if __name__ == "__main__":
    main()
