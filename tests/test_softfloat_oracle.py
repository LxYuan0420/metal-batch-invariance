"""Check the fixed-order fp32 FMA oracle and the words stored by Metal."""

from importlib import import_module

import numpy as np
import pytest
from mbi.kernels.metal_ops import locked_matmul
from mbi.kernels.reference import sequential_fma32
from mbi.metal_probe import metal_status


@pytest.mark.parametrize(
    ("x", "weight", "expected"),
    [
        # Rounding the second product before adding would lose the residual.
        ([-1, 1 + 2**-23], [1, 1 - 2**-23], -(2**-46)),
        # The product is a midpoint. Binary64 addition loses the tiny negative addend.
        ([-(2**-70), 1 + 2**-23], [1, 1.5], 1.5 + 2**-23),
        ([2**24, 1, -(2**24)], [1, 1, 1], 0.0),
        ([1 + 2**-24, -1], [1, 1], 0.0),
        ([2**-126, -(2**-126)], [1, 2**-24], 2**-126),
        ([-(2**-126), 0.0], [2**-24, 1], 0.0),
        ([-(2**-126), -0.0], [2**-24, 1], -0.0),
        ([-(2**-126)], [3 * 2**-24], -(2**-148)),
        ([2**127, -(2**127)], [2, 2], np.inf),
    ],
)
def test_fma_rounds_once_per_step(x: list[float], weight: list[float], expected: float) -> None:
    actual = sequential_fma32(np.array([x]), np.array([weight]).T)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(
        actual.view(np.uint32), np.array([[expected]], dtype=np.float32).view(np.uint32)
    )


@pytest.mark.metal
def test_compiler_probe_distinguishes_fused_and_separate_rounding() -> None:
    from examples.compiler_study import project, projection

    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    with mx.stream(mx.gpu):
        x = mx.array([[-1, 1 + 2**-23], [2, 0]])
        weight = mx.array([[1, 1 - 2**-23]]).T
        for expression, first in (("fma", -(2**-46)), ("separate", 0.0)):
            kernel = projection(mx, "safe", expression, optimize=True)
            expected = np.array([[first], [2]], dtype=np.float32).view(np.uint32)
            np.testing.assert_array_equal(project(mx, kernel, x, weight), expected)
            np.testing.assert_array_equal(project(mx, kernel, x[:1], weight), expected[:1])


@pytest.mark.parametrize("m,k,n", [(0, 3, 4), (2, 0, 4), (2, 3, 0)])
def test_empty_products(m: int, k: int, n: int) -> None:
    actual = sequential_fma32(np.ones((m, k)), np.ones((k, n)))
    np.testing.assert_array_equal(actual, np.zeros((m, n), dtype=np.float32), strict=True)


def test_requires_finite_matrices_with_matching_k() -> None:
    x = np.ones((2, 3))
    with pytest.raises(ValueError, match="two matrices"):
        sequential_fma32(x[0], x.T)
    with pytest.raises(ValueError, match="weight K"):
        sequential_fma32(x, x)
    with pytest.raises(ValueError, match="finite"):
        sequential_fma32(x, np.full((3, 1), np.inf))
    with pytest.raises(ValueError, match="finite"):
        sequential_fma32(np.full_like(x, np.nan), x.T)


def _rounded_words(acc: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "float16":
        return acc.astype(np.float16).view(np.uint16)
    # Round the discarded low 16 bits to nearest, breaking ties toward even.
    bits = acc.view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("m,k,n", [(1, 64, 33), (3, 257, 7), (4, 896, 32)])
def test_locked_matmul_matches_fma_words(m: int, k: int, n: int, dtype: str) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = import_module("mlx.core")
    scalar = getattr(mx, dtype)
    # At K=896 these draws distinguish fp32 from fp64 accumulation for both formats.
    rng = np.random.default_rng(296)
    with mx.stream(mx.gpu):
        x = mx.array(rng.standard_normal((m, k), dtype=np.float32), dtype=scalar)
        weight = mx.array(rng.standard_normal((n, k), dtype=np.float32), dtype=scalar).T
        actual = locked_matmul(x, weight)
        acc = sequential_fma32(
            np.asarray(x.astype(mx.float32)), np.asarray(weight.astype(mx.float32))
        )
        assert actual.dtype == scalar
        np.testing.assert_array_equal(
            np.asarray(actual.view(mx.uint16)), _rounded_words(acc, dtype)
        )
