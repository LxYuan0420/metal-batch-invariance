"""Check the matrix-tile experiment against singleton rows and exact dot products."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest
from examples.matrix_tiles import projection
from mbi.metal_probe import metal_status
from mbi.microbench.mlx_eval import output_bits

from kernel_harness import assert_projection_rows

pytestmark = [
    pytest.mark.metal,
    pytest.mark.parametrize("tile", [8, 16, 32]),
    pytest.mark.parametrize("q4", [False, True], ids=["dense", "q4"]),
    pytest.mark.parametrize("dtype", ["float16", "bfloat16"]),
]

_N, _K, _GROUP = 64, 512, 64


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return import_module("mlx.core")


def test_all_row_counts(mx: Any, tile: int, q4: bool, dtype: str) -> None:
    rng = np.random.default_rng(243)
    rows = 256
    scalar = getattr(mx, dtype)
    with mx.stream(mx.gpu):
        inputs = mx.array(rng.normal(size=(rows, _K)), dtype=scalar)
        weight = mx.array(rng.normal(size=(_N, _K)), dtype=scalar)
        project = projection(mx, weight, tile=tile, q4=q4)

        assert_projection_rows(mx, inputs, _N, project)


def test_exact_products(mx: Any, tile: int, q4: bool, dtype: str) -> None:
    rng = np.random.default_rng(243)
    codes = rng.integers(0, 16, (_N, _K // _GROUP, _GROUP))
    # Pin both endpoints in every group. A quarter step from zero rounds
    # back to code 8 in Q4 but contributes to the dense product.
    codes[..., :3] = (0, 15, 8)
    scales = rng.choice([-0.25, -0.125, 0.125, 0.25], (_N, _K // _GROUP, 1))
    quantized = (codes - 8) * scales
    weight = quantized.copy()
    weight[..., 2:3] += scales / 4
    x = rng.integers(-4, 5, (33, _K)) / 4
    expected = x @ (quantized if q4 else weight).reshape(_N, _K).T
    scalar = getattr(mx, dtype)
    with mx.stream(mx.gpu):
        project = projection(mx, mx.array(weight.reshape(_N, _K), dtype=scalar), tile=tile, q4=q4)
        result = project(mx.array(x, dtype=scalar))
        np.testing.assert_array_equal(
            output_bits(mx, result), output_bits(mx, mx.array(expected, dtype=scalar))
        )
