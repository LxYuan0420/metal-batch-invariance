"""Check stored bits, reduction order and numerical accuracy of the dense Metal kernel."""

from __future__ import annotations

import json
import operator
from collections.abc import Callable, Sequence
from functools import partial
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mbi.cli import main
from mbi.kernels.metal_ops import locked_matmul, padded_matmul, split_k_matmul, supports_matmul
from mbi.kernels.quantized import invariant_qmm
from mbi.kernels.reference import sequential_matmul
from mbi.metal_probe import metal_status

from kernel_harness import assert_row_invariant, stock_must_fail

_PADDED_OPS = [
    pytest.param(partial(padded_matmul, tile_rows=16), id="padded_16"),
    pytest.param(padded_matmul, id="padded_32"),
]
_dense_ops = pytest.mark.parametrize("op", [locked_matmul, split_k_matmul, *_PADDED_OPS])


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return import_module("mlx.core")


def test_capability_matches_the_matrix_contract() -> None:
    assert supports_matmul((256, 32000, 14336), "float16")
    assert supports_matmul((3, 7, 0), "bfloat16")
    assert not supports_matmul((2, 7), "float16")
    assert not supports_matmul((-1, 7, 3), "float16")
    assert not supports_matmul((2, 7, 3), "float32")
    assert not supports_matmul((2, 7, 3), "float16", "4bit")


@_dense_ops
def test_invalid_dense_geometry_fails_before_device_dispatch(op: Callable[[Any, Any], Any]) -> None:
    a = np.empty((2, 3), dtype=np.float16)
    with pytest.raises(ValueError, match="two matrices"):
        op(a[0], a.T)
    with pytest.raises(ValueError, match="two matrices"):
        op(a, a[0])
    with pytest.raises(ValueError, match="inner dimensions"):
        op(a, a)


@pytest.mark.parametrize("tile_rows", [0, 17, 64])
def test_padded_matmul_rejects_invalid_tile_sizes(tile_rows: int) -> None:
    a = np.empty((2, 3), dtype=np.float16)
    with pytest.raises(ValueError, match="tile_rows"):
        padded_matmul(a, a.T, tile_rows=tile_rows)


@pytest.mark.metal
@_dense_ops
@settings(max_examples=16, deadline=None)
@given(
    m=st.sampled_from((1, 8, 16, 17, 32, 33)),
    k=st.sampled_from((1, 3, 15, 32, 65)),
    n=st.sampled_from((1, 7, 32, 37)),
    dtype=st.sampled_from(("float16", "bfloat16")),
)
def test_strided_products_match_the_rounded_float64_oracle(
    mx: Any, op: Callable[[Any, Any], Any], m: int, k: int, n: int, dtype: str
) -> None:
    scalar = getattr(mx, dtype)
    rng = np.random.default_rng(192)
    # These dyadic inputs accumulate exactly in fp32 before the output cast.
    x = rng.integers(-6, 7, (m, 2 * k), dtype=np.int32).astype(np.float32) / 4
    weights = rng.integers(-6, 7, (n, 2 * k), dtype=np.int32).astype(np.float32) / 4
    with mx.stream(mx.gpu):
        left = mx.array(x, dtype=scalar)[::-1, 1::2]
        right = mx.array(weights, dtype=scalar)[:, ::2].T
        actual = op(left, right)
        reference = sequential_matmul(x[::-1, 1::2], weights[:, ::2].T)
        expected = mx.array(reference.astype(np.float32)).astype(scalar)
        assert actual.shape == (m, n) and actual.dtype == scalar
        np.testing.assert_array_equal(
            np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16))
        )


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_k_order_and_broadcast_strides(mx: Any, dtype: str) -> None:
    scalar = getattr(mx, dtype)
    with mx.stream(mx.gpu):
        left = mx.broadcast_to(mx.array([[4096, 1, 4096]], dtype=scalar), (5, 3))
        right = mx.broadcast_to(mx.array([[4096], [1], [-4096]], dtype=scalar), (3, 7))
        # In fp32, (2**24 + 1) - 2**24 is zero, while (2**24 - 2**24) + 1 is one.
        first = locked_matmul(left, right)
        perm = [0, 2, 1]
        second = locked_matmul(left[:, perm], right[perm])
        np.testing.assert_array_equal(np.asarray(first.astype(mx.float32)), np.zeros((5, 7)))
        np.testing.assert_array_equal(np.asarray(second.astype(mx.float32)), np.ones((5, 7)))


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_split_k_reduction_order(mx: Any, dtype: str) -> None:
    # Place 2**24, 1 and -2**24 so each adjacent pair of tree levels must
    # cancel the large terms first. The last two rows use only lane zero.
    positions = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (64, 32), (32, 64)]
    x = np.zeros((len(positions), 96), dtype=np.float32)
    for row, (unit, cancel) in zip(x, positions, strict=True):
        row[[0, unit, cancel]] = (4096, 2**-12, -4096)
    scalar = getattr(mx, dtype)
    with mx.stream(mx.gpu):
        inputs = mx.array(x, dtype=scalar)
        dense = split_k_matmul(inputs, mx.full((96, 1), 4096, dtype=scalar))
        packed = mx.full((1, 12), 0x11111111, dtype=mx.uint32)
        scales = mx.full((1, 3), 4096, dtype=scalar)
        affine = invariant_qmm(
            inputs, packed, scales, mx.zeros_like(scales), group_size=32, bits=4, strategy="split_k"
        )
        for out in (dense, affine):
            assert out.dtype == scalar
            np.testing.assert_array_equal(np.asarray(out[:, 0].astype(mx.float32)), [1] * 6 + [0])


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_split_k_all_row_counts(mx: Any, dtype: str) -> None:
    check_probe_slots(mx, split_k_matmul, 65, 37, dtype, range(1, 257), [0])


@pytest.mark.metal
@pytest.mark.parametrize("op", _PADDED_OPS)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_padded_all_row_counts(mx: Any, op: Callable[[Any, Any], Any], dtype: str) -> None:
    # Stock fp16 changes this row at M=2 on M2 Max with MLX 0.32.5.
    check_probe_slots(mx, op, 512, 64, dtype, range(1, 257), [0])


@pytest.mark.metal
@pytest.mark.parametrize(
    "arm",
    [
        "locked",
        pytest.param(
            "stock", marks=stock_must_fail(reason="Measured M2 Max fp16 GEMV to matrix dispatch")
        ),
    ],
)
def test_same_probe_at_first_middle_and_last_slots(mx: Any, arm: str) -> None:
    if arm == "stock" and (
        version("mlx") not in ("0.32.4", "0.32.5")
        or mx.device_info(mx.gpu)["device_name"] != "Apple M2 Max"
    ):
        pytest.skip("stock negative control was measured on M2 Max with MLX 0.32.4 and 0.32.5")
    op = locked_matmul if arm == "locked" else operator.matmul
    check_probe_slots(mx, op, 512, 512, "float16", [2, 32], range(32))


def check_probe_slots(
    mx: Any,
    op: Callable[[Any, Any], Any],
    k: int,
    n: int,
    dtype: str,
    sizes: Sequence[int],
    probes: Sequence[int],
) -> None:
    """Move each probe between slots using the same seeded inputs as the dense study."""
    scalar = getattr(mx, dtype)
    with mx.stream(mx.gpu):
        pool = 2 * np.random.default_rng(180).random((max(sizes), k), dtype=np.float32) - 1
        inputs = mx.array(pool, dtype=scalar)
        weights = mx.random.uniform(-1, 1, (n, k), dtype=scalar, key=mx.random.key(181)).T
        mx.eval(inputs, weights)

        def project(indices: np.ndarray) -> np.ndarray:
            output = op(mx.take(inputs, mx.array(indices), axis=0), weights)
            mx.eval(output)
            return np.asarray(output.view(mx.uint16))

        assert_row_invariant(project, np.arange, sizes, probe_rows=probes)


@pytest.mark.metal
@_dense_ops
def test_empty_products_and_invalid_inputs(mx: Any, op: Callable[[Any, Any], Any]) -> None:
    with mx.stream(mx.gpu):
        for m, k, n in ((0, 4, 3), (3, 0, 7), (1, 4, 0)):
            out = op(mx.zeros((m, k), mx.float16), mx.zeros((k, n), mx.float16))
            assert out.shape == (m, n) and out.dtype == mx.float16
            np.testing.assert_array_equal(np.asarray(out), np.zeros((m, n)))
        a = mx.zeros((2, 3), mx.float16)
        with pytest.raises(ValueError, match="matching"):
            op(a, a.T.astype(mx.float32))


@pytest.mark.metal
def test_public_benchmark_measures_the_builtin_without_registration(
    mx: Any, tmp_path: Path
) -> None:
    out = tmp_path / "dense.json"
    assert (
        main(
            [
                "bench",
                "--op",
                "matmul",
                "--quick",
                "--m-range",
                "1:2",
                "--compare-locked",
                "--repeats",
                "2",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_bytes())
    assert result["compare_locked"] == "builtin"
    for series in result["series"]:
        for row in series["measurements"]:
            assert row["locked_bitwise_equal"] and row["locked_mismatches"] == 0
            assert row["timing"]["repeats"] == 2
            assert row["timing"]["stock_median_ms"] > 0 and row["timing"]["locked_median_ms"] > 0
