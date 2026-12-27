"""Check the sequential-K reference and reproduce the stock dense Metal counterexample."""

import importlib
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from hypothesis import find, given, settings
from mbi.kernels.reference import sequential_matmul
from mbi.metal_probe import metal_status
from mbi.spec_inputs import KernelShape

from kernel_harness import (
    RowBitsMismatch,
    aligned_shapes,
    assert_close_to_oracle,
    assert_row_invariant,
    stock_must_fail,
)

Projection = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _check_projection(shape: KernelShape, kernel: Projection) -> None:
    """Exercise the same row invariance and accuracy contracts for any projection."""
    rng = np.random.default_rng(191)
    inputs = rng.uniform(-1, 1, (shape.m, shape.k)).astype(np.float32)
    weight = rng.uniform(-1, 1, (shape.k, shape.n)).astype(np.float32)

    def op(batch: np.ndarray) -> np.ndarray:
        return kernel(batch, weight)

    x64, w64 = inputs.astype(np.float64), weight.astype(np.float64)
    actual = op(inputs)
    assert actual.dtype == np.float64
    # FP32 products are exact in FP64. Each reduction contributes at most
    # gamma_K * sum(abs(x * w)) absolute error, including near cancellation.
    ku = shape.k * np.finfo(np.float64).eps / 2
    gamma_k = ku / (1 - ku)
    scale = np.max(np.abs(x64) @ np.abs(w64))
    assert_close_to_oracle(actual, x64 @ w64, rtol=0.0, atol=float(2 * gamma_k * scale))
    assert_row_invariant(op, lambda size: inputs[:size], (1, shape.m))


@given(shape=aligned_shapes())
def test_property_sequential_matmul_is_row_invariant_and_matches_float64(
    shape: KernelShape,
) -> None:
    _check_projection(shape, sequential_matmul)


def _reverse_batched_k(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    if len(x) == 1:
        return sequential_matmul(x, weight)
    return sequential_matmul(x[:, ::-1], weight[::-1])


def _split_batched_k(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    if len(x) == 1:
        return sequential_matmul(x, weight)
    split = weight.shape[0] // 2
    return sequential_matmul(x[:, :split], weight[:split]) + sequential_matmul(
        x[:, split:], weight[split:]
    )


@pytest.mark.hypothesis
@pytest.mark.parametrize(
    "mutant", [_reverse_batched_k, _split_batched_k], ids=["reverse-k", "split-k"]
)
def test_detects_batch_dependent_reduction_order(mutant: Projection) -> None:
    """Require a real row-bit counterexample for each changed reduction schedule."""

    def changes_bits(shape: KernelShape) -> bool:
        try:
            _check_projection(shape, mutant)
        except RowBitsMismatch:
            return True
        return False

    witness = find(aligned_shapes(), changes_bits, settings=settings(database=None))
    _check_projection(witness, sequential_matmul)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reference_matches_the_scalar_loop_word_for_word(dtype: type[np.floating]) -> None:
    # At 2**53, adding one rounds back to 2**53 in binary64.
    large = 2**53
    inputs = np.array([[large, 1, -large], [large, -large, 1], [-0.0, 0.0, -0.0]], dtype=dtype)
    weights = np.array([[1, 0.3], [1, -1.7], [1, 0.2]], dtype=dtype)
    expected = np.empty((len(inputs), weights.shape[1]), dtype=np.float64)
    for i, row in enumerate(inputs):
        for j, column in enumerate(weights.T):
            acc = 0.0
            for a, b in zip(row, column, strict=True):
                acc += float(a) * float(b)
            expected[i, j] = acc
    actual = sequential_matmul(inputs, weights)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(actual[:, 0], [0, 1, 0])


def test_reference_rejects_mismatched_reduction_dimensions() -> None:
    with pytest.raises(ValueError, match="weight K"):
        sequential_matmul(np.ones((2, 3)), np.ones((1, 3)))


@pytest.fixture(scope="module")
def quick_matmul_operands() -> tuple[np.ndarray, np.ndarray]:
    """Recover X[M,K] and W[N,K] from the stock quick benchmark's fp32 draws."""
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    with mx.stream(mx.gpu):
        # Six quant draws and two M=1 dense draws precede this fixture in the quick bench.
        key = mx.random.key(0)
        for _ in range(8):
            key = mx.random.split(key)[0]
        key, weight_key = mx.random.split(key)
        _, input_key = mx.random.split(key)
        weight = mx.random.uniform(shape=(64, 64), key=weight_key)
        inputs = mx.random.uniform(shape=(4, 64), key=input_key)
        mx.eval(inputs, weight)
        return np.asarray(inputs), np.asarray(weight)


def _check_all_quick_slots(op: Callable[[np.ndarray], np.ndarray], inputs: np.ndarray) -> None:
    assert_row_invariant(op, lambda size: inputs[:size], (4,), slots="0,1,2,3", probe_rows=range(4))


@pytest.mark.metal
def test_float64_cpu_reference_on_the_quick_benchmark_fixture(
    quick_matmul_operands: tuple[np.ndarray, np.ndarray],
) -> None:
    inputs, weight = quick_matmul_operands
    _check_all_quick_slots(partial(sequential_matmul, weight=weight.T), inputs)


@pytest.mark.metal
@stock_must_fail(reason="Stock fp32 dense matmul changes output bits on the four-row quick fixture")
def test_stock_dense_matmul_on_the_quick_benchmark_fixture(
    quick_matmul_operands: tuple[np.ndarray, np.ndarray],
) -> None:
    inputs, weight = quick_matmul_operands
    mx = importlib.import_module("mlx.core")
    with mx.stream(mx.gpu):
        right = mx.array(weight).T
        mx.eval(right)

        def project(batch: np.ndarray) -> np.ndarray:
            out = mx.array(batch) @ right
            mx.eval(out)
            return np.asarray(out)

        _check_all_quick_slots(project, inputs)
