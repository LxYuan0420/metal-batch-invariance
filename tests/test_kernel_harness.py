"""Sensitivity checks for the shared kernel harness, using only NumPy."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from mbi.spec_inputs import KernelShape

from kernel_harness import (
    RowBitsMismatch,
    aligned_shapes,
    assert_close_to_oracle,
    assert_row_invariant,
    stock_must_fail,
)


def _pool(size: int) -> np.ndarray:
    return np.arange(size, dtype=np.float32)[:, None]


def test_factory_runs_once_and_probes_occupy_requested_physical_slots() -> None:
    requests: list[int] = []
    batches: list[list[int]] = []

    def make_inputs(size: int) -> np.ndarray:
        requests.append(size)
        return _pool(size)

    def project(x: np.ndarray) -> np.ndarray:
        batches.append(x[:, 0].tolist())
        return np.column_stack((x, -x))

    assert_row_invariant(project, make_inputs, (1, 2, 4), probe_rows=(2, 0))
    assert requests == [4]
    assert batches == [
        [2],
        [2, 0],
        [0, 2],
        [2, 0, 1, 3],
        [0, 1, 2, 3],
        [0, 1, 3, 2],
        [0],
        [0, 1],
        [1, 0],
        [0, 1, 2, 3],
        [1, 2, 0, 3],
        [1, 2, 3, 0],
    ]


def test_probe_must_be_distinct_but_fillers_can_repeat() -> None:
    pool = np.array([[8], [3], [3]], dtype=np.float32)
    assert_row_invariant(np.copy, lambda size: pool[:size], (3,), probe_rows=(0,))
    with pytest.raises(ValueError, match="probe 2 must differ"):
        assert_row_invariant(np.copy, lambda size: pool[:size], (3,), probe_rows=(2,))


@pytest.mark.parametrize(("solo", "batched"), [(0, 0x80000000), (0x7FC00011, 0x7FC00012)])
def test_signed_zero_and_nan_payload_differences_report_the_physical_slot(
    solo: int, batched: int
) -> None:
    def project(x: np.ndarray) -> np.ndarray:
        words = np.full((len(x), 1), solo, dtype=np.uint32)
        if len(x) > 1:
            words[-1] = batched
        return words.view(np.float32)

    with pytest.raises(RowBitsMismatch, match=r"probe=1, M=3, slot=2: byte"):
        assert_row_invariant(project, _pool, (1, 3), probe_rows=(1,))


@pytest.mark.parametrize("change", ["dtype", "columns", "rows"])
def test_wrong_output_contract_is_a_hard_failure_for_stock_tests(change: str) -> None:
    def project(x: np.ndarray) -> np.ndarray:
        if len(x) == 1:
            return x
        if change == "dtype":
            return x.astype(np.int32)
        if change == "columns":
            return np.column_stack((x, x))
        return x[:1]

    with pytest.raises(AssertionError) as error:
        assert_row_invariant(project, _pool, (2,))
    assert not isinstance(error.value, RowBitsMismatch)
    marker = stock_must_fail(reason="known stock mismatch on measured hardware")
    assert marker.kwargs["strict"] is True and marker.kwargs["raises"] is RowBitsMismatch


@pytest.mark.parametrize(
    ("sizes", "slots", "probes", "message"),
    [
        ((), "0", (0,), "batch_sizes"),
        ((1,), "0", (0,), "batch_sizes"),
        ((2,), "0", (), "probe_rows"),
        ((2,), "0", (2,), "probe_rows"),
        ((2,), "3", (0,), "slot out of range"),
    ],
)
def test_invalid_or_empty_comparisons(
    sizes: tuple[int, ...], slots: str, probes: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        assert_row_invariant(np.copy, _pool, sizes, slots, probe_rows=probes)


def test_oracle_checks_accuracy_independently_of_row_equality() -> None:
    inputs = _pool(2)
    expected = inputs.astype(np.float64) + 0.1
    assert_close_to_oracle(inputs + np.float32(0.1), expected, rtol=1e-6, atol=0)
    assert_row_invariant(np.zeros_like, _pool, (1, 2))
    with pytest.raises(AssertionError):
        assert_close_to_oracle(np.zeros_like(inputs), expected, rtol=1e-6, atol=0)


def test_oracle_rejects_raw_words_and_empty_comparisons() -> None:
    zeros = np.zeros(1, dtype=np.float64)
    with pytest.raises(ValueError, match="floating dtype"):
        assert_close_to_oracle(zeros.astype(np.uint16), zeros, rtol=0, atol=0)
    with pytest.raises(ValueError, match="nonempty"):
        assert_close_to_oracle(zeros[:0], zeros[:0], rtol=0, atol=0)


def test_oracle_requires_exact_infinity_sign_and_rejects_nan() -> None:
    masked = np.array([-np.inf, 1.0])
    assert_close_to_oracle(masked.astype(np.float32), masked, rtol=0, atol=0)
    with pytest.raises(AssertionError):
        assert_close_to_oracle(np.array([np.inf, 1.0]), masked, rtol=0, atol=0)
    with pytest.raises(AssertionError):
        assert_close_to_oracle(np.array([np.nan]), np.array([np.nan]), rtol=0, atol=0)


def test_oracle_rejects_broadcasting_invalid_tolerances_and_low_precision_reference() -> None:
    expected = _pool(2).astype(np.float64)
    with pytest.raises(AssertionError, match="oracle shape"):
        assert_close_to_oracle(expected.T, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="dtype float64"):
        assert_close_to_oracle(expected, expected.astype(np.float32), rtol=0, atol=0)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        assert_close_to_oracle(expected, expected, rtol=float("inf"), atol=0)


@given(shape=aligned_shapes())
def test_generated_shapes_fit_bounded_grouped_projections(shape: KernelShape) -> None:
    assert 2 <= shape.m <= 8
    assert 8 <= shape.n <= 32 and shape.n % 8 == 0
    assert shape.group_size in (32, 64, 128)
    assert shape.k in (shape.group_size, 2 * shape.group_size)
