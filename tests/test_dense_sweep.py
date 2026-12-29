"""Ensure each dense batch row is compared with an independent single-row call."""

import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mbi import invariant
from mbi.cli import main
from mbi.metal_probe import metal_status
from mbi.microbench.dense_sweep import _compare_rows, _measurement, _paired_timings, measure


@pytest.mark.parametrize("rows", [range(0), range(0, 3), range(3, 0, -1)])
def test_invalid_dense_rows_fail_before_loading_mlx(rows: range) -> None:
    with pytest.raises(ValueError, match="positive"):
        measure(rows, quick=True)


@pytest.mark.parametrize(("compare_locked", "repeats"), [(False, 2), (True, 0)])
def test_invalid_dense_timing_fails_before_loading_mlx(compare_locked: bool, repeats: int) -> None:
    with pytest.raises(ValueError, match="dense timing"):
        measure(range(1, 3), quick=True, compare_locked=compare_locked, repeats=repeats)


def test_timing_warms_both_arms_and_alternates_completed_products() -> None:
    a = np.array([[2, 3]])
    b = np.array([[4], [5]])
    calls = []

    def locked(x: np.ndarray, right: np.ndarray) -> np.ndarray:
        calls.append("locked")
        return x @ right

    def evaluate(value: np.ndarray) -> None:
        assert value.item() == 23
        calls.append("done")

    timing = _paired_timings(evaluate, a, b, locked, 2)
    # Warm stock then locked, time stock then locked, reverse the second pair.
    assert calls == ["done", "locked", "done", "done", "locked", "done", "locked", "done", "done"]
    assert timing["repeats"] == 2
    assert timing["stock_median_ms"] > 0 and timing["locked_median_ms"] > 0


def test_every_row_has_its_own_reference_and_signed_zero_counts_as_a_difference() -> None:
    inputs = np.arange(4, dtype=np.float16)[:, None]
    calls = []

    def project(batch: np.ndarray) -> np.ndarray:
        calls.append(batch.flatten().tolist())
        result = np.column_stack((batch, np.zeros_like(batch)))
        if len(batch) > 1:
            result[1, 1] = -0.0
        return result.view(np.uint16)

    assert _compare_rows(inputs, [2, 4], 2, project) == {2: (1, 1), 4: (1, 1)}
    assert calls == [[0], [1], [2], [3], [0, 1], [0, 1, 2, 3]]


def test_optional_reference_distinguishes_unmeasured_from_zero_differences() -> None:
    stock = (17, 3)
    row = _measurement(4, "split_k", stock, False, None)
    assert row == {
        "m": 4,
        "predicted_path": "split_k",
        "bitwise_equal": False,
        "mismatches": 17,
        "mismatching_rows": 3,
    }
    missing = _measurement(4, "split_k", stock, True, None)
    assert missing == {
        **row,
        "locked_bitwise_equal": None,
        "locked_mismatches": None,
        "locked_mismatching_rows": None,
    }
    for counts in ((0, 0), (6, 2)):
        observed = _measurement(4, "split_k", stock, True, counts)
        assert observed == {
            **row,
            "locked_bitwise_equal": counts[0] == 0,
            "locked_mismatches": counts[0],
            "locked_mismatching_rows": counts[1],
        }


def test_unavailable_metal_preserves_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mbi.microbench.dense_sweep.metal_status", lambda: (False, "no GPU"))
    path = tmp_path / "dense.json"
    path.write_text("previous measurement")
    assert main(["bench", "--op", "matmul", "--compare-locked", "--out", str(path)]) == 1
    assert path.read_text() == "previous measurement"


@pytest.mark.metal
def test_quick_dense_cli_reports_stock_and_supported_locked_shapes(tmp_path: Path) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    mx = importlib.import_module("mlx.core")
    native = mx.matmul
    calls: dict[str, list[tuple[Any, Any]]] = defaultdict(list)

    def locked(left: Any, right: Any) -> Any:
        calls[str(left.dtype).removeprefix("mlx.core.")].append((left, right))
        # A test reference that explicitly performs one native matmul per row.
        singles = [native(left[i : i + 1], right) for i in range(len(left))]
        mx.eval(*singles)
        return mx.concatenate(singles, axis=0)

    def supports(shape: tuple[int, ...], dtype: str, quant: str | None) -> bool:
        m, n, k = shape
        return m != 3 and n == k == 512 and dtype in {"float16", "bfloat16"} and quant is None

    invariant.register("matmul", mx, "matmul", locked, supports=supports)
    path = tmp_path / "dense.json"
    try:
        with invariant.use_invariant(), mx.stream(mx.cpu):
            assert (
                main(
                    [
                        "bench",
                        "--op",
                        "matmul",
                        "--quick",
                        "--m-range",
                        "1:4",
                        "--compare-locked",
                        "--out",
                        str(path),
                    ]
                )
                == 0
            )
            assert mx.default_device() == mx.Device(mx.cpu)
    finally:
        invariant.unregister("matmul")

    study = json.loads(path.read_text())
    assert study["compare_locked"] == "registered"
    assert study["runtime"]["device_name"] == mx.device_info(mx.gpu)["device_name"]
    assert {series["dtype"] for series in study["series"]} == {"float16", "bfloat16"}
    for series in study["series"]:
        captured = calls[series["dtype"]]
        assert [len(inputs) for inputs, _ in captured] == [1, 1, 1, 1, 1, 2, 4]
        inputs, right = captured[-1]
        with mx.stream(mx.gpu):
            expected = np.concatenate(
                [
                    np.asarray(native(inputs[i : i + 1], right).view(mx.uint16))
                    for i in range(len(inputs))
                ]
            )
            for m, row in enumerate(series["measurements"], start=1):
                actual = np.asarray(native(inputs[:m], right).view(mx.uint16))
                different = actual != expected[:m]
                assert row["m"] == m
                assert row["mismatches"] == np.count_nonzero(different)
                assert row["mismatching_rows"] == np.count_nonzero(different.any(axis=1))
                assert row["bitwise_equal"] == (not different.any())
                assert row["locked_bitwise_equal"] is (None if m == 3 else True)
                assert row["locked_mismatches"] == (None if m == 3 else 0)
