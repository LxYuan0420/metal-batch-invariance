"""CPU checks for native-word comparison and selected-row sampling."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from mbi.microbench import row_ops


def test_sampling_compares_each_source_to_its_solo_and_materializes_full_batch() -> None:
    evaluated = []
    mx = SimpleNamespace(
        float16=np.dtype("float16"),
        bfloat16=object(),
        float32=np.dtype("float32"),
        uint16=np.uint16,
        uint32=np.uint32,
        eval=lambda out: evaluated.append(out.shape),
    )
    inputs = np.arange(10, dtype=np.float16).reshape(5, 2)
    inputs[:, 0] = 0.0
    calls = []

    def op(x: np.ndarray) -> np.ndarray:
        calls.append(x[:, 1].tolist())
        result = x.copy()
        if len(x) == 4:
            # Only the sampled middle row changes, including the sign bit on zero.
            result[2, 0] = -0.0
            result[2, 1] += 1
        if len(x) == 5:
            result[1, 0] = -0.0  # Outside the sampled slots at M=5.
        return result

    series = row_ops._measure_operator(
        mx, inputs, (1, 2, 4, 5), op, name="test", hidden_size=2, dtype="float16", output_width=2
    )
    assert series["first_tested_mismatch_M"] == 4
    assert series["measurements"] == [
        {"m": 1, "slots": [0], "mismatches": [0]},
        {"m": 2, "slots": [0, 1], "mismatches": [0, 0]},
        {"m": 4, "slots": [0, 2, 3], "mismatches": [0, 2, 0]},
        {"m": 5, "slots": [0, 2, 4], "mismatches": [0, 0, 0]},
    ]
    assert [c for c in calls if len(c) == 1] == [[1], [1], [3], [5], [7], [9]]
    assert evaluated == [(len(c), 2) for c in calls]


def test_embedding_and_lm_head_use_the_same_weights() -> None:
    weights = np.arange(24, dtype=np.float32).reshape(6, 4)
    ops = row_ops._operators(SimpleNamespace(), rms_weight=np.ones(4), embedding_weight=weights)
    rows = [2, 5, 0]
    np.testing.assert_array_equal(ops["embedding"](rows), weights[rows])
    x = np.eye(4, dtype=np.float32)
    np.testing.assert_array_equal(ops["lm_head"](x), weights.T)


def test_missing_metal_is_reported_before_loading_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(row_ops, "metal_status", lambda: (False, "no test device"))
    with pytest.raises(RuntimeError, match="row operator study requires Metal: no test device"):
        row_ops.measure(quick=True)


def test_missing_numpy_is_reported_before_allocating_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(row_ops, "metal_status", lambda: (True, "device present"))
    monkeypatch.setitem(sys.modules, "numpy", None)
    with pytest.raises(RuntimeError, match="row operator study requires NumPy"):
        row_ops.measure(quick=True)


def test_stock_guard_precedes_optional_gpu_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(row_ops.invariant, "snapshot", lambda: (True, ("future_kernel",)))
    monkeypatch.setattr(row_ops, "metal_status", lambda: pytest.fail("Metal probe should not run"))
    with pytest.raises(RuntimeError, match="unpatched operators: future_kernel"):
        row_ops.measure(quick=True)


@pytest.mark.parametrize("quick", [True, False])
def test_grid_reuses_distinct_token_ids_and_records_device(
    monkeypatch: pytest.MonkeyPatch, quick: bool
) -> None:
    widths = (128,) if quick else (896, 2048, 4096, 8192)
    sizes = (1, 3, 4) if quick else (1, 2, 3, 4, 8, 16, 31, 32, 33, 64, 128, 1024, 4096)
    vocab = 256 if quick else 32000
    cases = []
    tokens = []
    mx = SimpleNamespace(
        gpu="gpu",
        array=np.asarray,
        stream=lambda _: nullcontext(),
        device_info=lambda _: {"device_name": "test device"},
    )
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(row_ops, "metal_status", lambda: (True, "fixture"))

    def collect_shape(
        device: object,
        hidden: int,
        dtype: str,
        batches: tuple[int, ...],
        entries: int,
        ids: np.ndarray,
    ) -> list[row_ops.RowOpsSeries]:
        assert device is mx and batches == sizes and entries == vocab
        cases.append((hidden, dtype))
        tokens.append(ids)
        return []

    monkeypatch.setattr(row_ops, "_measure_shape", collect_shape)
    report = row_ops.measure(quick=quick)
    assert cases == [(width, dtype) for width in widths for dtype in ("float16", "bfloat16")]
    first = tokens[0]
    assert all(ids is first for ids in tokens)
    assert len(np.unique(first)) == max(sizes) and first.min() >= 0 and first.max() < vocab
    assert report["vocab_size"] == vocab and report["runtime"]["device_name"] == "test device"
