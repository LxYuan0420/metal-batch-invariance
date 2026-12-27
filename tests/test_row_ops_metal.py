"""Check the native operator sweep and the per-row shapes used by its probes."""

import importlib
from typing import Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status
from mbi.microbench.row_ops import _operators, measure

pytestmark = pytest.mark.metal


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return importlib.import_module("mlx.core")


def test_quick_grid_compares_all_five_ops_to_their_native_one_row_output(mx: Any) -> None:
    study = measure(quick=True)
    series = study["series"]
    ops = {"rms_norm", "softmax", "rope", "embedding", "lm_head"}
    assert len(series) == 10
    assert {(s["op"], s["hidden_size"], s["dtype"]) for s in series} == {
        (op, 128, dtype) for op in ops for dtype in ("float16", "bfloat16")
    }
    for item in series:
        width = 256 if item["op"] == "lm_head" else 128
        assert item["output_width"] == width
        rows = item["measurements"]
        assert [row["m"] for row in rows] == [1, 3, 4]
        assert tuple(rows[0]["mismatches"]) == (0,)
        for row in rows:
            m = row["m"]
            assert list(row["slots"]) == sorted({0, m // 2, m - 1})
            assert len(row["mismatches"]) == len(row["slots"])
            assert all(0 <= count <= width for count in row["mismatches"])


@pytest.mark.parametrize(("dtype", "epsilon"), [("float16", 2.0**-10), ("bfloat16", 2.0**-7)])
def test_native_dtypes_embedding_gather_and_per_head_rope(
    mx: Any, dtype: str, epsilon: float
) -> None:
    native = getattr(mx, dtype)
    width, head_dim = 128, 64
    weight = mx.array(np.arange(6 * width).reshape(6, width) % 19, dtype=native)
    rng = np.random.default_rng(183)
    batch = mx.array(rng.uniform(-1, 1, size=(3, width)).astype(np.float32), dtype=native)
    operators = _operators(mx, rms_weight=mx.ones((width,), dtype=native), embedding_weight=weight)
    ids = [4, 1, 4]
    outputs = {
        op: fn(mx.array(ids, dtype=mx.int32) if op == "embedding" else batch)
        for op, fn in operators.items()
    }
    assert all(output.dtype == native for output in outputs.values())
    gathered_words = np.asarray(outputs["embedding"].view(mx.uint16))
    np.testing.assert_array_equal(gathered_words, np.asarray(weight.view(mx.uint16))[ids])

    # Every row contains two heads at the same token position. Compute each
    # split-half rotation in float64, starting from the actual native input.
    heads = np.asarray(batch.astype(mx.float32)).astype(np.float64).reshape(3, 2, head_dim)
    left, right = np.split(heads, 2, axis=-1)
    angle = 37 * 10000.0 ** (-2 * np.arange(head_dim // 2) / head_dim)
    rotated = np.concatenate(
        (
            left * np.cos(angle) - right * np.sin(angle),
            left * np.sin(angle) + right * np.cos(angle),
        ),
        axis=-1,
    )
    np.testing.assert_allclose(
        np.asarray(outputs["rope"].astype(mx.float32)),
        rotated.reshape(3, width),
        rtol=epsilon,
        atol=epsilon,
    )
