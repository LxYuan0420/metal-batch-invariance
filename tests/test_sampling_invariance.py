"""Observe greedy sampling and logprob reductions on actual Metal arrays."""

import importlib
from typing import Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status

pytestmark = pytest.mark.metal


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return importlib.import_module("mlx.core")


@pytest.mark.parametrize("width", [257, 4097])
@pytest.mark.parametrize("size", [1, 7, 64])
def test_greedy_ties_select_lowest_token_in_each_slot(mx: Any, width: int, size: int) -> None:
    # Place equal maxima far apart, on opposite sides of a reduction boundary.
    probe = np.full(width, -4.0, dtype=np.float32)
    probe[[2, 64, width - 1]] = 1.0
    sampler = importlib.import_module("mlx_lm.sample_utils").make_sampler(temp=0)
    for slot in sorted({0, size // 2, size - 1}):
        values = np.full((size, width), -3.0, dtype=np.float32)
        expected = np.arange(size) % width
        values[np.arange(size), expected] = 2.0
        values[slot] = probe
        expected[slot] = 2
        for dtype in (mx.bfloat16, mx.float32):
            logits = mx.array(values, dtype=dtype)
            assert mx.argmax(logits, axis=-1).tolist() == expected.tolist()
            assert sampler(logits).tolist() == expected.tolist()


def test_cast_can_create_a_tie_before_argmax(mx: Any) -> None:
    # This increment is below half a bfloat16 ULP at 1.0, but is exact in float32.
    logits = mx.array([[1.0, 1.0 + 2**-9]], dtype=mx.float32)
    rounded = logits.astype(mx.bfloat16)
    assert mx.argmax(logits, axis=-1).item() == 1
    assert mx.argmax(rounded, axis=-1).item() == 0
    assert mx.argmax(rounded.astype(mx.float32), axis=-1).item() == 0
