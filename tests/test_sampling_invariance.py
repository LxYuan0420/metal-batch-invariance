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


def row_logprobs(mx: Any, logits: Any) -> Any:
    """Use the row reduction in the MLX-LM batched decode path."""
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


@pytest.mark.parametrize("width", [257, 4097])
def test_fp32_logprobs_match_batch_one_bitwise(mx: Any, width: int) -> None:
    # Start both paths from identical bfloat16 values to isolate reduction precision.
    rng = np.random.default_rng(184)
    values = rng.standard_normal((64, width), dtype=np.float32)
    probe = values[-1].copy()
    single = mx.array(probe[None, :], dtype=mx.bfloat16)
    ref32 = row_logprobs(mx, single.astype(mx.float32))[0]
    ref16 = row_logprobs(mx, single)[0]
    assert not mx.array_equal(ref16.astype(mx.float32), ref32).item()
    for size in (1, 2, 7, 32, 64):
        for slot in sorted({0, size // 2, size - 1}):
            batch = values[:size].copy()
            batch[slot] = probe
            logits = mx.array(batch, dtype=mx.bfloat16)
            fp32 = row_logprobs(mx, logits.astype(mx.float32))[slot]
            bf16 = row_logprobs(mx, logits)[slot]
            assert mx.array_equal(fp32.view(mx.uint32), ref32.view(mx.uint32)).item()
            assert mx.array_equal(bf16.view(mx.uint16), ref16.view(mx.uint16)).item()
