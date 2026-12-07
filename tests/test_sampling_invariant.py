"""Verify batch-invariant greedy sampling and fp32 chosen-logprob semantics on Metal."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest
from mbi.invariant.sampling import greedy_sample
from mbi.metal_probe import metal_status

pytestmark = pytest.mark.metal


@pytest.fixture(scope="module")
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return importlib.import_module("mlx.core")


def _fp64_reference(logits_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically independent float64 reference for lowest-ID argmax and log-softmax."""
    token_ids = np.argmax(logits_f64, axis=-1)
    row_max = np.max(logits_f64, axis=-1, keepdims=True)
    shifted = logits_f64 - row_max
    lse = row_max[:, 0] + np.log(np.sum(np.exp(shifted), axis=-1))
    chosen = logits_f64[np.arange(logits_f64.shape[0]), token_ids] - lse
    return token_ids, chosen


def _as_uint32_bits(mx: Any, value: Any) -> int:
    return int(value.view(mx.uint32).item())


@pytest.mark.parametrize("width", [257, 4097])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_every_batch_size_1_to_64_matches_batch_one_bitwise(
    mx: Any,
    width: int,
    dtype_name: str,
) -> None:
    dtype = getattr(mx, dtype_name)
    rng = np.random.default_rng(197 + width)
    pool = rng.standard_normal((64, width), dtype=np.float32)
    probe = rng.standard_normal(width, dtype=np.float32)

    single = mx.array(probe[None, :], dtype=dtype)
    ref = greedy_sample(single)
    assert ref.token_ids.shape == (1,)
    assert ref.chosen_logprobs.shape == (1,)
    assert ref.chosen_logprobs.dtype == mx.float32

    ref_token = int(ref.token_ids[0].item())
    ref_bits = _as_uint32_bits(mx, ref.chosen_logprobs[0])

    # Independent float64 check against the exact quantized input values.
    exact_input = np.asarray(single.astype(mx.float32), dtype=np.float64)
    oracle_ids, oracle_lps = _fp64_reference(exact_input)
    assert ref_token == int(oracle_ids[0])
    assert np.isclose(float(ref.chosen_logprobs[0].item()), float(oracle_lps[0]), atol=1e-5)

    for size in range(1, 65):
        # Cover first, middle, and last slots across the full B=1..64 sweep.
        slots = (0,) if size == 1 else sorted({0, size // 2, size - 1})
        for slot in slots:
            batch = pool[:size].copy()
            batch[slot] = probe
            result = greedy_sample(mx.array(batch, dtype=dtype))
            assert result.token_ids.shape == (size,)
            assert result.chosen_logprobs.shape == (size,)
            assert result.chosen_logprobs.dtype == mx.float32
            assert int(result.token_ids[slot].item()) == ref_token
            assert _as_uint32_bits(mx, result.chosen_logprobs[slot]) == ref_bits


@pytest.mark.parametrize("width", [257, 4097])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_exact_ties_select_lowest_raw_token_id_bitwise(
    mx: Any,
    width: int,
    dtype_name: str,
) -> None:
    dtype = getattr(mx, dtype_name)
    probe = np.full(width, -4.0, dtype=np.float32)
    probe[[2, 64, width - 1]] = 1.5

    ref = greedy_sample(mx.array(probe[None, :], dtype=dtype))
    assert int(ref.token_ids[0].item()) == 2
    assert ref.chosen_logprobs.dtype == mx.float32
    ref_bits = _as_uint32_bits(mx, ref.chosen_logprobs[0])

    for size in (1, 7, 64):
        for slot in sorted({0, size // 2, size - 1}):
            batch = np.full((size, width), -3.0, dtype=np.float32)
            winners = np.arange(size) % width
            batch[np.arange(size), winners] = 2.0
            batch[slot] = probe
            result = greedy_sample(mx.array(batch, dtype=dtype))
            assert int(result.token_ids[slot].item()) == 2
            assert _as_uint32_bits(mx, result.chosen_logprobs[slot]) == ref_bits


@pytest.mark.parametrize("width", [2, 257])
def test_near_unequal_raw_logits_that_tie_after_normalization_pick_raw_winner(
    mx: Any,
    width: int,
) -> None:
    # In fp32, 0.0 < 1e-10 strictly, but subtracting logsumexp (~0.693) rounds both
    # normalized logprobs to identical fp32 bits. Argmax must run on raw fp32 logits.
    row_right = np.full(width, -20.0, dtype=np.float32)
    row_right[0] = 0.0
    row_right[1] = 1e-10

    row_left = np.full(width, -20.0, dtype=np.float32)
    row_left[0] = 1e-10
    row_left[1] = 0.0

    ref_right = greedy_sample(mx.array(row_right[None, :], dtype=mx.float32))
    ref_left = greedy_sample(mx.array(row_left[None, :], dtype=mx.float32))
    assert int(ref_right.token_ids[0].item()) == 1
    assert int(ref_left.token_ids[0].item()) == 0

    # Confirm the two entries actually collapse after fp32 log-softmax normalization.
    norm = mx.array(row_right[None, :], dtype=mx.float32) - mx.logsumexp(
        mx.array(row_right[None, :], dtype=mx.float32), axis=-1, keepdims=True
    )
    assert _as_uint32_bits(mx, norm[0, 0]) == _as_uint32_bits(mx, norm[0, 1])

    batch = np.full((64, width), -5.0, dtype=np.float32)
    batch[:, 0] = 1.0
    batch[0] = row_right
    batch[32] = row_left
    batch[63] = row_right
    result = greedy_sample(mx.array(batch, dtype=mx.float32))
    assert int(result.token_ids[0].item()) == 1
    assert int(result.token_ids[32].item()) == 0
    assert int(result.token_ids[63].item()) == 1
    assert _as_uint32_bits(mx, result.chosen_logprobs[0]) == _as_uint32_bits(
        mx, ref_right.chosen_logprobs[0]
    )
    assert _as_uint32_bits(mx, result.chosen_logprobs[32]) == _as_uint32_bits(
        mx, ref_left.chosen_logprobs[0]
    )
    assert _as_uint32_bits(mx, result.chosen_logprobs[63]) == _as_uint32_bits(
        mx, ref_right.chosen_logprobs[0]
    )


@pytest.mark.parametrize(
    ("dtype_name", "offset"),
    [
        ("float32", 1e4),
        ("float32", -1e4),
        ("bfloat16", 1e2),
        ("bfloat16", 1e4),
        ("bfloat16", -1e4),
        ("float16", 5e3),
        ("float16", -5e3),
    ],
)
def test_large_common_offsets_stay_finite_accurate_and_batch_invariant(
    mx: Any,
    dtype_name: str,
    offset: float,
) -> None:
    dtype = getattr(mx, dtype_name)
    width = 257
    rng = np.random.default_rng(42)
    base = rng.standard_normal(width, dtype=np.float32)
    base[73] = 5.0
    shifted = (base + np.float32(offset)).astype(np.float32)

    single = mx.array(shifted[None, :], dtype=dtype)
    ref = greedy_sample(single)
    assert ref.chosen_logprobs.dtype == mx.float32
    ref_lp = float(ref.chosen_logprobs[0].item())
    assert np.isfinite(ref_lp) and ref_lp <= 0.0

    exact_input = np.asarray(single.astype(mx.float32), dtype=np.float64)
    oracle_ids, oracle_lps = _fp64_reference(exact_input)
    assert int(ref.token_ids[0].item()) == int(oracle_ids[0])
    assert np.isclose(ref_lp, float(oracle_lps[0]), atol=1e-4)

    ref_bits = _as_uint32_bits(mx, ref.chosen_logprobs[0])
    batch = np.tile(base, (32, 1))
    batch[17] = shifted
    result = greedy_sample(mx.array(batch, dtype=dtype))
    assert int(result.token_ids[17].item()) == int(ref.token_ids[0].item())
    assert _as_uint32_bits(mx, result.chosen_logprobs[17]) == ref_bits


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_partially_neg_inf_masks_with_finite_winners(
    mx: Any,
    dtype_name: str,
) -> None:
    dtype = getattr(mx, dtype_name)
    width = 257

    # Case 1: single finite survivor -> chosen logprob is exactly 0.0.
    solo = np.full(width, -np.inf, dtype=np.float32)
    solo[131] = -2.5

    # Case 2: several finite entries with a tie among maxima -> lowest finite tied ID wins.
    tied = np.full(width, -np.inf, dtype=np.float32)
    tied[[5, 19, 99, 250]] = [3.0, 1.0, 3.0, 2.0]

    # Case 3: unique finite winner at last index with lower indices masked to -inf.
    tail = np.full(width, -np.inf, dtype=np.float32)
    tail[[10, width - 1]] = [-1.0, 2.0]

    probes = [
        (solo, 131),
        (tied, 5),
        (tail, width - 1),
    ]
    refs = []
    for row, expected_id in probes:
        single = mx.array(row[None, :], dtype=dtype)
        ref = greedy_sample(single)
        assert ref.chosen_logprobs.dtype == mx.float32
        assert int(ref.token_ids[0].item()) == expected_id
        lp = float(ref.chosen_logprobs[0].item())
        assert np.isfinite(lp) and lp <= 0.0
        exact_input = np.asarray(single.astype(mx.float32), dtype=np.float64)
        oracle_ids, oracle_lps = _fp64_reference(exact_input)
        assert int(oracle_ids[0]) == expected_id
        assert np.isclose(lp, float(oracle_lps[0]), atol=1e-5)
        refs.append((expected_id, _as_uint32_bits(mx, ref.chosen_logprobs[0])))

    assert (
        float(greedy_sample(mx.array(solo[None, :], dtype=dtype)).chosen_logprobs[0].item()) == 0.0
    )

    batch = np.zeros((64, width), dtype=np.float32)
    batch[0] = solo
    batch[31] = tied
    batch[63] = tail
    result = greedy_sample(mx.array(batch, dtype=dtype))
    for slot, (expected_id, ref_bits) in zip((0, 31, 63), refs, strict=True):
        assert int(result.token_ids[slot].item()) == expected_id
        assert _as_uint32_bits(mx, result.chosen_logprobs[slot]) == ref_bits


def test_single_column_positive_zero_and_invalid_inputs(
    mx: Any,
) -> None:
    one = greedy_sample(mx.array([[5.0], [-7.0]], dtype=mx.float32))
    assert one.token_ids.tolist() == [0, 0]
    assert one.chosen_logprobs.dtype == mx.float32
    # Single finite entry must produce exact +0.0 (not -0.0).
    assert [_as_uint32_bits(mx, one.chosen_logprobs[i]) for i in range(2)] == [0, 0]

    for bad in (
        mx.array([1.0, 2.0], dtype=mx.float32),
        mx.zeros((0, 8), dtype=mx.float32),
        mx.zeros((2, 0), dtype=mx.float32),
        mx.array([[1, 2]], dtype=mx.int32),
    ):
        with pytest.raises(ValueError, match="nonempty"):
            greedy_sample(bad)
