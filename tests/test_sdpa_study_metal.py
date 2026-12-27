"""Check the real attention mask, GQA output and native comparison on Metal."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from mbi.metal_probe import metal_status
from mbi.microbench import sdpa_study

if TYPE_CHECKING:
    from mbi.microbench.sdpa_study import SdpaMask, SdpaMode

pytestmark = pytest.mark.metal


@pytest.fixture
def mx() -> Any:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    return importlib.import_module("mlx.core")


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("mask", ["causal", "sliding"])
def test_fast_attention_matches_independent_gqa_oracle(
    mx: Any, mode: SdpaMode, mask: SdpaMask
) -> None:
    length, width, heads, window = 9, 64, 4, 3
    rng = np.random.default_rng(181)
    q = rng.normal(0, 0.5, (2, heads, length, width)).astype(np.float16)
    k, v = rng.normal(0, 0.5, (2, 2, 1, length, width)).astype(np.float16)
    if mode == "decode":
        q = q[:, :, -1:, :].copy()
    query_positions = np.arange(length - q.shape[2], length)[:, None]
    key_positions = np.arange(length)[None, :]
    allowed = key_positions <= query_positions
    if mask == "sliding":
        allowed &= key_positions > query_positions - window
    scores = q.astype(np.float64) @ k.astype(np.float64).swapaxes(-1, -2) / np.sqrt(width)
    scores = np.where(allowed, scores, -np.inf)
    weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    expected = (weights / weights.sum(axis=-1, keepdims=True)) @ v.astype(np.float64)

    with mx.stream(mx.gpu):
        native_mask = sdpa_study._attention_mask(
            mx, mode=mode, mask=mask, length=length, window_size=window
        )
        actual = sdpa_study._sdpa(mx, mx.array(q), mx.array(k), mx.array(v), mask=native_mask)
        mx.eval(actual)
        assert actual.shape == expected.shape and actual.dtype == mx.float16
        # Numerical agreement with float64 is distinct from the study's exact row-bit check.
        np.testing.assert_allclose(np.asarray(actual), expected, atol=0.001, rtol=0.002)


def test_seeded_shape_repeats_all_four_mode_and_mask_observations(mx: Any) -> None:
    with mx.stream(mx.gpu):

        def measure() -> list[sdpa_study.SdpaCase]:
            return sdpa_study._measure_shape(
                mx, length=8, head_dim=64, gqa=4, batch_sizes=(1, 2), window_size=3
            )

        first = measure()
        assert measure() == first
    assert {(c["mode"], c["mask"], c["batch_size"]) for c in first} == {
        (mode, mask, batch)
        for mode in ("decode", "prefill")
        for mask in ("causal", "sliding")
        for batch in (1, 2)
    }
    for case in first:
        assert case["words_per_row"] == (8 if case["mode"] == "prefill" else 1) * 4 * 64
        assert len(case["row_mismatches"]) == case["batch_size"]
        if case["batch_size"] == 1:
            assert case["row_mismatches"] == [0]
