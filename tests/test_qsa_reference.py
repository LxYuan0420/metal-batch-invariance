"""Analytic checks for the sparse attention reference without a Metal device."""

import numpy as np
import pytest
from mbi.microbench.qsa_reference import reference_row


def test_skips_masked_groups_and_appends_the_open_group() -> None:
    query = np.zeros((1, 1), dtype=np.float32)
    keys = np.zeros((7, 1, 1), dtype=np.float32)
    values = np.arange(1, 8, dtype=np.float32).reshape(keys.shape)
    keys[2:4] = values[2:4] = np.nan
    result = reference_row(query, keys, values, np.array([-1, 0, 2]), group_size=2, scale=1)
    assert result.dtype == np.float64
    assert result.shape == query.shape
    assert result.item() == pytest.approx((1 + 2 + 5 + 6 + 7) / 5)


def test_contiguous_query_heads_share_keys_and_values_at_large_offsets() -> None:
    query = np.array([[1], [-1], [1], [-1]], dtype=np.float32)
    keys = np.array([[[2002], [1998]], [[1998], [2002]]], dtype=np.float32)
    values = np.array([[[1], [10]], [[-1], [-10]]], dtype=np.float32)
    result = reference_row(query, keys, values, np.array([0]), group_size=2, scale=0.5)
    expected = np.tanh(1.0) * np.array([[1], [-1], [-10], [10]])
    np.testing.assert_allclose(result, expected, rtol=1e-15)


def test_small_score_gap_when_only_the_tail_is_visible() -> None:
    query = np.ones((1, 1), dtype=np.float32)
    values = np.array([[[1]], [[-1]]], dtype=np.float32)
    gap = 2.0**-17
    result = reference_row(query, values * gap, values, np.array([-1]), group_size=4, scale=1)
    assert abs(result.item() - np.tanh(gap)) <= np.finfo(np.float64).eps


@pytest.mark.parametrize("groups", [[-1], [0, -1], [-2, 1], [0, 0], [1, 0], [2]])
def test_rejects_empty_or_invalid_group_selection(groups: list[int]) -> None:
    query = np.ones((1, 1), dtype=np.float32)
    cache = np.ones((4, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match=r"no visible tokens|complete group IDs"):
        reference_row(query, cache, cache, np.array(groups), group_size=2, scale=1)
