"""Check request boundaries and FP32 comparisons without a model download."""

import numpy as np
import pytest
from examples.qsa_model import (
    _agreement,
    _expert_sets,
    _next_input,
    _per_request,
    _prefill,
    _route_diff,
    _single_split_control,
    _Trace,
)


def test_chunked_prefill_preserves_tokens_and_only_forces_the_final_chunk() -> None:
    empty, mixed = _prefill(False)
    prefix, chunks = _prefill(True)
    assert not empty and len(prefix) == 256
    assert mixed["target"][0] == chunks["target"][0] == 0
    assert list(prefix) + list(chunks["target"][1]) == list(mixed["target"][1])
    assert mixed["neighbor"][0] == 1
    assert chunks["neighbor"] == (0, mixed["neighbor"][1])

    def splits(ends: range) -> int | None:
        kwargs = _single_split_control(dict, host_query_ends=np.array(ends))
        return kwargs.get("num_splits")

    assert splits(range(1, 257)) is None
    assert splits(range(257, 273)) == 1
    assert splits(range(273, 274)) is None


def test_projection_calls_keep_the_request_width() -> None:
    def project(x: np.ndarray) -> np.ndarray:
        return x + x.sum(axis=(0, 1), keepdims=True)

    # One decode token followed by three prompt tokens.
    packed = np.arange(8).reshape(1, 4, 2)
    decode, prefill = packed[:, :1], packed[:, 1:]
    expected = np.concatenate([project(decode), project(prefill)], axis=1)
    np.testing.assert_array_equal(_per_request(np, project, packed, [0, 1, 4]), expected)
    np.testing.assert_array_equal(_per_request(np, project, prefill, [0, 1, 4]), project(prefill))
    np.testing.assert_array_equal(_per_request(np, project, packed, [0, 4]), project(packed))
    with pytest.raises(ValueError, match="projection shape"):
        _per_request(np, project, packed[:, :2], [0, 1, 4])

    # GDN presents the next decode as [requests, 1, hidden].
    rows = packed[:, :2].transpose(1, 0, 2)
    np.testing.assert_array_equal(_per_request(np, project, rows, [0, 1, 2]), rows * 2)


def test_equal_greedy_tokens_can_hide_changed_next_token_logits() -> None:
    solo = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    batch = solo.copy()
    batch[0, 0] = -0.0
    assert _agreement(solo, batch) == (2, 3)
    with pytest.raises(ValueError, match="matching FP32"):
        _agreement(solo, batch[:1])
    batch[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        _agreement(solo, batch)


def test_experts_follow_input_positions_across_packed_and_separate_calls() -> None:
    # One target decode followed by a two-token neighbor prefill at two layers.
    packed = np.array([[[3, 2], [1, 0], [7, 0]]])
    calls = [[packed], [packed[:, :1], packed[:, 1:]]]
    target, neighbor = _expert_sets(calls, [1, 2], 2)
    assert calls == [[], []]
    np.testing.assert_array_equal(target, [[[2, 3], [2, 3]]])
    np.testing.assert_array_equal(neighbor, [[[0, 1], [0, 1]], [[0, 7], [0, 7]]])
    reordered = _expert_sets([[packed[..., ::-1]]], [1, 2], 2)[1]
    assert _route_diff(neighbor[:, :1], reordered) == (0, "")
    changed = neighbor.copy()
    changed[1, 1] = [0, 1]
    assert _route_diff(neighbor, changed) == (1, "input 1, layer 1: [0, 7] -> [0, 1]")
    with pytest.raises(ValueError, match="layer 0"):
        _expert_sets([[packed]], [1, 1], 2)
    with pytest.raises(ValueError, match="layer 0"):
        _expert_sets(calls, [1, 2], 2)
    with pytest.raises(ValueError, match="trace shapes"):
        _route_diff(neighbor, target)


def test_replay_uses_solo_history_after_a_changed_prediction() -> None:
    predictions = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    solo = _Trace(predictions, np.array([[[0, 1]], [[0, 1]]]))
    changed = predictions[0]
    assert _next_input(changed, None, 1) == 1
    assert _next_input(changed, solo, 1) == 0
