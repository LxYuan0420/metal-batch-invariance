"""Check request boundaries and FP32 comparisons without a model download."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from examples import qsa_model
from examples.qsa_model import (
    _agreement,
    _expert_sets,
    _next_input,
    _per_request,
    _prefill,
    _print_solo,
    _report_request,
    _route_diff,
    _single_split_control,
    _Trace,
)


def test_unpatched_launcher_requires_explicit_native_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @dataclass
    class Args:
        num_experts: int = 8
        num_experts_per_tok: int = 8

    fixture = SimpleNamespace(
        paged_qsa_attention=lambda: None,
        TINY_INDEXER={},
        _tiny_qwen4_language_model=lambda **kw: SimpleNamespace(args=Args()),
    )
    trace = _Trace(np.eye(2, dtype=np.float32), np.array([[[0, 1]], [[0, 1]]]))

    def generate(*args: object, **kwargs: object) -> dict[str, _Trace]:
        assert kwargs.get("attention") is None
        return {"target": trace, "neighbor": trace}

    monkeypatch.setattr(qsa_model, "import_module", lambda name: fixture)
    monkeypatch.setattr(qsa_model, "_generate", generate)
    with pytest.raises(SystemExit, match="--native"):
        qsa_model.main([])
    qsa_model.main(["--native"])
    report = capsys.readouterr().out
    assert "Native QSA only" in report
    assert "native   packed" in report and "native   per request" in report
    assert "planned" not in report


def test_solo_fingerprints_distinguish_weights_logits_and_experts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    weights = [("a", np.ones(2, np.float16)), ("b", np.zeros(2, np.float16))]
    trace = _Trace(np.eye(2, dtype=np.float32), np.array([[[0, 1]], [[0, 1]]]))

    def fields() -> list[str]:
        _print_solo(8092, "target", weights, trace)
        return capsys.readouterr().out.splitlines()

    original = fields()
    assert original[1] == "FP16 8092 target IDs [0, 1]"
    assert "expert sets 2 " in original[2]
    weights.reverse()
    assert fields() == original
    trace.logits[0, 1] = -0.0
    signed = fields()
    assert signed[:3] == original[:3] and signed[3] != original[3]
    trace.experts[1, 0, 1] = 2
    changed = fields()
    assert changed[:2] == signed[:2] and changed[2] != signed[2] and changed[3] == signed[3]
    weights[0][1][0] = 1
    updated = fields()
    assert updated[0] != changed[0] and updated[1:] == changed[1:]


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


def test_report_separates_replay_from_a_changed_continuation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logits = np.eye(3, dtype=np.float32)
    solo = _Trace(logits, np.array([[[0, 1]], [[1, 2]], [[0, 2]]]))
    assert _report_request("exact", solo, solo, solo)
    replay = _Trace(logits[[1, 1, 2]], solo.experts)
    generated = _Trace(logits[[1, 2, 0]], solo.experts[[0, 2, 1]])
    assert not _report_request("packed", solo, replay, generated)
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == ["packed", "2/3", "0/3", "7/9", "0/3"]
    assert "step 0: 0 -> 1" in lines[2]
    assert "[0, 1, 2], 2/3 changed sets" in lines[3]
    # A matching greedy continuation can still hide drift in the generated trace.
    assert not _report_request("routing", solo, solo, _Trace(logits, generated.experts))
    assert not _report_request("scores", solo, solo, _Trace(2 * logits, solo.experts))
