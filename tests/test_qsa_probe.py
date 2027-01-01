"""Keep the checkpoint-free QSA probe independent of model loading."""

import json
from importlib import import_module, util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mbi.cli import main
from mbi.invariant.qsa import plan_splits, row_indices, run_plan
from mbi.metal_probe import metal_status
from mbi.microbench import qsa as probe


def test_sparse_probe_routes_pages_and_selects_only_complete_groups() -> None:
    short = probe._groups(32)
    np.testing.assert_array_equal(short[-8:], np.arange(8))
    assert np.all(short[:-8] == -1)
    selected = probe._groups(probe.END)
    assert len(np.unique(selected)) == probe.TOPK
    assert selected[0] == 0 and selected[-1] == probe.END // probe.GROUP - 1
    assert np.any(np.diff(selected) > 1)

    ids = np.arange(2 * probe.END, dtype=np.float32).reshape(2, probe.END, 1, 1)
    pages = probe._paged(ids)
    for request, table in enumerate(probe.TABLES):
        logical = pages[table, :, 0, 0].ravel()
        np.testing.assert_array_equal(logical[: probe.END], ids[request, :, 0, 0])
        assert np.isnan(logical[probe.END :]).all()


def test_host_plan_restores_interleaved_rows_and_only_chunks_split_work() -> None:
    ends = (2305, 32, 32, 2305, 32, 2305, 32)
    observed = []

    def select(single: tuple[int, ...]) -> int:
        observed.append(single)
        return {2305: 32, 32: 1}[single[0]]

    plan = plan_splits(ends, select, limit=2)
    assert observed == [(2305,), (32,)]
    assert plan.groups == ((0, 3), (5,), (1, 2, 4, 6))
    assert plan.splits == (32, 1, 1, 32, 1, 32, 1)
    packed = np.arange(len(ends))

    def submit(rows: slice | tuple[int, ...], count: int) -> np.ndarray:
        idx, host = row_indices(np, rows)
        np.testing.assert_array_equal(packed[idx], packed[host])
        return packed[idx] * count

    np.testing.assert_array_equal(run_plan(np, plan, submit), packed * plan.splits)
    with pytest.raises(ValueError, match="one row"):
        plan_splits(ends, select, limit=0)


def test_plan_never_drops_or_repeats_rows() -> None:
    ends = (1, 2, 3)
    for offsets in [(0, 2), (1, 3), (0, 1, 1, 3), (0, 2, 1, 3)]:
        with pytest.raises(ValueError, match="offsets"):
            plan_splits(ends, len, limit=3, offsets=offsets)
    with pytest.raises(ValueError, match="at least one"):
        plan_splits((), len, limit=3)
    # Geometry already fills the native grid with one row. No partials are needed.
    assert plan_splits(ends, len, limit=0).groups == ((0, 1, 2),)


def test_prefill_keeps_its_own_solo_schedule() -> None:
    ends = (2305, 2275, 2276, 2277)
    plan = plan_splits(ends, lambda span: 32 if len(span) == 1 else 16, offsets=(0, 1, 4), limit=32)
    assert plan.splits == (32, 16, 16, 16)
    assert plan.groups == ((0,), (1, 2, 3))
    assert plan.restore is None


def test_qsa_rejects_invalid_arguments_before_loading_engine(tmp_path: Path) -> None:
    assert main(["qsa", "--out", str(tmp_path)]) == 2
    assert main(["qsa", "--timing-pairs", "-1"]) == 2
    path = tmp_path / "shard.safetensors"
    assert main(["qsa", "--qkv-shard", str(path)]) == 2
    path.write_bytes(b"keep")
    assert main(["qsa", "--qkv-shard", str(path), "--out", str(path)]) == 2
    assert path.read_bytes() == b"keep"


@pytest.mark.metal
def test_qwen4_shard_uses_first_half_of_each_query_head(tmp_path: Path) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    mx = import_module("mlx.core")
    path = tmp_path / "layer.safetensors"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="invalid --qkv-shard"):
        probe._projected_inputs(mx, path)

    prefix = "model.layers.3.self_attn."
    weights = {}
    for name, heads in (("q", probe.HEADS), ("k", probe.KV_HEADS), ("v", probe.KV_HEADS)):
        channels = heads * probe.WIDTH * (2 if name == "q" else 1)
        linear = prefix + name + "_proj."
        weights[linear + "weight"] = mx.zeros((channels, 256), mx.uint32)
        weights[linear + "scales"] = mx.ones((channels, 32), mx.bfloat16)
        weights[linear + "biases"] = mx.ones((channels, 32), mx.bfloat16)
        if name != "v":
            weights[prefix + name + "_norm.weight"] = mx.ones((probe.WIDTH,), mx.bfloat16)
    # Negate only the per-head gate channels. The query must not change.
    mx.save_safetensors(str(path), weights)
    baseline = probe._projected_inputs(mx, path)
    key = prefix + "q_proj.biases"
    biases = weights[key].reshape(probe.HEADS, 2, probe.WIDTH, -1)
    biases[:, 1] = -biases[:, 1]
    weights[key] = biases.reshape(weights[key].shape)
    mx.save_safetensors(str(path), weights)
    changed = probe._projected_inputs(mx, path)
    assert changed.weights_sha256 != baseline.weights_sha256
    np.testing.assert_array_equal(baseline.queries, changed.queries)
    assert np.any(baseline.queries != 0)
    del weights[key]
    mx.save_safetensors(str(path), weights)
    with pytest.raises(ValueError, match=r"q_proj\.biases"):
        probe._projected_inputs(mx, path)


def test_strict_probe_detects_signed_zero_in_neighbor_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    solo = np.zeros((2, 1, 2), dtype=np.float32)
    batch = solo.copy()
    batch[1, 0, 0] = -0.0
    changes = probe._changed_words(batch, solo)
    assert changes.tolist() == [0, 1]
    with pytest.raises(ValueError, match="output shape"):
        probe._changed_words(batch, solo[:1])

    row: dict[str, Any] = dict(
        case="short_neighbor",
        by_request=None,
        splits=32,
        rows=2,
        changed_words=int(changes[0]),
        max_abs_vs_fp64=0,
        native_exact_rows=int(np.count_nonzero(changes == 0)),
        native_changed_words_by_row=changes.tolist(),
        direct={"exact_rows": 2, "changed_words_by_row": [0, 0]},
        segmented={"exact_rows": 2, "changed_words_by_row": [0, 0]},
    )
    evidence = {"split_override": "explicit", "results": {"float16": [row]}}
    out = tmp_path / "probe.json"
    monkeypatch.setattr(probe, "measure", lambda **kwargs: evidence)
    assert main(["qsa", "--out", str(out), "--require-invariant"]) == 1
    assert json.loads(out.read_text()) == evidence
    assert "native row 1 (1 word)" in capsys.readouterr().out
    assert main(["qsa"]) == 0
    row["segmented"] = {"exact_rows": 1, "changed_words_by_row": [2, 0]}
    assert main(["qsa"]) == 1
    assert "planned row 0 (2 words)" in capsys.readouterr().out


@pytest.mark.parametrize("explicit", [False, True])
def test_replay_tracks_request_pages_and_row_schedules(explicit: bool) -> None:
    """Use the last visible V as a row fingerprint and its split count as a marker."""

    class PageReader:
        _TARGET_THREADGROUPS = 64
        _MMA_BLOCK_H = 8

        @staticmethod
        def _mma_tile_kv(width: int, itemsize: int) -> int:
            return 16

        @staticmethod
        def _select_splits(ends: tuple[int, ...], **geometry: int) -> int:
            return 2 if len(ends) <= 16 and max(ends) == probe.END else 1

        def paged_qsa_attention(
            self,
            q: np.ndarray,
            k: np.ndarray,
            v: np.ndarray,
            pages: np.ndarray,
            requests: np.ndarray,
            selected: np.ndarray,
            ends: np.ndarray,
            *,
            host_query_ends: np.ndarray,
            num_splits: int | None = None,
            **kwargs: Any,
        ) -> np.ndarray:
            np.testing.assert_array_equal(ends, host_query_ends)
            page, offset = np.divmod(ends - 1, probe.BLOCK)
            output = q.copy()
            output[:, : probe.KV_HEADS] = v[pages[requests, page], offset]
            output[:, -1, 0] = num_splits or self._select_splits(tuple(ends.tolist()))
            return output

    rows = probe._measure(np, PageReader(), np.float16, timing_pairs=0, explicit=explicit)
    by_case = {row["case"]: row for row in rows}
    short = by_case["short_neighbor"]
    mixed = by_case["mixed"]
    assert mixed["by_request"]["row_splits"] == (2,) + (1,) * 31
    assert mixed["segmented"]["row_splits"][-1] == 2
    assert mixed["by_request"]["exact_rows"] == 32
    assert mixed["native_changed_words_by_row"] == [1] + [0] * 30 + [1]
    assert mixed["by_request"]["native_changed_words_by_row"] == [1] + [0] * 31
    assert mixed["by_request"]["changed_words_by_row"] == [0] * 32
    assert short["changed_words"] == 0
    assert short["native_changed_words_by_row"] == [0, 1]
    assert short["neighbor_changed_with_target_splits"] == 1
    assert short["native_exact_rows"] == 1
    chunked = by_case["chunked"]
    assert chunked["slot"] == 15
    request = chunked["by_request"]
    assert request["offsets"] == (0, 16, 111)
    assert request["row_splits"] == (2,) * 16 + (1,) * 95
    assert request["native_changed_words_by_row"] == [1] * 16 + [0] * 95
    assert request["exact_rows"] == 111
    for row in rows:
        for schedule in ("direct", "segmented"):
            assert row[schedule]["exact_rows"] == row["rows"]
            assert row[schedule]["changed_words_by_row"] == [0] * row["rows"]


@pytest.mark.metal
def test_qsa_matches_fp64_and_replays_with_solo_splits() -> None:
    """Allow drift in native scheduling, require exact bits for the fixed control."""
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    if util.find_spec("vllm_metal") is None:
        pytest.skip("install a QSA-enabled vllm-metal checkout")
    module = "vllm_metal.attention.impls.qsa"
    if util.find_spec(module) is None:
        pytest.skip("this vllm-metal installation predates QSA")
    qsa = import_module(module)
    if not hasattr(qsa, "_select_splits") or not hasattr(qsa, "_TARGET_THREADGROUPS"):
        pytest.skip("the unified Split-KV launcher is unavailable")
    original = qsa._select_splits
    results = probe.measure(timing_pairs=2)["results"]
    assert qsa._select_splits is original
    # Accuracy ceilings for this geometry, separate from the exact control.
    for dtype, atol in (("float16", 5e-4), ("bfloat16", 2e-3)):
        rows = {row["case"]: row for row in results[dtype]}
        assert rows.keys() == probe.CASES.keys()
        assert rows["solo"]["changed_words"] == 0
        for case, offsets in (("mixed", (0, 1, 32)), ("chunked", (0, 16, 111))):
            request = rows[case]["by_request"]
            assert request["offsets"] == offsets
            assert request["exact_rows"] == rows[case]["rows"]
        for row in rows.values():
            assert row["max_abs_vs_fp64"] <= atol
            assert row["direct"]["max_abs_vs_fp64"] <= atol
            assert sum(row["segmented"]["segment_lengths"]) == row["rows"]
            for schedule in ("direct", "segmented"):
                assert row[schedule]["exact_rows"] == row["rows"]
                for arm in ("stock_ms", "fixed_ms"):
                    assert len(row[schedule]["timing"][arm]) == 2
            if row["rows"] == 2:
                assert row["changed_with_solo_splits"] == 0
            if row["splits"] == row["solo_splits"]:
                assert row["changed_words"] == 0
