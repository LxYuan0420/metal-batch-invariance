"""Keep the checkpoint-free QSA probe independent of model loading."""

import json
import sys
from importlib import import_module, util
from pathlib import Path

import numpy as np
import pytest
from examples import qsa_batch_probe as probe
from mbi.metal_probe import metal_status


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


def test_segments_keep_order_across_plan_changes_and_grid_cutoff() -> None:
    counts = (32, 1, 32, 32, 32, 32, 32)
    assert probe._segments(counts, limit=3) == [slice(0, 1), slice(1, 2), slice(2, 5), slice(5, 7)]
    with pytest.raises(ValueError, match="one row"):
        probe._segments(counts, limit=0)


def test_strict_probe_detects_signed_zero_in_neighbor_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    solo = np.zeros((2, 1, 1), dtype=np.float32)
    batch = solo.copy()
    batch[1] = -0.0
    changes = probe._changed_words(batch, solo)
    assert changes.tolist() == [0, 1]
    with pytest.raises(ValueError, match="output shape"):
        probe._changed_words(batch, solo[:1])

    row = dict(
        case="short_neighbor",
        splits=32,
        rows=2,
        changed_words=int(changes[0]),
        max_abs_vs_fp64=0,
        native_exact_rows=int(np.count_nonzero(changes == 0)),
        direct={"exact_rows": 2},
        segmented={"exact_rows": 2},
    )
    evidence = {"results": {"float16": [row]}}
    out = tmp_path / "probe.json"
    monkeypatch.setattr(probe, "measure", lambda **kwargs: evidence)
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(out), "--require-invariant"])
    with pytest.raises(SystemExit, match="differs from isolated replay"):
        probe.main()
    assert json.loads(out.read_text()) == evidence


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
