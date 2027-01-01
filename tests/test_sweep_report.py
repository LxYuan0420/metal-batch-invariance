import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from mbi import sweep, sweep_report
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.store import read_run
from mbi.sweep_report import CellResult, render_sweep_report, write_sweep_report
from mbi.types import RepeatControl

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "quick.toml"


def test_invalid_json_destination_preserves_previous_sweep_report(tmp_path: Path) -> None:
    assert main(["sweep", str(CONFIG), "--out", str(tmp_path)]) == 0
    report = tmp_path / "sweep-report.md"
    report.write_text("previous results")
    (tmp_path / "sweep-report.json").mkdir()
    assert main(["sweep-report", str(tmp_path)]) == 2
    assert report.read_text() == "previous results"


def test_sweep_report_exposes_wilson_intervals_small_sample_warning_and_repeat_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["sweep", str(CONFIG), "--out", str(tmp_path)]) == 0
    assert write_sweep_report(tmp_path) == 8

    rows = json.loads((tmp_path / "sweep-report.json").read_text(encoding="utf-8"))
    assert len(rows) == 8
    for row in rows:
        assert row["repeat_control"] == []
        assert row["first_divergence_histogram"] == {}
        if row["cell"]["batch_size"] == 1:
            assert row["pairs"] == row["n_identical"] == 0
            assert row["pct_identical"] is row["max_abs_logprob"] is None
            assert row["ci_low"] is row["ci_high"] is None
            assert row["small_sample"] is False
        else:
            assert row["pairs"] == row["n_identical"] == 3
            assert row["pct_identical"] == 100
            assert row["small_sample"] is True
            assert 0.0 < row["ci_low"] < 1.0
            assert row["ci_high"] == 1.0

    md = (tmp_path / "sweep-report.md").read_text(encoding="utf-8")
    assert "small sample (n < 100) in 6/6 cells" in md
    assert md.count("3/3 (95% CI 43.9-100.0)") == 6
    assert md.count("| 1 | 0 | — | — | — | solo reference |") == 2
    assert "## Repeat control" not in md

    # Attach repeat control counts to loaded rows and verify sweep report surfaces them.
    real_read_run = read_run

    def read_with_controls(path: Path):
        manifest, records = real_read_run(path)
        tagged = tuple(
            replace(rec, repeat_control=RepeatControl(matches=2, trials=2, target_matches=2))
            for rec in records
        )
        return manifest, tagged

    monkeypatch.setattr(sweep_report, "read_run", read_with_controls)
    assert write_sweep_report(tmp_path) == 8
    rows_ctrl = json.loads((tmp_path / "sweep-report.json").read_text(encoding="utf-8"))
    solo = next(row for row in rows_ctrl if row["cell"]["batch_size"] == 1)
    assert solo["pairs"] == 0
    (control,) = solo["repeat_control"]
    assert control["matches"] == control["trials"] == control["target_matches"] == 6
    md_ctrl = (tmp_path / "sweep-report.md").read_text(encoding="utf-8")
    assert "## Repeat control" in md_ctrl
    assert "| Whole batch | Target |" in md_ctrl
    assert "6/6 (95% CI 61.0-100.0) | 6/6 (95% CI 61.0-100.0)" in md_ctrl
    restored = [CellResult.from_dict(row) for row in rows_ctrl]
    assert restored[0].repeat_control[0].matches == 6
    assert json.loads(json.dumps([asdict(result) for result in restored])) == rows_ctrl
    assert render_sweep_report(restored) == md_ctrl

    del control["target_matches"]
    legacy = CellResult.from_dict(solo)
    assert legacy.repeat_control[0].target_matches is None
    solo_md = render_sweep_report([legacy])
    assert "6/6 (95% CI 61.0-100.0) | n/a |" in solo_md
    assert "small sample" not in solo_md


def test_sweep_report_counts_first_divergence_by_output_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sweep, "open_backend", lambda *args, **kwargs: FakeBackend(diverge_at=2))
    assert main(["sweep", str(CONFIG), "--out", str(tmp_path)]) == 0
    assert write_sweep_report(tmp_path) == 8
    rows = json.loads((tmp_path / "sweep-report.json").read_text(encoding="utf-8"))
    for row in rows:
        result = CellResult.from_dict(row)
        expected = {} if result.cell.batch_size == 1 else {"2": 3}
        assert result.first_divergence_histogram == expected
