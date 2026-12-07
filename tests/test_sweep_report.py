import json
from dataclasses import replace
from pathlib import Path

import pytest
from mbi import sweep_report
from mbi.cli import main
from mbi.store import read_run
from mbi.sweep_report import write_sweep_report
from mbi.types import RepeatControl

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "quick.toml"


def test_sweep_report_exposes_wilson_intervals_small_sample_warning_and_repeat_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["sweep", str(CONFIG), "--out", str(tmp_path)]) == 0
    assert write_sweep_report(tmp_path) == 8

    rows = json.loads((tmp_path / "sweep-report.json").read_text(encoding="utf-8"))
    assert len(rows) == 8
    for row in rows:
        assert row["n_identical"] == 3
        assert row["pairs"] == 3
        assert row["small_sample"] is True
        assert 0.0 < row["ci_low"] < 1.0
        assert row["ci_high"] == 1.0
        assert row["repeat_control"] == []

    md = (tmp_path / "sweep-report.md").read_text(encoding="utf-8")
    assert "small sample (n < 100) in 8/8 cells" in md
    assert "3/3 (95% CI 43.9-100.0)" in md
    assert "## Repeat control" not in md

    # Attach repeat control counts to loaded rows and verify sweep report surfaces them.
    real_read_run = read_run

    def read_with_controls(path: Path):
        manifest, records = real_read_run(path)
        tagged = tuple(
            replace(rec, repeat_control=RepeatControl(matches=2, trials=2)) for rec in records
        )
        return manifest, tagged

    monkeypatch.setattr(sweep_report, "read_run", read_with_controls)
    assert write_sweep_report(tmp_path) == 8
    rows_ctrl = json.loads((tmp_path / "sweep-report.json").read_text(encoding="utf-8"))
    assert rows_ctrl[0]["repeat_control"]
    assert rows_ctrl[0]["repeat_control"][0]["matches"] == 6
    assert rows_ctrl[0]["repeat_control"][0]["trials"] == 6
    md_ctrl = (tmp_path / "sweep-report.md").read_text(encoding="utf-8")
    assert "## Repeat control" in md_ctrl
    assert "6/6 (95% CI 61.0-100.0)" in md_ctrl
