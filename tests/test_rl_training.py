"""Check policy scores at the training boundary and the offline reward report."""

import csv
import math
import sys
from pathlib import Path

import pytest
from examples.rl.report import report
from examples.rl.run import Config, main, train
from mbi.metal_probe import metal_status
from scripts.result_sources import read_json


def test_report_uses_sampled_actions_and_detects_signed_zero() -> None:
    step = {
        "step": 1,
        "digit": 3,
        "actions": [1, 0, 1],
        "sampler": [-math.log(2), 0.0, -math.log(2)],
        "stock": [0.0, 0.0, 0.0],
        "matched": [-math.log(2), -0.0, -math.log(2)],
    }
    result = report({"config": {"steps": 1, "group_size": 3}, "steps": [step]})
    (row,) = csv.DictReader(result.csv.splitlines())
    assert float(row["reward"]) == 2 / 3
    assert float(row["stock_max_abs_ratio_error"]) == 1
    assert float(row["matched_max_abs_ratio_error"]) == 0
    assert not result.exact


def test_recorded_training_run() -> None:
    path = Path(__file__).parents[1] / "results/rl-training-m2-max.json.gz"
    run = read_json(path)
    result = report(run)
    assert result.exact
    rows = list(csv.DictReader(result.csv.splitlines()))
    assert len(rows) == 200
    assert all(float(row["matched_max_abs_ratio_error"]) == 0 for row in rows)
    assert sum(float(row["stock_max_abs_ratio_error"]) > 0 for row in rows) == 199
    assert sum(float(row["reward"]) for row in rows[:40]) * 8 == 176
    assert sum(float(row["reward"]) for row in rows[-40:]) * 8 == 313
    run["steps"][0]["sampler"][0] = False
    with pytest.raises(ValueError, match="sampler logprob"):
        report(run)


def test_training_rejects_file_output_before_loading_metal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "existing"
    path.write_text("original")
    monkeypatch.setattr(sys, "argv", ["run", "--out", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "must be a directory" in capsys.readouterr().err
    assert path.read_text() == "original"


@pytest.mark.metal
def test_training_checks_scores_before_each_update() -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    config = Config(seed=260, steps=8, group_size=8, learning_rate=0.01)
    run = train(config)
    assert run == train(config)
    assert report(run).exact
    first, *rest = run["steps"]
    assert sorted(step["digit"] for step in run["steps"]) == list(range(2, 10))
    assert len(set(first["sampler"])) == 1
    assert any(score != first["sampler"][0] for step in rest for score in step["sampler"])
