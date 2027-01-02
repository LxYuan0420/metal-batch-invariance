"""End-to-end regression gates without a model or network."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mbi.cli import main
from mbi.store import read_run, write_run

_CHECK = ["check", "--backend", "fake"]


def test_check_without_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(_CHECK) == 0
    out = capsys.readouterr().out
    assert "20/20" in out and "10/10 token sequences" in out
    assert main([*_CHECK, "--diverge-at", "2"]) == 3
    err = capsys.readouterr().err
    assert '"p000"' in err and "token index 2" in err and "batch 8" in err
    assert "--batch-sizes 8 --slots 0" in err and "--target" in err
    assert not list(tmp_path.iterdir())


def test_saved_solo_catches_shared_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ref.jsonl"
    assert main([*_CHECK, "--out", str(path)]) == 0
    compare = [*_CHECK, "--reference", str(path)]
    assert main(compare) == 0
    manifest, rows = read_run(path)
    assert manifest.repeat_control == 1 and manifest.batch_sizes == (1, 8)
    # The current run still agrees with itself. Only baseline scores changed.
    solo = rows[0]
    completion = replace(
        solo.completion, chosen_logprobs=(-0.25, *solo.completion.chosen_logprobs[1:])
    )
    write_run(path, manifest, (replace(solo, completion=completion), *rows[1:]))
    assert main(compare) == 3
    assert "Saved solo vs current mismatch" in capsys.readouterr().err
    assert main([*compare, "--max-tokens", "17"]) == 2
    assert main([*compare, "--limit", "11"]) == 2
    before = path.read_bytes()
    assert main([*compare, "--out", str(path)]) == 2
    assert path.read_bytes() == before
    write_run(path, manifest, rows[:-1])
    assert main(compare) == 2


def test_check_rejects_self_comparison() -> None:
    assert main([*_CHECK, "--batch-size", "1"]) == 2


def test_check_custom_target_matrix_and_verdict(tmp_path: Path) -> None:
    prompts = tmp_path / "cases.jsonl"
    prompts.write_text(
        "".join(
            json.dumps(dict(index=i, category="short", prompt_id=name, text=f"private query {i}"))
            + "\n"
            for i, name in enumerate(("neighbor", "case"))
        )
    )
    run = tmp_path / "ref.jsonl"
    report = tmp_path / "ci" / "check.json"
    cmd = [*_CHECK, "--prompts", str(prompts), "--target", "case", "--json", str(report)]
    assert main([*cmd, "--out", str(run)]) == 0
    assert json.loads(report.read_text())["passed"]
    grid = [
        *cmd,
        "--reference",
        str(run),
        "--batch-sizes",
        "2,4",
        "--slots",
        "0,mid,last",
        "--repeat-control",
        "3",
    ]
    assert main(grid) == 0
    data = json.loads(report.read_text())
    assert data["passed"] and data["expected_batch_pairs"] == 5
    assert len(data["saved_solo_vs_current"]) == 6
    assert {(p["batch_size_cand"], p["slot"]) for p in data["solo_vs_batch"]} == {
        (2, 0),
        (2, 1),
        (4, 0),
        (4, 2),
        (4, 3),
    }
    assert len(data["repeats"]) == 6
    assert all(
        r["matches"] == r["trials"] == 3 and r["prompt_id"] == "case" for r in data["repeats"]
    )
    assert main([*grid, "--diverge-at", "2"]) == 3
    failed = json.loads(report.read_text())
    assert not failed["passed"]
    assert failed["checks"] == {
        "repeats": True,
        "solo_vs_batch": False,
        "saved_solo_vs_current": False,
    }
    assert any(p["first_divergence"] == 2 for p in failed["solo_vs_batch"])
    assert "private query" not in report.read_text()


def test_check_rejects_invalid_plans_and_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    assert main([*_CHECK, "--out", str(path)]) == 0
    before = path.read_bytes()
    for extra in (
        ["--batch-sizes", "1,8"],
        ["--batch-sizes", "4,4"],
        ["--batch-sizes", "2,4", "--slots", "2"],
        ["--target", "p001", "--limit", "1"],
        ["--target", "unknown"],
        ["--repeat-control", "0"],
        ["--out", str(path)],
        ["--reference", str(path)],
        ["--prompts", str(path)],
    ):
        assert main([*_CHECK, "--json", str(path), *extra]) == 2
        assert path.read_bytes() == before
