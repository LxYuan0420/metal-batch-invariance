"""End-to-end regression gates without a model or network."""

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
