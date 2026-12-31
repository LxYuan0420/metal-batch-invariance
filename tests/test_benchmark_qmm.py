"""Exercise the opt-in projection profile independently of the worker budget."""

import json
import sys
from pathlib import Path

import pytest
from mbi.metal_probe import metal_status
from mbi.microbench.paired import PairedLatency
from scripts import benchmark_qmm


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--solo-profile", __file__], "choose a new output file"),
        (["--budget", "limits.toml", "--solo-profile", "profile.json"], "not allowed"),
    ],
)
def test_invalid_profile_args(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    message: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_qmm", *args])
    with pytest.raises(SystemExit) as exc:
        benchmark_qmm.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.metal
def test_profile_records_paired_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    available, reason = metal_status()
    if not available:
        pytest.skip(reason)
    path = tmp_path / "runs" / "profile.json"
    shapes = ((896, 128, 2), (4864, 896, 1))
    monkeypatch.setattr(benchmark_qmm, "_SOLO_GROUPS", shapes)
    monkeypatch.setattr(sys, "argv", ["benchmark_qmm", "--solo-profile", str(path)])
    assert benchmark_qmm.main() == 0
    profile = json.loads(path.read_text())
    assert profile["batch_size"] == 32
    for group, shape in zip(profile["groups"], shapes, strict=True):
        assert (group["k"], group["n"], group["calls"]) == shape
        pairs = PairedLatency(**group["timing"])
        assert len(pairs.stock_ms) == len(pairs.fixed_ms) == 25
        assert pairs.median_ratio > 0
