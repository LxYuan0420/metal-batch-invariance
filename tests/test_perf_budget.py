"""Verify timing decisions without relying on the machine's current load."""

import json
from functools import partial
from pathlib import Path

import pytest
from mbi import cli, invariant
from mbi.backends.fake import FakeBackend
from mbi.manifest import InvariantManifest
from mbi.microbench.paired import PairedLatency, measure_group
from mbi.perf import run_perf
from mbi.perf_budget import Budget
from mbi.types import Completion, Sampling
from scripts.benchmark_qmm import report

_CONFIG = Path(__file__).parents[1] / "configs/perf-budget.toml"


@pytest.mark.parametrize(
    "contents",
    [
        "generation=1.5",
        "generation=1.5\ntypo=1",
        "qmm_tile32=1\ngeneration=true",
        "generation=1\nqmm_tile32=nan",
        "generation=0\nqmm_tile32=1",
    ],
)
def test_invalid_limits_are_rejected(tmp_path: Path, contents: str) -> None:
    config = tmp_path / "limits.toml"
    config.write_text(contents)
    with pytest.raises(ValueError, match=r"requires exactly|finite positive"):
        Budget.read(config)


def test_slow_projection_fails_after_recording_the_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = 0

    def operation() -> None:
        nonlocal now
        now += 100

    def slower() -> None:
        operation()
        operation()

    samples = measure_group(
        [operation],
        [slower],
        evaluate=lambda _: None,
        synchronize=lambda: None,
        repeats=25,
        clock_ns=lambda: now,
    )
    assert report({"slower": samples}, 1.5) == 3
    assert "2.000 to 2.000 | 1.5 | exceeded" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("times", "status", "verdict"),
    [
        ((1.5,) * 24 + (8.0,), 0, "pass"),
        ((1.4,) * 12 + (1.6,) * 13, 4, "inconclusive"),
    ],
)
def test_interval_controls_the_decision(
    times: tuple[float, ...], status: int, verdict: str, capsys: pytest.CaptureFixture[str]
) -> None:
    measurements = PairedLatency((1.0,) * len(times), times)
    assert report({"test": measurements}, 1.5) == status
    assert f"| {verdict} |" in capsys.readouterr().out


def test_budget_rejects_invalid_modes_and_preserves_config(tmp_path: Path) -> None:
    path = tmp_path / "budget.toml"
    path.write_bytes(_CONFIG.read_bytes())
    args = ["perf", "--budget", str(path), "--out", str(path)]
    assert cli.main([*args, "--compare"]) == 2
    args.extend(["--backend", "mlx-lm", "--model", "unused"])
    assert cli.main(args) == 2
    assert cli.main([*args, "--compare"]) == 2
    assert path.read_bytes() == _CONFIG.read_bytes()


@pytest.mark.parametrize(
    ("short", "status", "verdict"), [(False, 3, "exceeded"), (True, 4, "incomplete")]
)
def test_budget_preserves_trials_before_exit(
    short: bool, status: int, verdict: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0

    class TimedBackend(FakeBackend):
        name = "mlx-lm"

        def invariant_manifest(self) -> InvariantManifest:
            enabled = invariant.is_enabled()
            return InvariantManifest(enabled, ("test",) if enabled else ())

        def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            nonlocal now
            active = invariant.is_enabled()
            now += 2 if active else 1
            if short and active:
                sampling = Sampling(max_tokens=1)
            return super().generate(prompts, sampling=sampling)

    out, table = tmp_path / "run.json", tmp_path / "run.md"
    monkeypatch.setattr(cli, "open_backend", lambda *args, **kwargs: TimedBackend())
    monkeypatch.setattr(cli, "mlx_peak_memory", lambda: None)
    monkeypatch.setattr(cli, "run_perf", partial(run_perf, clock=lambda: now))
    code = cli.main(
        [
            "perf",
            "--backend",
            "mlx-lm",
            "--model",
            "local",
            "--compare",
            "--batch-sizes",
            "2",
            "--budget",
            str(_CONFIG),
            "--out",
            str(out),
            "--report",
            str(table),
        ]
    )
    assert code == status
    result = json.loads(out.read_text())
    assert result["budget"]["verdicts"] == {"2": verdict}
    assert result["comparisons"][0]["slowdown"]["ratio"] == 2
    assert result["modes"][1]["trials"][0]["output_tokens"] == (2 if short else 32)
    assert verdict in table.read_text()
