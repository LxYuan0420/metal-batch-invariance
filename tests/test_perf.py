import json
import os
from pathlib import Path

from mbi import invariant
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.perf import PeakMemory, run_perf
from mbi.prompts import build_prompts
from mbi.types import Completion, Sampling


def test_measured_pairs_exclude_warmup_and_alternate_order() -> None:
    now = 0.0
    seen: list[tuple[bool, tuple[str, ...]]] = []
    reset_at = []

    class TimedFake(FakeBackend):
        def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            nonlocal now
            enabled = invariant.is_enabled()
            seen.append((enabled, tuple(prompts)))
            now += 100.0 if len(seen) <= 2 else 2.0 if enabled else 1.0
            return super().generate(prompts, sampling=sampling)

    run = run_perf(
        TimedFake(),
        build_prompts(3),
        batch_sizes=(2,),
        model=None,
        mode="compare",
        warmups=1,
        repeats=5,
        sampling=Sampling(max_tokens=4),
        clock=lambda: now,
        peak=PeakMemory(lambda: reset_at.append(now), lambda: 256),
    )
    assert [flag for flag, _ in seen] == [
        True,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
    ]
    assert len({batch for _, batch in seen}) == 1
    assert len(reset_at) == len(seen)
    stock, active = run.modes
    assert stock.summary.p50_s == 1 and active.summary.p50_s == 2
    assert stock.summary.tokens_per_s == 8 and active.summary.tokens_per_s == 4
    assert active.summary.first_token_s is None and active.summary.peak_bytes == 256
    assert active.swapped_ops == ()
    comparison = run.comparisons[0].slowdown
    assert (comparison.repeats, comparison.ratio, comparison.ci_low, comparison.ci_high) == (
        5,
        2,
        2,
        2,
    )
    assert not invariant.is_enabled()


def test_cli_compare_saves_raw_trials_with_real_token_counts(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "perf.json"
    report = tmp_path / "perf.md"
    assert (
        main(
            [
                "perf",
                "--compare",
                "--batch-sizes",
                "1,2",
                "--max-tokens",
                "3",
                "--repeats",
                "5",
                "--out",
                str(out),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text())
    assert len(payload["modes"]) == 4
    assert len(payload["comparisons"]) == 2
    for row in payload["modes"]:
        assert len(row["trials"]) == row["summary"]["repeats"] == 5
        assert all(t["output_tokens"] == row["batch_size"] * 3 for t in row["trials"])
    assert "95%" in report.read_text()


def test_compare_requires_five_measured_pairs(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    assert main(["perf", "--compare", "--repeats", "4", "--out", str(out)]) == 2
    assert not out.exists()


def test_stock_measurement_rejects_ambient_invariant_mode(tmp_path: Path) -> None:
    with invariant.use_invariant():
        assert main(["perf", "--mode", "off", "--out", str(tmp_path / "out")]) == 2
        assert invariant.is_enabled()


def test_hardlinked_output_preserves_prompt_bytes(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("original corpus")
    out = tmp_path / "perf.json"
    os.link(prompts, out)
    assert main(["perf", "--prompts", str(prompts), "--out", str(out)]) == 2
    assert prompts.read_text() == "original corpus"
