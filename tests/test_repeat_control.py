from pathlib import Path

import pytest
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.store import read_run
from mbi.types import Completion, RepeatControl, Sampling, TokenLogprob


class ChangingFiller(FakeBackend):
    """Only the filler's second top-logprob changes sign on the second call."""

    calls = 0

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        self.calls += 1
        rows = super().generate(prompts, sampling=sampling)
        filler = rows[1]
        top = ((TokenLogprob(2, 0.0), TokenLogprob(3, -0.0 if self.calls == 2 else 0.0)),)
        return rows[0], Completion(filler.token_ids, filler.chosen_logprobs, top, filler.text)


def test_repeat_control_checks_all_rows_and_exact_float_bits() -> None:
    backend = ChangingFiller()
    rows = sweep(
        backend,
        build_prompts(2),
        batch_sizes=[2],
        slot_spec="0",
        sampling=Sampling(max_tokens=1),
        limit=1,
        repeat_control=2,
    )
    assert backend.calls == 3
    assert rows[0].repeat_control == RepeatControl(matches=1, trials=2)


def test_replay_repeats_the_same_control(tmp_path: Path) -> None:
    run = tmp_path / "control.jsonl"
    assert (
        main(
            [
                "run",
                "--repeat-control",
                "2",
                "--limit",
                "1",
                "--batch-sizes",
                "1,4",
                "--out",
                str(run),
            ]
        )
        == 0
    )
    out = tmp_path / "replay.jsonl"
    assert main(["replay", str(run), "--out", str(out)]) == 0
    for path in (run, out):
        manifest, rows = read_run(path)
        assert manifest.repeat_control == 2
        assert all(row.repeat_control == RepeatControl(2, 2) for row in rows)


def test_negative_count_fails_before_generation() -> None:
    backend = ChangingFiller()
    with pytest.raises(ValueError, match="nonnegative"):
        sweep(
            backend,
            build_prompts(2),
            batch_sizes=[2],
            slot_spec="0",
            sampling=Sampling(max_tokens=1),
            repeat_control=-1,
        )
    assert backend.calls == 0


def test_baseline_latency_excludes_repeat_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from mbi import runner

    elapsed = 0.0

    class TimedFake(FakeBackend):
        def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
            nonlocal elapsed
            elapsed += 0.25
            return super().generate(prompts, sampling=sampling)

    monkeypatch.setattr(runner.time, "perf_counter", lambda: elapsed)
    rows = sweep(
        TimedFake(),
        build_prompts(1),
        batch_sizes=[1],
        slot_spec="0",
        sampling=Sampling(max_tokens=1),
        repeat_control=3,
    )
    assert rows[0].latency_s == 0.25
    assert elapsed == 1.0
