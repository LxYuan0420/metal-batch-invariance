import json
from pathlib import Path

import pytest
from mbi.backends.fake import FakeBackend
from mbi.cli import main
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.store import read_run
from mbi.types import Completion, RepeatControl, Sampling, TokenLogprob


class ChangingSecondRow(FakeBackend):
    """Only the second row's second top-logprob changes sign on the second call."""

    calls = 0

    def generate(self, prompts: list[str], *, sampling: Sampling) -> tuple[Completion, ...]:
        self.calls += 1
        rows = super().generate(prompts, sampling=sampling)
        second = rows[1]
        top = ((TokenLogprob(2, 0.0), TokenLogprob(3, -0.0 if self.calls == 2 else 0.0)),)
        return rows[0], Completion(second.token_ids, second.chosen_logprobs, top, second.text)


@pytest.mark.parametrize(("slot", "target_matches"), [("0", 2), ("1", 1)])
def test_repeat_control_checks_all_rows_and_exact_float_bits(
    slot: str, target_matches: int
) -> None:
    backend = ChangingSecondRow()
    rows = sweep(
        backend,
        build_prompts(2),
        batch_sizes=[2],
        slot_spec=slot,
        sampling=Sampling(max_tokens=1),
        limit=1,
        repeat_control=2,
    )
    assert backend.calls == 3
    assert rows[0].repeat_control == RepeatControl(1, 2, target_matches)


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
        assert all(row.repeat_control == RepeatControl(2, 2, 2) for row in rows)


def test_repeat_target_persistence_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "control.jsonl"
    args = ["run", "--repeat-control", "2", "--limit", "1", "--batch-sizes", "2", "--slots", "0"]
    assert main([*args, "--out", str(path)]) == 0
    header, row = map(json.loads, path.read_bytes().splitlines())
    assert row["repeat_control"].pop("target_matches") == 2
    row["repeat_control"]["matches"] = 1

    def load() -> RepeatControl | None:
        path.write_text(f"{json.dumps(header)}\n{json.dumps(row)}\n")
        return read_run(path)[1][0].repeat_control

    for bad in (0, 3, True, 1.5):
        row["repeat_control"]["target_matches"] = bad
        with pytest.raises(ValueError, match="repeat control"):
            load()
    row["repeat_control"]["target_matches"] = 2
    assert load() == RepeatControl(1, 2, 2)
    del row["repeat_control"]["target_matches"]
    header["schema_version"] = "1.4"
    assert load() == RepeatControl(1, 2)


def test_negative_count_fails_before_generation() -> None:
    backend = ChangingSecondRow()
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
