"""Seed replay and actual step coverage for the staggered Metal experiment."""

import gzip
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from examples.staggered import (
    BUDGETS,
    MODEL_LIMIT,
    Step,
    failed_seeds,
    scenario,
    verify_layout,
)
from hypothesis import given
from hypothesis import strategies as st


@given(st.integers(min_value=0))
def test_seed_replays_independently_and_leaves_room_for_arrivals(seed: int) -> None:
    budget, rows = scenario(seed)
    scenario(seed + 1)
    assert scenario(seed) == (budget, rows)
    assert {scenario(seed + i)[0] for i in range(len(BUDGETS))} == set(BUDGETS)
    early, probe, late = rows
    assert early.arrival == probe.arrival == 0
    assert len(early.tokens) < budget < len(probe.tokens)
    assert max(len(r.tokens) + r.output for r in rows) <= MODEL_LIMIT
    # Early completion and probe prefill fit before the last arrival.
    assert early.output <= late.arrival
    assert len(probe.tokens) + len(early.tokens) + early.output - 1 <= budget * late.arrival
    # One probe decode token leaves budget - 1 for each late prefill chunk.
    assert budget <= len(late.tokens) <= 2 * (budget - 1)
    assert late.arrival + 2 + late.output - 1 < probe.output


def test_require_actual_overlap_even_if_all_token_counts_match() -> None:
    # Seed 0 schedule observed with the 0.34 CPU scheduler.
    budget, rows = scenario(0)
    decode = Step({}, ("probe",))
    steps = [
        Step({"early": 8, "probe": 8}, ()),
        Step({"probe": 15}, ("early",)),
        Step({"probe": 8}, ("early",)),
        decode,
        decode,
        Step({"late": 15}, ("probe",)),
        Step({"late": 6}, ("probe",)),
        Step({}, ("probe", "late")),
        *[decode] * 6,
    ]
    verify_layout(rows, steps, budget)
    solo = [Step({"probe": 16}, ()), Step({"probe": 15}, ()), *[decode] * 11]
    verify_layout((rows[1],), solo, budget)
    with pytest.raises(ValueError, match="never decoded"):
        verify_layout(rows, [*steps[:7], decode, Step({}, ("late",)), *steps[8:]], budget)
    with pytest.raises(ValueError, match="incomplete"):
        verify_layout(rows, steps[:-1], budget)


def test_partial_or_repeated_seeds_cannot_pass(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    cases = range(7, 9)
    passed = json.dumps({"seed": 7, "solo": [3], "mixed": [3]}) + "\n"
    failed = json.dumps({"seed": 8, "solo": [3], "mixed": [4]}) + "\n"
    path.write_text(failed + passed)
    assert failed_seeds(path, cases) == [8]
    for invalid in (passed, passed * 2, failed + passed * 2):
        path.write_text(invalid)
        with pytest.raises(ValueError, match="seed"):
            failed_seeds(path, cases)


def test_saved_worker_traces_replay_from_seeds(tmp_path: Path) -> None:
    """The published inputs and execution layouts must replay on a CPU."""
    archive = Path(__file__).resolve().parents[1] / "results/staggered-m2-max.jsonl.gz"
    trace = tmp_path / "measurements.jsonl"
    trace.write_bytes(gzip.decompress(archive.read_bytes()))
    assert failed_seeds(trace, range(200)) == []
    with trace.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            budget, requests = scenario(row["seed"])
            assert row["max_num_batched_tokens"] == budget
            assert row["requests"] == json.loads(json.dumps([asdict(r) for r in requests]))
            assert len(row["solo"]) == requests[1].output
            for arm, plan in (("solo_steps", (requests[1],)), ("mixed_steps", requests)):
                steps = [Step(s["prefill"], tuple(s["decode"])) for s in row[arm]]
                verify_layout(plan, steps, budget)
