"""Check the worker trace before comparing outputs across arrival schedules."""

from types import SimpleNamespace

import pytest
from examples.admission_trace import (
    Observation,
    RequestTrace,
    TraceStep,
    first_change,
    prefill_span,
)
from examples.worker_admission import verify_steps
from mbi.hooks import observe_layer_calls

IDS = ("a", "b", "c")
LENGTHS = (16, 10, 17)
FIRST = {"a": 16, "b": 10}
NEXT = {"a": 1, "b": 1, "c": 17}


def test_split_admission_ignores_bookkeeping_and_later_decode() -> None:
    verify_steps([{}, FIRST, {}, NEXT, {"b": 1}], IDS, LENGTHS, 2)


def test_joint_admission_followed_by_decode() -> None:
    verify_steps([{"a": 16, "b": 10, "c": 17}, {"a": 1, "b": 1, "c": 1}], IDS, LENGTHS, 3)


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [FIRST, {}],
        [{"a": 16, "c": 10}, NEXT],
        [{"a": 16, "b": 9}, NEXT],
        [FIRST, {"a": 1, "b": 1, "d": 17}],
        [FIRST, {"a": 1, "b": 2, "c": 17}],
        [FIRST, {"a": 1, "b": 1, "c": 16}],
    ],
)
def test_reject_unverified_admission(steps: list[dict[str, int]]) -> None:
    with pytest.raises(ValueError):
        verify_steps(steps, IDS, LENGTHS, 2)


def test_rollover_requires_the_replacement_and_the_surviving_decode() -> None:
    startup = [FIRST, {"a": 1, "b": 1}]
    replacement = {"b": 1, "c": 17}
    for gap in ([], [{"b": 1}]):
        verify_steps([*startup, *gap, replacement], IDS, LENGTHS, 2, rollover=True)
    for bad in (NEXT, {"c": 17}, {"b": 1, "c": 1}):
        with pytest.raises(ValueError, match="requested split"):
            verify_steps([*startup, bad], IDS, LENGTHS, 2, rollover=True)


def test_trace_excludes_decode_prefix_and_other_prefills() -> None:
    a = SimpleNamespace(req_id="a", prompt_len=2, token_ids=[3, 4])
    b = SimpleNamespace(req_id="b", prompt_len=1, token_ids=[5])
    packed = [1, 2, 3, 4, 5]
    for key, expected in (("a", [3, 4]), ("b", [5])):
        span, tokens = prefill_span([a, b], key)
        assert packed[span] == list(tokens) == expected
    a.prompt_len = None
    with pytest.raises(ValueError, match="complete prefill"):
        prefill_span([a, b], "a")
    with pytest.raises(ValueError, match="missing"):
        prefill_span([a, b], "c")


def test_trace_distinguishes_projection_drift_from_inherited_changes() -> None:
    class Block:
        def __call__(self, value: str) -> str:
            return value.upper()

    q, k = Block(), Block()
    original = Block.__call__

    def forward() -> None:
        q("x")
        k("y")

    observations = observe_layer_calls((q, k), forward, lambda args, out: (args[0], out))
    assert observations == (("x", "X"), ("y", "Y"))
    assert Block.__call__ is original
    base = (Observation("q", "x", "X"), Observation("k", "y", "Y"))
    assert first_change(base, base) is None
    assert first_change(base, (base[0], Observation("k", "w", "Y"))) == "input of k"
    assert (
        first_change(base, (Observation("q", "x", "Z"), base[1])) == "q output on identical input"
    )
    with pytest.raises(ValueError, match="misaligned"):
        first_change(base, base[::-1])


def test_decode_follows_request_across_slot_changes_and_stops_at_unequal_inputs() -> None:
    request = SimpleNamespace(req_id="a", prompt_len=2, token_ids=[3, 4])
    other = SimpleNamespace(token_ids=[9])
    op = Observation("q", "x", "y")
    baseline, current = RequestTrace(0), RequestTrace(0)
    for trace in (baseline, current):
        assert trace._span([request], [], "a") == (slice(-2, None), None)
        trace.steps.append(TraceStep(2, None, (op,)))
        assert trace._span([], [("b", other), ("a", request)], "a") == (slice(1, 2), 4)
        trace.steps.append(TraceStep(2, 4, (op,)))
        assert trace._span([], [("a", request)], "a") == (slice(0, 1), 4)
        trace.steps.append(TraceStep(1, 4, (op,)))
        trace.verify([3, 4], [4, 4, 8])

    assert baseline.compare(current) == "all observed operations match"
    current.steps[-1] = TraceStep(3, 4, (Observation("q", "x", "z"),))
    assert baseline.compare(current) == "token 2 (packed rows 1 to 3)   q output on identical input"
    current.steps[-1] = TraceStep(3, 7, (op,))
    current.verify([3, 4], [4, 7, 8])
    assert baseline.compare(current) == "token 1 changed after the observed operations"
    with pytest.raises(ValueError, match="returned token sequence"):
        current.verify([3, 4], [4, 4, 8])
    with pytest.raises(ValueError, match="missing from worker decode"):
        current._span([], [("b", other)], "a")
