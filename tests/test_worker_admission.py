"""Check the worker trace before comparing outputs across arrival schedules."""

import pytest
from examples.worker_admission import verify_steps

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
