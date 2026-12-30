"""Check paired latency boundaries without a device or wall clock."""

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext

import pytest
from mbi.microbench.paired import PairedLatency, measure_group, measure_pair


def test_warmup_and_alternating_pairs_exclude_setup_and_teardown() -> None:
    now = 0
    events: list[str] = []
    arms: list[bool] = []

    @contextmanager
    def prepare(fixed: bool) -> Generator[Callable[[], None], None, None]:
        nonlocal now
        arms.append(fixed)
        events.append("setup")
        now += 10_000_000

        def run() -> None:
            nonlocal now
            events.append("run")
            now += len(arms) * 1_000_000

        yield run
        events.append("teardown")
        now += 20_000_000

    def synchronize() -> None:
        nonlocal now
        events.append("sync")
        now += 500_000

    def clock() -> int:
        events.append("clock")
        return now

    samples = measure_pair(prepare, repeats=2, synchronize=synchronize, clock_ns=clock)

    assert arms == [False, True, False, True, True, False]
    assert (
        events
        == ["setup", "sync", "run", "sync", "teardown"] * 2
        + ["setup", "sync", "clock", "run", "sync", "clock", "teardown"] * 4
    )
    assert samples == PairedLatency(stock_ms=(3.5, 6.5), fixed_ms=(4.5, 5.5))


def test_failing_measured_call_releases_its_context() -> None:
    released: list[bool] = []

    @contextmanager
    def prepare(fixed: bool) -> Generator[Callable[[], None], None, None]:
        def run() -> None:
            if len(released) == 2:
                raise RuntimeError("projection failed")

        try:
            yield run
        finally:
            released.append(fixed)

    with pytest.raises(RuntimeError, match="projection failed"):
        measure_pair(prepare, repeats=1, synchronize=lambda: None, clock_ns=lambda: 1)
    assert released == [False, True, False]


@pytest.mark.parametrize("repeats", [0, -1])
def test_rejects_invalid_repeats_before_setup(repeats: int) -> None:
    with pytest.raises(ValueError, match="repeats"):
        measure_pair(
            lambda _: pytest.fail("unexpected setup"), repeats=repeats, synchronize=lambda: None
        )


@pytest.mark.parametrize("stop", [10, 9])
def test_rejects_nonpositive_duration(stop: int) -> None:
    clock = iter((10, stop))
    with pytest.raises(ValueError, match="duration"):
        measure_pair(
            lambda _: nullcontext(lambda: None),
            repeats=1,
            synchronize=lambda: None,
            clock_ns=lambda: next(clock),
        )


def test_aggregate_each_pair_before_taking_the_median() -> None:
    group = PairedLatency((2, 20, 8), (10, 22, 4))
    calls = group.per_call(2)
    assert calls == PairedLatency((1, 10, 4), (5, 11, 2))
    assert calls.median_delta_ms == 1
    assert calls.median_ratio == pytest.approx(1.1)


def test_group_uses_each_layer_and_one_evaluation_per_arm() -> None:
    batches: list[list[object]] = []
    ticks = iter((0, 6_000_000, 8_000_000, 16_000_000))
    timing = measure_group(
        [lambda: 2, lambda: 3],
        [lambda: 5, lambda: 7],
        evaluate=batches.append,
        synchronize=lambda: None,
        repeats=1,
        clock_ns=lambda: next(ticks),
    )
    assert batches == [[2, 3], [5, 7]] * 2
    assert timing == PairedLatency((3.0,), (4.0,))
    with pytest.raises(ValueError, match="same positive number"):
        measure_group([lambda: 2], [], evaluate=batches.append, synchronize=lambda: None, repeats=1)
