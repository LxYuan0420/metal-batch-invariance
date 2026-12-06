import math

from hypothesis import given, settings
from hypothesis import strategies as st
from mbi.backends.fake import FakeBackend
from mbi.metrics import (
    compare_runs,
    compare_to_reference,
    first_divergence,
    logprob_gaps,
    partial_kl,
    summarize,
)
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.types import Sampling, TokenLogprob


def test_identical_distributions_have_zero_kl() -> None:
    step = (TokenLogprob(1, 0.0), TokenLogprob(2, math.log(0.25)))
    assert partial_kl(step, step) == 0.0
    assert partial_kl((), step) is None
    assert first_divergence((1, 2), (1, 2)) is None
    assert first_divergence((1, 2), (1, 2, 3)) == 2
    assert first_divergence((1, 9), (1, 8)) == 1


@settings(max_examples=30, derandomize=True)
@given(
    left=st.lists(st.integers(min_value=0, max_value=20), min_size=0, max_size=8),
    right=st.lists(st.integers(min_value=0, max_value=20), min_size=0, max_size=8),
)
def test_divergence_index_is_the_first_mismatch(left: list[int], right: list[int]) -> None:
    index = first_divergence(left, right)
    if index is None:
        assert left == right
        return
    assert left[:index] == right[:index]
    if index < len(left) and index < len(right):
        assert left[index] != right[index]
    else:
        assert index == min(len(left), len(right))
    assert first_divergence(right, left) == index


def test_summary_counts_a_known_flip() -> None:
    prompts = build_prompts(4)
    sampling = Sampling(max_tokens=5)
    records = sweep(
        FakeBackend(diverge_at=2),
        prompts,
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=sampling,
        limit=2,
    )
    pairs = compare_to_reference(records)
    summary = summarize(pairs)
    assert summary.n_pairs == 2
    assert summary.n_identical == 0
    assert summary.pct_identical == 0.0
    assert summary.divergence_hist == ((2, 2),)
    assert summary.median_first_divergence == 2
    assert summary.max_abs_logprob == 0.5
    assert summary.mean_partial_kl is not None
    assert summary.mean_partial_kl > 0


def test_compare_runs_falls_back_to_slot_zero() -> None:
    prompts = build_prompts(3)
    sampling = Sampling(max_tokens=3)
    reference = sweep(
        FakeBackend(),
        prompts,
        batch_sizes=(1,),
        slot_spec="0",
        sampling=sampling,
        limit=1,
    )
    candidate = sweep(
        FakeBackend(diverge_at=0),
        prompts,
        batch_sizes=(2,),
        slot_spec="last",
        sampling=sampling,
        limit=1,
    )
    pairs = compare_runs(reference, candidate)
    assert len(pairs) == 1
    assert pairs[0].identical is False
    same = summarize(compare_runs(reference, reference))
    assert same.n_identical == 1
    assert same.divergence_hist == ()
    assert logprob_gaps((), ()) == (None, None)
    skipped = compare_to_reference(candidate)
    assert skipped == ()


def test_empty_summary() -> None:
    summary = summarize(())
    assert summary.n_pairs == 0
    assert summary.pct_identical == 0.0
    assert summary.slowdown is None
