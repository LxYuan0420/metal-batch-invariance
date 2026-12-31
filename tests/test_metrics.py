import math
from dataclasses import replace
from itertools import zip_longest

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mbi.backends.fake import FakeBackend
from mbi.metrics import (
    SMALL_SAMPLE_THRESHOLD,
    AnswerChanges,
    compare_pair,
    compare_runs,
    compare_to_reference,
    first_divergence,
    format_rate_ci,
    logprob_gaps,
    partial_kl,
    summarize,
    summarize_answer_changes,
    summarize_cells,
    summarize_repeat_controls,
    wilson_interval,
)
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.types import Generation, HttpCompletion, RepeatControl, Sampling, TokenLogprob

_TOKENS = st.lists(st.integers(min_value=0, max_value=20), max_size=8)
# Keep the established Wilson sample size on PRs and use the larger nightly profile.
_WILSON_SETTINGS = settings(max_examples=max(200, settings().max_examples))


def _top_k(weights: dict[int, int]) -> dict[int, float]:
    """Reserve one unit of probability mass outside the returned top-k."""
    total = sum(weights.values()) + 1
    return {token: math.log(mass / total) for token, mass in weights.items()}


_TOP_K = st.dictionaries(
    st.integers(min_value=0, max_value=31),
    st.integers(min_value=1, max_value=256),
    min_size=1,
    max_size=8,
).map(_top_k)


def test_identical_distributions_have_zero_kl() -> None:
    step = (TokenLogprob(1, 0.0), TokenLogprob(2, math.log(0.25)))
    assert partial_kl(step, step) == 0.0
    assert partial_kl((), step) is None
    assert first_divergence((1, 2), (1, 2)) is None
    assert first_divergence((1, 2), (1, 2, 3)) == 2
    assert first_divergence((1, 9), (1, 8)) == 1


def test_partial_kl_preserves_sharp_finite_logprobs() -> None:
    dominant = TokenLogprob(0, 0.0)
    sharp = (dominant, TokenLogprob(1, -800.0))
    balanced = tuple(TokenLogprob(i, -math.log(2)) for i in range(2))
    assert partial_kl(balanced, sharp) == pytest.approx(400.0 - math.log(2))
    assert partial_kl(sharp, balanced) == pytest.approx(math.log(2))
    # The missing token in the candidate receives the documented -80 log floor.
    assert partial_kl(sharp, (dominant,)) == pytest.approx(math.log1p(math.exp(-80)), abs=0)
    assert partial_kl(sharp, sharp) == 0.0


@given(prefix=_TOKENS, left_tail=_TOKENS, right_tail=_TOKENS)
def test_property_divergence_index_is_the_first_mismatch(
    prefix: list[int], left_tail: list[int], right_tail: list[int]
) -> None:
    left, right = prefix + left_tail, prefix + right_tail
    expected = next((i for i, (a, b) in enumerate(zip_longest(left, right)) if a != b), None)
    assert first_divergence(left, right) == first_divergence(right, left) == expected


@given(left=_TOP_K, right=_TOP_K)
@example(left=_top_k({1: 1, 2: 3}), right=_top_k({1: 2, 2: 6}))
@example(left=_top_k({1: 1, 2: 3}), right=_top_k({2: 3, 3: 1}))
@example(left=_top_k({1: 1}), right=_top_k({2: 1}))
@example(
    left={0: -4.605170249938965, 1: -0.0100503358989954},
    right={0: -4.605170249938965, 1: -0.010050336830317974},
)
def test_property_partial_kl_matches_normalized_union(
    left: dict[int, float], right: dict[int, float]
) -> None:
    support = sorted(left.keys() | right.keys())
    # The metric assigns a log probability of -80 to each missing top-k token.
    log_floor = -80.0

    def normalized(logprobs: dict[int, float]) -> list[float]:
        mass = [math.exp(logprobs.get(token, log_floor)) for token in support]
        total = math.fsum(mass)
        return [x / total for x in mass]

    expected = math.fsum(
        a * math.log(a / b) for a, b in zip(normalized(left), normalized(right), strict=True)
    )
    reference = tuple(TokenLogprob(*item) for item in left.items())
    candidate = tuple(TokenLogprob(*item) for item in right.items())
    actual = partial_kl(reference, candidate)
    assert actual is not None
    assert actual >= 0.0
    # Each token contributes one rounded term at up to the scale of the log floor.
    tolerance = len(support) * math.ulp(log_floor)
    assert actual == pytest.approx(expected, abs=tolerance, rel=0.0)
    assert partial_kl(reference[::-1], candidate[::-1]) == actual
    assert partial_kl(reference, reference) == 0.0


def test_wilson_interval_known_points_endpoints_and_validation() -> None:
    assert format_rate_ci(97, 100) == "97/100 (95% CI 91.5-99.0)"
    assert format_rate_ci(0, 0) == "0/0 (n/a)"
    lo0, hi0 = wilson_interval(0, 100)
    assert lo0 == 0.0
    assert hi0 == pytest.approx(0.03699, abs=1e-4)
    lo1, hi1 = wilson_interval(100, 100)
    assert hi1 == 1.0
    assert lo1 == pytest.approx(1.0 - hi0, abs=1e-12)
    with pytest.raises(ValueError, match="trials"):
        wilson_interval(0, 0)
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(-1, 5)
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(6, 5)
    with pytest.raises(ValueError, match="integers"):
        wilson_interval(True, 5)
    with pytest.raises(ValueError, match="z"):
        wilson_interval(1, 5, z=0.0)
    with pytest.raises(ValueError, match="z"):
        wilson_interval(1, 5, z=float("nan"))


@_WILSON_SETTINGS
@given(
    trials=st.integers(min_value=1, max_value=10_000),
    data=st.data(),
)
def test_property_wilson_interval_bounds_containment_and_symmetry(
    trials: int, data: st.DataObject
) -> None:
    successes = data.draw(st.integers(min_value=0, max_value=trials))
    low, high = wilson_interval(successes, trials)
    rate = successes / trials
    assert 0.0 <= low <= rate <= high <= 1.0
    if successes == 0:
        assert low == 0.0
    if successes == trials:
        assert high == 1.0
    comp_low, comp_high = wilson_interval(trials - successes, trials)
    assert low == pytest.approx(1.0 - comp_high, abs=1e-12)
    assert high == pytest.approx(1.0 - comp_low, abs=1e-12)


@_WILSON_SETTINGS
@given(
    trials=st.integers(min_value=1, max_value=2_000),
    scale=st.integers(min_value=2, max_value=10),
    data=st.data(),
)
def test_property_wilson_interval_shrinks_as_sample_size_grows(
    trials: int, scale: int, data: st.DataObject
) -> None:
    successes = data.draw(st.integers(min_value=0, max_value=trials))
    lo_small, hi_small = wilson_interval(successes, trials)
    lo_large, hi_large = wilson_interval(successes * scale, trials * scale)
    assert (hi_large - lo_large) < (hi_small - lo_small)


@_WILSON_SETTINGS
@given(
    trials=st.integers(min_value=1, max_value=2_000),
    data=st.data(),
)
def test_property_wilson_interval_is_strictly_monotone_in_successes(
    trials: int, data: st.DataObject
) -> None:
    successes = data.draw(st.integers(min_value=0, max_value=trials - 1))
    lo_a, hi_a = wilson_interval(successes, trials)
    lo_b, hi_b = wilson_interval(successes + 1, trials)
    assert lo_a < lo_b
    assert hi_a < hi_b


def test_score_agreement_requires_complete_scores_for_the_same_nonempty_answer() -> None:
    def row(completion: HttpCompletion) -> Generation:
        return Generation("p", 0, 0, 1, completion, 0.0, completion.output_count)

    pieces = HttpCompletion((), (-0.0, -0.25), (), "hi", token_pieces=("h", "i"))
    ref = row(pieces)
    equal = row(replace(pieces, chosen_logprobs=(0.0, -0.25)))
    changed = row(replace(pieces, chosen_logprobs=(0.0, -0.5)))
    assert compare_pair(ref, equal).scores_identical is True
    assert compare_pair(ref, changed).scores_identical is False
    assert compare_pair(ref, equal, text_only=True).scores_identical is None
    for scores in ((), (0.0, None)):
        missing = row(replace(pieces, chosen_logprobs=scores))
        assert compare_pair(ref, missing).scores_identical is None
        assert compare_pair(missing, ref).scores_identical is None
        assert compare_pair(missing, missing).scores_identical is None
    empty = row(HttpCompletion((), (), (), ""))
    assert compare_pair(empty, empty).scores_identical is None


def test_summary_counts_a_known_flip_and_cell_stats() -> None:
    prompts = build_prompts(4)
    sampling = Sampling(max_tokens=5)
    records = sweep(
        FakeBackend(diverge_at=2),
        prompts,
        batch_sizes=(1, 4),
        slot_spec="0,last",
        sampling=sampling,
        limit=2,
    )
    pairs = compare_to_reference(records)
    summary = summarize(pairs)
    assert summary.n_pairs == 4
    assert summary.n_unique_prompts == 2
    assert summary.pooled_repeats_prompts is True
    assert summary.n_identical == 0
    assert summary.n_scored == summary.n_identical_scores == 0
    assert summary.pct_identical == 0.0
    assert summary.ci_low == 0.0
    assert summary.ci_high is not None and summary.ci_high > 0.0
    assert summary.divergence_hist == ((2, 4),)
    assert summary.median_first_divergence == 2
    assert summary.max_abs_logprob == 0.5
    assert summary.mean_partial_kl is not None
    assert summary.mean_partial_kl > 0
    assert len(summary.cells) == 2
    assert summary.small_sample_cells == 2
    assert all(cell.small_sample for cell in summary.cells)
    assert [(cell.batch_size_cand, cell.slot) for cell in summarize_cells(pairs)] == [
        (4, 0),
        (4, 3),
    ]


def test_repeat_control_aggregation_by_run_and_shape() -> None:
    prompts = build_prompts(4)
    records = sweep(
        FakeBackend(),
        prompts,
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=2),
        limit=2,
    )
    assert summarize_repeat_controls(None) == ()
    assert summarize_repeat_controls({"run": records}) == ()

    tagged = [
        replace(
            rec,
            repeat_control=RepeatControl(
                matches=2 if rec.batch_size == 1 else 1,
                trials=2,
                target_matches=None if rec.batch_size == 1 and rec.prompt_index == 0 else 2,
            ),
        )
        for rec in records
    ]
    rows = summarize_repeat_controls({"run": tagged})
    assert [(row.run, row.batch_size, row.slot, row.matches, row.trials) for row in rows] == [
        ("run", 1, 0, 4, 4),
        ("run", 4, 0, 2, 4),
    ]
    assert rows[0].ci_high == 1.0
    assert rows[1].rate == 0.5
    assert [row.target_matches for row in rows] == [None, 4]
    assert rows[0].first_batch_mismatch is None
    assert rows[1].first_batch_mismatch == "p000"
    assert rows[1].first_target_mismatch is None
    assert summarize_repeat_controls({"run": tagged[::-1]}) == rows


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
    assert same.n_unique_prompts == 1
    assert same.pooled_repeats_prompts is False
    assert same.divergence_hist == ()
    assert logprob_gaps((), ()) == (None, None)
    skipped = compare_to_reference(candidate)
    assert skipped == ()


def test_empty_summary_and_large_cell_has_no_small_sample_flag() -> None:
    summary = summarize(())
    assert summary.n_pairs == 0
    assert summary.n_unique_prompts == 0
    assert summary.pct_identical == 0.0
    assert summary.ci_low is None and summary.ci_high is None
    assert summary.cells == ()
    assert summary.small_sample_cells == 0
    assert summary.slowdown is None

    prompts = build_prompts(SMALL_SAMPLE_THRESHOLD)
    records = sweep(
        FakeBackend(),
        prompts,
        batch_sizes=(1, 2),
        slot_spec="0",
        sampling=Sampling(max_tokens=1, top_logprobs=1),
        limit=SMALL_SAMPLE_THRESHOLD,
    )
    large = summarize(compare_to_reference(records))
    assert large.n_pairs == SMALL_SAMPLE_THRESHOLD
    assert large.n_unique_prompts == SMALL_SAMPLE_THRESHOLD
    assert large.pooled_repeats_prompts is False
    assert large.small_sample_cells == 0
    assert large.cells[0].small_sample is False


def test_answer_changes_separate_stable_answers_from_candidate_drift() -> None:
    def run(answers: list[tuple[int, int]]) -> list[Generation]:
        return [
            Generation(str(i), i, 0, batch, HttpCompletion((token,), (), (), str(token)), 0, 1)
            for i, (solo, mixed) in enumerate(answers)
            for batch, token in ((1, solo), (4, mixed))
        ]

    reference = run([(1, 1)] * 3 + [(1, 2)] * 5)
    candidate = run([(1, 1), (2, 2), (1, 2), (1, 1), (1, 1), (2, 2), (3, 3), (1, 2)])
    changes = summarize_answer_changes(reference, candidate[::-1])
    assert changes == (
        AnswerChanges(4, 0, False, solo_only=2, batch_only=1, neither=1, candidate_differs=1),
        AnswerChanges(4, 0, True, both=1, neither=1, candidate_differs=1),
    )
    assert [row.n_pairs for row in changes] == [5, 3]
    # Drop one solo control and a different target's batched row.
    assert summarize_answer_changes(reference[1:], candidate[:-1]) == (
        AnswerChanges(4, 0, False, solo_only=2, batch_only=1, neither=1),
        AnswerChanges(4, 0, True, neither=1, candidate_differs=1),
    )


def test_answer_changes_require_compatible_evidence_or_explicit_text() -> None:
    def pair(first: HttpCompletion, second: HttpCompletion) -> list[Generation]:
        return [Generation("p", 0, 0, 1, first, 0, 1), Generation("p", 0, 1, 2, second, 0, 1)]

    pieces = HttpCompletion((), (), (), "x", token_pieces=("x",))
    spaced = HttpCompletion((), (), (), " x", token_pieces=(" x",))
    text = HttpCompletion((), (), (), " x", text_token_count=1)
    reference = pair(pieces, spaced)
    expected = (AnswerChanges(2, 1, False, batch_only=1),)
    assert summarize_answer_changes(reference, pair(spaced, spaced)) == expected
    different_piece = replace(spaced, token_pieces=("Ġx",))
    assert summarize_answer_changes(reference, pair(spaced, different_piece)) == (
        AnswerChanges(2, 1, False, candidate_differs=1),
    )
    assert summarize_answer_changes(reference, pair(text, spaced)) == ()
    assert summarize_answer_changes(reference, pair(text, text), text_only=True) == expected
    assert (
        summarize_answer_changes(pair(replace(text, text="x"), text), pair(text, text)) == expected
    )


def test_compare_partial_grids_use_only_shared_physical_cells() -> None:
    one, four = sweep(
        FakeBackend(),
        build_prompts(2),
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=2),
        limit=1,
    )
    last = replace(four, slot=3, latency_s=42)
    other_prompt = replace(one, prompt_id="other")
    candidate = [
        replace(one, batch_size=2),
        last,
        other_prompt,
        replace(other_prompt, batch_size=4),
    ]
    for reference in ([one, four, last, other_prompt], [other_prompt, last, four, one]):
        pairs = compare_runs(reference, candidate)
        assert [(p.batch_size_ref, p.slot, p.prompt_id) for p in pairs] == [
            (4, 3, last.prompt_id),
            (1, 0, other_prompt.prompt_id),
        ]
        assert pairs[0].latency_s_ref == last.latency_s
    assert compare_runs([one, four], [last]) == ()
    assert compare_runs([four], [replace(last, batch_size=8)]) == ()
    across = compare_runs([last], [replace(last, batch_size=8)])
    assert [(pair.batch_size_ref, pair.batch_size_cand, pair.slot) for pair in across] == [
        (4, 8, 3)
    ]
    assert compare_runs([last], [other_prompt]) == ()
    assert summarize_answer_changes([one, four, last, other_prompt], candidate) == ()
    assert summarize_answer_changes([one], [one, four]) == ()
    assert summarize_answer_changes([four], [one, four]) == ()
    matched = [one, four, last, replace(one, batch_size=2)]
    assert summarize_answer_changes(matched, matched) == (
        AnswerChanges(2, 0, True, both=1),
        AnswerChanges(4, 0, True, both=1),
        AnswerChanges(4, 3, True, both=1),
    )


def test_duplicate_measurements_cannot_inflate_pair_counts() -> None:
    rows = sweep(
        FakeBackend(),
        build_prompts(2),
        batch_sizes=(2,),
        slot_spec="0",
        sampling=Sampling(max_tokens=1),
        limit=1,
    )
    duplicates = rows + rows
    with pytest.raises(ValueError, match="duplicate reference cell"):
        compare_runs(duplicates, rows)
    with pytest.raises(ValueError, match="duplicate candidate cell"):
        compare_runs(rows, duplicates)
    with pytest.raises(ValueError, match="duplicate run cell"):
        compare_to_reference(duplicates)
