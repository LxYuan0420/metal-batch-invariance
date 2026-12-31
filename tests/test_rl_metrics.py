"""Check teacher-forced score parity against known full-vocabulary distributions."""

import math

import numpy as np
import pytest
from examples.rl_metrics import ParityMetrics, compare_scores


def test_chosen_scores_and_distribution_kl_are_independent() -> None:
    # Unchosen tokens exchange mass in row zero. A constant shift changes only
    # the reported scores in row one, where the sampler chose token two.
    sampler = np.array([[math.log(0.6), math.log(0.3), math.log(0.1)], [-2, -1, 0]], np.float32)
    trainer = sampler.copy()
    trainer[0] = np.log([0.6, 0.15, 0.25])
    trainer[1] -= 0.5
    result = compare_scores([0, 2], sampler, trainer)
    assert result.tokens == 2
    assert result.exact == 1
    assert result.max_abs_gap == 0.5
    expected = (0.3 * math.log(2) + 0.1 * math.log(0.4)) / 2
    assert result.mean_kl == pytest.approx(expected)


def test_bits_distinguish_signed_zero_and_only_sampled_ids_count() -> None:
    sampler = np.array([[0, -3], [-4, 0]], np.float32)
    assert compare_scores([0, 1], sampler, sampler) == ParityMetrics(2, 2, 0.0, 0.0)
    trainer = sampler.copy()
    trainer[1, 1] = -0.0
    assert compare_scores([0, 1], sampler, trainer) == ParityMetrics(2, 1, 0.0, 0.0)


def test_gap_uses_emitted_token_even_when_trainer_winner_changes() -> None:
    sampler = np.array([[-1000, 0]], np.float32)
    trainer = np.array([[0, -900]], np.float32)
    assert compare_scores([1], sampler, trainer) == ParityMetrics(1, 0, 900.0, 900.0)


def test_reject_misaligned_or_empty_scores() -> None:
    rows = np.zeros((2, 3), np.float32)
    for ids, sampler, trainer in (
        ([1], rows, rows),
        ([1, 2], rows[:, 0], rows[:, 0]),
        ([1, 2], rows, rows[:1]),
        ([1, 2], rows, rows[:, :2]),
        ([], rows[:0], rows[:0]),
        ([0, -1], rows, rows),
        ([3, 0], rows, rows),
    ):
        with pytest.raises(ValueError):
            compare_scores(ids, sampler, trainer)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_reject_nonfinite_unchosen_scores(value: float) -> None:
    valid = np.zeros((1, 2), np.float32)
    invalid = np.array([[0, value]], np.float32)
    with pytest.raises(ValueError, match="finite"):
        compare_scores([0], valid, invalid)
    with pytest.raises(ValueError, match="finite"):
        compare_scores([0], invalid, valid)
