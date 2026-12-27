import math

import pytest
from mbi.perf_stats import Slowdown, Trial, slowdown, summarize


def test_summary_uses_interpolated_tail_latencies_and_total_generated_tokens() -> None:
    trials = [
        Trial(5, 2, 3, 8),
        Trial(1, 4, 0, 2),
        Trial(4, 0, None, None),
        Trial(3, 4, 1, 64),
        Trial(2, 1, 2, None),
    ]
    result = summarize(trials)
    assert result.repeats == 5
    assert result.p50_s == 3
    assert result.p95_s == pytest.approx(4.8)
    assert result.p99_s == pytest.approx(4.96)
    assert result.iqr_s == 2
    assert result.tokens_per_s == 11 / 15
    assert result.first_token_s == 1.5
    assert result.peak_bytes == 64


def test_summary_accepts_no_emitted_tokens_and_missing_device_measurements() -> None:
    result = summarize([Trial(2, 0)])
    assert result.tokens_per_s == 0
    assert result.p50_s == result.p95_s == result.p99_s == 2
    assert result.iqr_s == 0
    assert result.peak_bytes is None
    assert result.first_token_s is None


def test_slowdown_resamples_matched_pairs_not_independent_modes() -> None:
    off = [Trial(seconds, 8) for seconds in [1, 3, 17, 99, 2]]
    on = [Trial(trial.elapsed_s * 1.5, 8) for trial in off]
    assert slowdown(off, on) == Slowdown(5, 1.5, 1.5, 1.5)


def test_nonconstant_paired_ratios_report_a_reproducible_percentile_interval() -> None:
    off = [Trial(seconds, 8) for seconds in [1, 1, 1, 100, 100]]
    on = [Trial(seconds, 8) for seconds in [2, 5, 4, 300, 100]]
    # Ratios are [2, 5, 4, 3, 1]. The ratio of unpaired medians would be 5.
    result = slowdown(off, on)
    assert result == Slowdown(5, 3, 1, 5)
    assert slowdown(off[::-1], on[::-1]) == result


def test_stats_require_measurements_and_minimum_paired_repeats() -> None:
    trials = [Trial(1, 1)] * 5
    with pytest.raises(ValueError, match="at least one"):
        summarize([])
    with pytest.raises(ValueError, match="same number"):
        slowdown(trials, trials[:-1])
    with pytest.raises(ValueError, match="at least 5"):
        slowdown(trials[:-1], trials[:-1])


@pytest.mark.parametrize("elapsed", [0.0, -1.0, math.nan, math.inf])
def test_duration_must_be_a_positive_finite_value(elapsed: float) -> None:
    with pytest.raises(ValueError, match="elapsed_s"):
        Trial(elapsed, 0)


def test_trial_rejects_invalid_observations() -> None:
    with pytest.raises(ValueError, match="output_tokens"):
        Trial(1, -1)
    with pytest.raises(ValueError, match="first_token_s"):
        Trial(1, 1, math.nan)
    with pytest.raises(ValueError, match="first_token_s"):
        Trial(1, 2, 1.1)
    with pytest.raises(ValueError, match="first_token_s"):
        Trial(1, 0, 0.5)
    with pytest.raises(ValueError, match="peak_bytes"):
        Trial(1, 0, None, -1)
