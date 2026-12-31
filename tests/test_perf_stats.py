import math

import pytest
from mbi.perf_stats import Slowdown, Trial, after_first_slowdown, slowdown, summarize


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


def test_slowdown_uses_matched_pairs() -> None:
    off = [Trial(seconds, 8) for seconds in [1, 3, 17, 99, 2, 5]]
    on = [Trial(trial.elapsed_s * 1.5, 8) for trial in off]
    assert slowdown(off, on) == Slowdown(6, 1.5, 1.5, 1.5)


def test_nonconstant_slowdown_uses_the_median_of_the_ratios() -> None:
    off = [Trial(seconds, 8) for seconds in [1, 1, 1, 100, 100, 100, 100]]
    on = [Trial(seconds, 8) for seconds in [2, 5, 4, 300, 100, 700, 600]]
    # Ratios are [2, 5, 4, 3, 1, 7, 6]. The ratio of unpaired medians would be 1.
    result = slowdown(off, on)
    assert result == Slowdown(7, 4, 1, 7)
    assert slowdown(off[::-1], on[::-1]) == result


def test_interval_has_at_least_95_percent_coverage_and_uses_the_tightest_symmetric_ranks() -> None:
    for n in range(6, 65):
        result = slowdown([Trial(1, 1)] * n, [Trial(rank, 1) for rank in range(1, n + 1)])
        lower = int(result.ci_low)
        assert result.ci_low == lower and result.ci_high == n + 1 - lower
        # Count sign patterns for independent continuous ratios around their median.
        missed = 2 * sum(math.comb(n, below) for below in range(lower))
        next_missed = missed + 2 * math.comb(n, lower)
        assert missed * 20 <= 2**n < next_missed * 20


def test_after_first_time_keeps_pairs_and_rejects_partial_samples() -> None:
    stock = [Trial(5, 4, t) for t in [1, 1, 2, 4, 4, 4]]
    active = [Trial(6, 4, t) for t in [2, 2, 3, 3, 3, 3]]
    # Per-pair ratios are 1, 1, 1, 3, 3, 3. Dividing the medians gives a different answer.
    result = after_first_slowdown(stock, active, batch_size=2, max_tokens=2)
    assert result == Slowdown(6, 2, 1, 3)
    assert after_first_slowdown(stock, active, batch_size=4, max_tokens=1) is None
    for bad in (Trial(5, 3, 1), Trial(5, 4), Trial(5, 4, 5)):
        incomplete = [*active[:-1], bad]
        assert after_first_slowdown(stock, incomplete, batch_size=2, max_tokens=2) is None
        assert after_first_slowdown(incomplete, stock, batch_size=2, max_tokens=2) is None


def test_stats_require_measurements_and_minimum_paired_repeats() -> None:
    trials = [Trial(1, 1)] * 5
    with pytest.raises(ValueError, match="at least one"):
        summarize([])
    with pytest.raises(ValueError, match="same number"):
        slowdown(trials, trials[:-1])
    with pytest.raises(ValueError, match="at least 6"):
        slowdown(trials, trials)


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
