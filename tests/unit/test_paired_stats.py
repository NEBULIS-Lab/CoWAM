import pytest

from cowam.evaluation.paired_stats import (
    BinaryPairCounts,
    binary_pair_counts,
    exact_mcnemar_p_value,
    exact_mcnemar_power,
    holm_adjust,
    minimum_pair_count_for_power,
    paired_risk_difference_interval,
)


def test_exact_mcnemar_matches_four_zero_controlled_result() -> None:
    counts = BinaryPairCounts(
        both_fail=0,
        baseline_only=0,
        method_only=4,
        both_succeed=0,
    )
    assert exact_mcnemar_p_value(counts) == pytest.approx(0.125)


def test_binary_pair_counts_and_risk_difference() -> None:
    counts = binary_pair_counts(
        [False, True, False, True, True],
        [True, True, False, False, True],
    )
    assert counts.both_fail == 1
    assert counts.baseline_only == 1
    assert counts.method_only == 1
    assert counts.both_succeed == 2
    assert counts.risk_difference == 0.0


def test_holm_adjust_is_step_down_and_order_preserving() -> None:
    adjusted = holm_adjust({"a": 0.01, "b": 0.03, "c": 0.04})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_paired_bootstrap_interval_is_deterministic() -> None:
    baseline = [False] * 10 + [True] * 10
    method = [True] * 5 + [False] * 5 + [True] * 10
    first = paired_risk_difference_interval(
        baseline,
        method,
        bootstrap_samples=1_000,
        seed=7,
    )
    second = paired_risk_difference_interval(
        baseline,
        method,
        bootstrap_samples=1_000,
        seed=7,
    )
    assert first == second
    assert first["estimate"] == 0.25


def test_exact_power_is_monotonic_at_frozen_sizes() -> None:
    discovery = exact_mcnemar_power(
        160,
        rescue_probability=0.13,
        harm_probability=0.03,
        alpha=0.025,
    )
    evaluation = exact_mcnemar_power(
        400,
        rescue_probability=0.13,
        harm_probability=0.03,
        alpha=0.025,
    )
    minimum_pairs, achieved = minimum_pair_count_for_power(
        rescue_probability=0.13,
        harm_probability=0.03,
        alpha=0.025,
        target_power=0.8,
    )
    assert 0.0 < discovery < evaluation <= 1.0
    assert minimum_pairs < 400
    assert achieved >= 0.8
