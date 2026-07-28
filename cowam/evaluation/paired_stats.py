"""Paired episode-level statistics for CoWAM success comparisons."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from functools import cache

import numpy as np


@dataclass(frozen=True, slots=True)
class BinaryPairCounts:
    both_fail: int
    baseline_only: int
    method_only: int
    both_succeed: int

    @property
    def total(self) -> int:
        return self.both_fail + self.baseline_only + self.method_only + self.both_succeed

    @property
    def discordant(self) -> int:
        return self.baseline_only + self.method_only

    @property
    def risk_difference(self) -> float:
        if not self.total:
            raise ValueError("Risk difference is undefined for zero pairs")
        return (self.method_only - self.baseline_only) / self.total

    def to_dict(self) -> dict[str, int | float]:
        payload: dict[str, int | float] = asdict(self)
        payload["total"] = self.total
        payload["discordant"] = self.discordant
        payload["risk_difference"] = self.risk_difference
        return payload


def binary_pair_counts(
    baseline: Iterable[bool],
    method: Iterable[bool],
) -> BinaryPairCounts:
    baseline_values = np.asarray(tuple(baseline), dtype=bool)
    method_values = np.asarray(tuple(method), dtype=bool)
    if baseline_values.shape != method_values.shape or baseline_values.ndim != 1:
        raise ValueError("baseline and method must be same-length one-dimensional inputs")
    if baseline_values.size == 0:
        raise ValueError("At least one paired episode is required")
    return BinaryPairCounts(
        both_fail=int(np.sum(~baseline_values & ~method_values)),
        baseline_only=int(np.sum(baseline_values & ~method_values)),
        method_only=int(np.sum(~baseline_values & method_values)),
        both_succeed=int(np.sum(baseline_values & method_values)),
    )


@cache
def _two_sided_exact_binomial_p_value(successes: int, trials: int) -> float:
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Invalid binomial counts")
    if trials == 0:
        return 1.0
    tail = min(successes, trials - successes)
    probability = sum(math.comb(trials, index) for index in range(tail + 1))
    return min(1.0, 2.0 * probability / (2.0**trials))


def exact_mcnemar_p_value(counts: BinaryPairCounts) -> float:
    """Return the exact two-sided McNemar p-value over discordant pairs."""
    return _two_sided_exact_binomial_p_value(
        min(counts.baseline_only, counts.method_only),
        counts.discordant,
    )


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Apply Holm's step-down family-wise correction."""
    if not p_values:
        raise ValueError("At least one p-value is required")
    for name, value in p_values.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid p-value for {name}: {value}")
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    previous = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * value)
        previous = max(previous, candidate)
        adjusted[name] = previous
    return {name: adjusted[name] for name in p_values}


def paired_risk_difference_interval(
    baseline: Iterable[bool],
    method: Iterable[bool],
    *,
    confidence_level: float = 0.95,
    bootstrap_samples: int = 20_000,
    seed: int = 20260723,
) -> dict[str, float | int]:
    """Estimate paired success difference with a deterministic episode bootstrap."""
    baseline_values = np.asarray(tuple(baseline), dtype=np.float64)
    method_values = np.asarray(tuple(method), dtype=np.float64)
    if baseline_values.shape != method_values.shape or baseline_values.ndim != 1:
        raise ValueError("baseline and method must be same-length one-dimensional inputs")
    if baseline_values.size == 0:
        raise ValueError("At least one paired episode is required")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    differences = method_values - baseline_values
    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(
        0,
        differences.size,
        size=(bootstrap_samples, differences.size),
    )
    estimates = differences[sample_indices].mean(axis=1)
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "pair_count": int(differences.size),
        "estimate": float(differences.mean()),
        "confidence_level": confidence_level,
        "lower": float(lower),
        "upper": float(upper),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
    }


def _binomial_pmf(successes: int, trials: int, probability: float) -> float:
    if probability == 0.0:
        return 1.0 if successes == 0 else 0.0
    if probability == 1.0:
        return 1.0 if successes == trials else 0.0
    return (
        math.comb(trials, successes)
        * probability**successes
        * (1.0 - probability) ** (trials - successes)
    )


def exact_mcnemar_power(
    pair_count: int,
    *,
    rescue_probability: float,
    harm_probability: float,
    alpha: float,
) -> float:
    """Enumerate exact-test rejection probability under a paired alternative."""
    if pair_count <= 0:
        raise ValueError("pair_count must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    discordance_probability = rescue_probability + harm_probability
    if (
        rescue_probability < 0.0
        or harm_probability < 0.0
        or discordance_probability <= 0.0
        or discordance_probability > 1.0
    ):
        raise ValueError("Rescue and harm probabilities define an invalid alternative")
    rescue_given_discordance = rescue_probability / discordance_probability
    power = 0.0
    for discordant in range(pair_count + 1):
        discordant_probability = _binomial_pmf(
            discordant,
            pair_count,
            discordance_probability,
        )
        if discordant_probability == 0.0:
            continue
        conditional_rejection = 0.0
        for rescues in range(discordant + 1):
            p_value = _two_sided_exact_binomial_p_value(
                min(rescues, discordant - rescues),
                discordant,
            )
            if p_value <= alpha:
                conditional_rejection += _binomial_pmf(
                    rescues,
                    discordant,
                    rescue_given_discordance,
                )
        power += discordant_probability * conditional_rejection
    return min(1.0, max(0.0, power))


def minimum_pair_count_for_power(
    *,
    rescue_probability: float,
    harm_probability: float,
    alpha: float,
    target_power: float,
    maximum_pairs: int = 2_000,
) -> tuple[int, float]:
    if not 0.0 < target_power < 1.0:
        raise ValueError("target_power must be in (0, 1)")
    for pair_count in range(1, maximum_pairs + 1):
        power = exact_mcnemar_power(
            pair_count,
            rescue_probability=rescue_probability,
            harm_probability=harm_probability,
            alpha=alpha,
        )
        if power >= target_power:
            return pair_count, power
    raise ValueError(
        f"Target power {target_power} was not reached by {maximum_pairs} pairs"
    )
