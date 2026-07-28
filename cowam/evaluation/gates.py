"""Explicit Gate A/B/C calculations for candidate-pool experiments."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..schemas import CoordinationFailure


@dataclass(frozen=True, slots=True)
class CandidateOutcome:
    task: str
    episode_id: str
    candidate_id: str
    individual_validity: Mapping[str, bool]
    jointly_valid: bool
    task_success: bool
    failure_modes: tuple[CoordinationFailure, ...] = ()
    baseline_selected: bool = False
    oracle_selected: bool = False

    @property
    def is_ivji(self) -> bool:
        return (
            bool(self.individual_validity)
            and all(self.individual_validity.values())
            and not self.jointly_valid
        )

    @property
    def is_non_collision_failure(self) -> bool:
        return not self.jointly_valid and CoordinationFailure.COLLISION not in self.failure_modes


@dataclass(frozen=True, slots=True)
class GateThresholds:
    coverage_at_k_min: float = 0.70
    ivji_rate_min: float = 0.15
    oracle_gain_min_percentage_points: float = 15.0
    min_tasks_meeting_oracle_gain: int = 2
    non_collision_failure_fraction_min: float = 0.30


@dataclass(frozen=True, slots=True)
class GateReport:
    episode_count: int
    candidate_count: int
    coverage_at_k: float
    ivji_candidate_rate: float
    ivji_episode_rate: float
    non_collision_failure_fraction: float
    baseline_success_by_task: Mapping[str, float]
    oracle_success_by_task: Mapping[str, float]
    oracle_gain_percentage_points_by_task: Mapping[str, float]
    gate_a_ivji: bool
    gate_b_coverage: bool
    gate_c_oracle_gain: bool
    go: bool


def _selected_success(
    episodes: Mapping[tuple[str, str], Sequence[CandidateOutcome]],
    selector_field: str,
) -> dict[str, float]:
    successes: dict[str, list[bool]] = defaultdict(list)
    for (task, episode_id), candidates in episodes.items():
        selected = [candidate for candidate in candidates if getattr(candidate, selector_field)]
        if len(selected) != 1:
            raise ValueError(
                f"Episode {task}/{episode_id} must have exactly one {selector_field} candidate, "
                f"got {len(selected)}"
            )
        successes[task].append(selected[0].task_success)
    return {task: sum(values) / len(values) for task, values in sorted(successes.items())}


def evaluate_gates(
    outcomes: Sequence[CandidateOutcome],
    thresholds: GateThresholds | None = None,
) -> GateReport:
    if not outcomes:
        raise ValueError("Gate evaluation requires candidate outcomes")
    thresholds = thresholds or GateThresholds()
    episodes: dict[tuple[str, str], list[CandidateOutcome]] = defaultdict(list)
    seen_ids: set[tuple[str, str, str]] = set()
    for outcome in outcomes:
        key = (outcome.task, outcome.episode_id, outcome.candidate_id)
        if key in seen_ids:
            raise ValueError(f"Duplicate candidate outcome: {key}")
        seen_ids.add(key)
        episodes[(outcome.task, outcome.episode_id)].append(outcome)

    episode_count = len(episodes)
    coverage_count = sum(
        any(candidate.jointly_valid for candidate in pool) for pool in episodes.values()
    )
    coverage = coverage_count / episode_count
    ivji_count = sum(candidate.is_ivji for candidate in outcomes)
    ivji_candidate_rate = ivji_count / len(outcomes)
    ivji_episode_count = sum(
        any(candidate.is_ivji for candidate in pool) for pool in episodes.values()
    )
    ivji_episode_rate = ivji_episode_count / episode_count
    failures = [candidate for candidate in outcomes if not candidate.jointly_valid]
    non_collision_fraction = (
        sum(candidate.is_non_collision_failure for candidate in failures) / len(failures)
        if failures
        else 0.0
    )

    baseline = _selected_success(episodes, "baseline_selected")
    oracle = _selected_success(episodes, "oracle_selected")
    gains = {task: 100.0 * (oracle[task] - baseline[task]) for task in baseline}
    tasks_meeting_gain = sum(
        gain >= thresholds.oracle_gain_min_percentage_points for gain in gains.values()
    )

    gate_a = (
        ivji_candidate_rate >= thresholds.ivji_rate_min
        and non_collision_fraction >= thresholds.non_collision_failure_fraction_min
    )
    gate_b = coverage >= thresholds.coverage_at_k_min
    gate_c = tasks_meeting_gain >= thresholds.min_tasks_meeting_oracle_gain
    return GateReport(
        episode_count=episode_count,
        candidate_count=len(outcomes),
        coverage_at_k=coverage,
        ivji_candidate_rate=ivji_candidate_rate,
        ivji_episode_rate=ivji_episode_rate,
        non_collision_failure_fraction=non_collision_fraction,
        baseline_success_by_task=baseline,
        oracle_success_by_task=oracle,
        oracle_gain_percentage_points_by_task=gains,
        gate_a_ivji=gate_a,
        gate_b_coverage=gate_b,
        gate_c_oracle_gain=gate_c,
        go=gate_a and gate_b and gate_c,
    )
