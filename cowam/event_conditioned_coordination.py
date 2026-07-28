"""Task-conditioned coordination contracts over paired dual-arm trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class EventContractConfig:
    minimum_interarm_distance_m: float = 0.08
    maximum_lift_height_delta_m: float = 0.08
    minimum_role_assignment_margin_m: float = 0.10

    def __post_init__(self) -> None:
        values = (
            self.minimum_interarm_distance_m,
            self.maximum_lift_height_delta_m,
            self.minimum_role_assignment_margin_m,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("Event-contract thresholds must be finite and positive")


@dataclass(frozen=True, slots=True)
class EventContractAudit:
    candidate_id: str
    task_name: str
    admissible: bool
    violations: tuple[str, ...]
    minimum_interarm_distance_m: float
    maximum_height_delta_m: float
    role_assignment_margin_m: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _position(payload: Mapping[str, Any], name: str) -> np.ndarray:
    value = np.asarray(payload[name]["position"], dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"Object {name!r} must provide a finite 3-vector")
    return value


def audit_event_contract(
    *,
    candidate_id: str,
    task_name: str,
    absolute_ee_actions: np.ndarray,
    initial_object_states: Mapping[str, Any],
    config: EventContractConfig,
) -> EventContractAudit:
    actions = np.asarray(absolute_ee_actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 16 or not len(actions):
        raise ValueError("Absolute dual-arm actions must have shape [T,16]")
    if not np.isfinite(actions).all():
        raise ValueError("Absolute dual-arm actions must be finite")

    left = actions[:, :3]
    right = actions[:, 8:11]
    left_displacement = left - left[0]
    right_displacement = right - right[0]
    minimum_distance = float(np.linalg.norm(left - right, axis=1).min())
    maximum_height_delta = float(
        np.max(np.abs(left_displacement[:, 2] - right_displacement[:, 2]))
    )
    role_margin = None
    violations = []
    if minimum_distance < config.minimum_interarm_distance_m:
        violations.append("interarm_collision_convergence")

    if task_name == "lift_pot":
        if maximum_height_delta > config.maximum_lift_height_delta_m:
            violations.append("shared_object_synchronization")
    elif task_name == "pick_dual_bottles":
        bottle1 = _position(initial_object_states, "bottle1")
        bottle2 = _position(initial_object_states, "bottle2")
        left_expected = float(np.linalg.norm(left - bottle1, axis=1).min())
        left_opposite = float(np.linalg.norm(left - bottle2, axis=1).min())
        right_expected = float(np.linalg.norm(right - bottle2, axis=1).min())
        right_opposite = float(np.linalg.norm(right - bottle1, axis=1).min())
        role_margin = min(
            left_opposite - left_expected,
            right_opposite - right_expected,
        )
        if role_margin < config.minimum_role_assignment_margin_m:
            violations.append("role_assignment")

    return EventContractAudit(
        candidate_id=str(candidate_id),
        task_name=str(task_name),
        admissible=not violations,
        violations=tuple(violations),
        minimum_interarm_distance_m=minimum_distance,
        maximum_height_delta_m=maximum_height_delta,
        role_assignment_margin_m=role_margin,
    )


def select_event_conditioned_candidate(
    *,
    task_name: str,
    sources: Sequence[Any],
    scores: Mapping[str, Any],
    baseline_candidate_id: str,
    initial_object_states: Mapping[str, Any],
    config: EventContractConfig,
) -> tuple[str | None, dict[str, Any]]:
    audits = tuple(
        audit_event_contract(
            candidate_id=source.execution_candidate.candidate_id,
            task_name=task_name,
            absolute_ee_actions=source.absolute_ee_actions,
            initial_object_states=initial_object_states,
            config=config,
        )
        for source in sources
    )
    by_id = {audit.candidate_id: audit for audit in audits}
    if baseline_candidate_id not in by_id:
        raise ValueError("Event-conditioned baseline is absent from the candidate pool")
    baseline = by_id[baseline_candidate_id]
    if baseline.admissible:
        selected_id = baseline_candidate_id
        reason = "preserve_event_admissible_baseline"
        fallback = False
    else:
        eligible = [audit for audit in audits if audit.admissible]
        if not eligible:
            selected_id = None
            reason = "no_event_admissible_candidate"
            fallback = True
        else:
            selected_id = min(
                eligible,
                key=lambda audit: (
                    float(scores[audit.candidate_id].event_probabilities[0]),
                    -float(scores[audit.candidate_id].expected_progress),
                    audit.candidate_id,
                ),
            ).candidate_id
            reason = "lowest_learned_risk_among_event_admissible"
            fallback = False
    return selected_id, {
        "selected_candidate_id": selected_id,
        "fallback_used": fallback,
        "reason": reason,
        "baseline_candidate_id": baseline_candidate_id,
        "baseline_event_admissible": baseline.admissible,
        "event_contract_config": asdict(config),
        "event_contract_audits": {
            audit.candidate_id: audit.to_dict() for audit in audits
        },
        "risk_ranking_among_admissible": [
            audit.candidate_id
            for audit in sorted(
                (audit for audit in audits if audit.admissible),
                key=lambda audit: (
                    float(scores[audit.candidate_id].event_probabilities[0]),
                    -float(scores[audit.candidate_id].expected_progress),
                    audit.candidate_id,
                ),
            )
        ],
    }
