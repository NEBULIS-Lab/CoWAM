"""Offline adapter for the protocol-frozen online safe selector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from ..schemas import JointActionCandidate
from ..selectors import RiskAwareSelectorConfig
from .runtime import LearnedCandidateScore, SafeLearnedSelector, SafeLearnedSelectorConfig
from .training import EVENT_NAMES


def build_protocol_selector(
    selector_contract: Mapping[str, Any],
) -> SafeLearnedSelector:
    """Build the deployed selector without changing any frozen parameter."""
    weights = selector_contract["utility_weights"]
    return SafeLearnedSelector(
        SafeLearnedSelectorConfig(
            max_coordination_risk=float(selector_contract["max_coordination_risk"]),
            max_uncertainty=float(selector_contract["max_uncertainty"]),
            max_subfailure_probability=float(
                selector_contract["max_subfailure_probability"]
            ),
            minimum_intervention_margin=float(
                selector_contract["minimum_intervention_margin"]
            ),
            fallback_wait_steps=int(selector_contract["fallback_wait_steps"]),
        ),
        risk_config=RiskAwareSelectorConfig(
            collision_weight=float(weights["collision"]),
            synchronization_weight=float(weights["synchronization"]),
            object_consistency_weight=float(weights["object_consistency"]),
            role_compatibility_weight=float(weights["role_compatibility"]),
            irrecoverable_weight=float(weights["irrecoverable"]),
            no_progress_weight=float(weights["no_progress"]),
            progress_weight=float(weights["expected_progress"]),
            policy_weight=float(weights["policy_score"]),
            uncertainty_weight=float(weights["uncertainty"]),
            max_failure_probability=float(
                selector_contract["max_subfailure_probability"]
            ),
        ),
    )


def select_protocol_group(
    *,
    candidate_ids: Sequence[str],
    probability_tensor: np.ndarray,
    progress_tensor: np.ndarray,
    aleatoric_tensor: np.ndarray,
    selector_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Select one persisted-pool group through the exact online selector class."""
    probabilities = torch.as_tensor(probability_tensor, dtype=torch.float64)
    progress = torch.as_tensor(progress_tensor, dtype=torch.float64)
    aleatoric_values = torch.as_tensor(aleatoric_tensor, dtype=torch.float64)
    expected_probability_shape = (
        probabilities.shape[0],
        len(candidate_ids),
        len(EVENT_NAMES),
    )
    if tuple(probabilities.shape) != expected_probability_shape:
        raise ValueError("Protocol selector probabilities are misaligned")
    expected_auxiliary_shape = probabilities.shape[:2]
    if tuple(progress.shape) != tuple(expected_auxiliary_shape):
        raise ValueError("Protocol selector progress predictions are misaligned")
    if tuple(aleatoric_values.shape) != tuple(expected_auxiliary_shape):
        raise ValueError("Protocol selector aleatoric predictions are misaligned")
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Protocol selector candidate identities must be unique")
    if not torch.isfinite(probabilities).all():
        raise ValueError("Protocol selector probabilities must be finite")
    if not torch.isfinite(progress).all() or not torch.isfinite(aleatoric_values).all():
        raise ValueError("Protocol selector auxiliary predictions must be finite")

    mean_probability = probabilities.mean(dim=0)
    epistemic = probabilities.std(dim=0, unbiased=False).amax(dim=-1)
    aleatoric = aleatoric_values.mean(dim=0).clamp(0.0, 1.0)
    uncertainty = (epistemic + 0.5 * aleatoric).clamp(0.0, 1.0)
    expected_progress = (
        0.5 * progress.sigmoid().mean(dim=0) + 0.5 * mean_probability[:, 7]
    ).clamp(0.0, 1.0)

    action_dimension = int(selector_contract.get("action_dimension", 14))
    policy_score = float(selector_contract["persisted_pool_policy_score"])
    candidates = tuple(
        JointActionCandidate.from_sequence(
            candidate_id,
            ((0.0,) * action_dimension,),
            policy_score=policy_score,
        )
        for candidate_id in candidate_ids
    )
    scores: dict[str, LearnedCandidateScore] = {}
    for index, candidate_id in enumerate(candidate_ids):
        candidate_probabilities = tuple(float(value) for value in mean_probability[index])
        scores[candidate_id] = LearnedCandidateScore(
            candidate_id=candidate_id,
            event_probabilities=candidate_probabilities,
            expected_progress=float(expected_progress[index]),
            task_success_probability=candidate_probabilities[7],
            epistemic_uncertainty=float(epistemic[index]),
            aleatoric_uncertainty=float(aleatoric[index]),
            uncertainty=float(uncertainty[index]),
            per_seed_probabilities=tuple(
                tuple(float(value) for value in seed_values[index])
                for seed_values in probabilities
            ),
        )

    selector = build_protocol_selector(selector_contract)
    decision = selector.select(candidates, scores, current_state=(0.0,) * action_dimension)
    selected_offset = (
        None
        if decision.selected_candidate_id is None
        else candidate_ids.index(decision.selected_candidate_id)
    )
    baseline_offset = int(selector_contract["baseline_candidate_offset"])
    if not 0 <= baseline_offset < len(candidate_ids):
        raise ValueError("Protocol selector baseline offset is out of range")
    evaluation_offset = baseline_offset if selected_offset is None else selected_offset
    return {
        "selected_candidate_offset": selected_offset,
        "evaluation_candidate_offset": evaluation_offset,
        "baseline_candidate_offset": baseline_offset,
        "baseline_preserved": evaluation_offset == baseline_offset,
        "fallback_used": decision.fallback_used,
        "reason": decision.reason,
        "admissible_candidate_offsets": [
            candidate_ids.index(candidate_id)
            for candidate_id in decision.admissible_candidate_ids
        ],
        "utility_by_candidate": decision.utility_by_candidate,
        "scores": {candidate_id: asdict(score) for candidate_id, score in scores.items()},
    }
