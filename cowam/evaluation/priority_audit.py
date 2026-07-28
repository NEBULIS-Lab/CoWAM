"""Oracle-free diagnostics for controlled wait/priority candidate pools."""

from __future__ import annotations

from typing import Any

import numpy as np

from .diversity import candidate_action_distance_matrix, summarize_candidate_actions


def _distance_statistics(
    actions: np.ndarray,
    *,
    initial_state: tuple[float, ...],
    event_weight: float,
    gripper_open_threshold: float,
) -> dict[str, float]:
    distances = candidate_action_distance_matrix(
        actions,
        initial_state=initial_state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    values = distances[np.triu_indices(len(distances), k=1)]
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
    }


def compare_priority_candidates(
    natural_actions: np.ndarray,
    priority_actions: np.ndarray,
    *,
    initial_state: tuple[float, ...],
    event_weight: float = 0.1,
    gripper_open_threshold: float = 0.8,
) -> dict[str, Any]:
    """Compare natural K=4 with baseline-anchored controlled priority K=4."""
    natural = np.asarray(natural_actions, dtype=np.float64)
    priority = np.asarray(priority_actions, dtype=np.float64)
    if natural.ndim != 3 or priority.ndim != 3:
        raise ValueError("Natural and priority actions must have shape [K,T,D]")
    if len(natural) != 4 or len(priority) != 4 or natural.shape[1:] != priority.shape[1:]:
        raise ValueError("Priority audit requires like-for-like K=4 action pools")
    if not np.isfinite(natural).all() or not np.isfinite(priority).all():
        raise ValueError("Candidate actions must be finite")

    natural_diversity = summarize_candidate_actions(
        natural,
        initial_state=initial_state,
        gripper_open_threshold=gripper_open_threshold,
    )
    priority_diversity = summarize_candidate_actions(
        priority,
        initial_state=initial_state,
        gripper_open_threshold=gripper_open_threshold,
    )
    baseline_max_abs = float(np.max(np.abs(natural[0] - priority[0])))
    variant_max_abs = [
        float(np.max(np.abs(priority[index] - priority[0]))) for index in range(1, 4)
    ]
    transition_gain = {
        agent: (
            priority_diversity["gripper"][agent]["unique_transition_step_count"]
            - natural_diversity["gripper"][agent]["unique_transition_step_count"]
        )
        for agent in natural_diversity["gripper"]
    }
    pattern_gain = {
        agent: (
            priority_diversity["gripper"][agent]["unique_pattern_count"]
            - natural_diversity["gripper"][agent]["unique_pattern_count"]
        )
        for agent in natural_diversity["gripper"]
    }
    natural_distance = _distance_statistics(
        natural,
        initial_state=initial_state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    priority_distance = _distance_statistics(
        priority,
        initial_state=initial_state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    relative_minimum_gain = (
        (priority_distance["min"] - natural_distance["min"]) / natural_distance["min"]
        if natural_distance["min"] > 0.0
        else None
    )
    return {
        "baseline_actions_max_abs": baseline_max_abs,
        "variant_actions_max_abs": variant_max_abs,
        "all_control_variants_distinct": all(value > 0.0 for value in variant_max_abs),
        "natural": natural_diversity,
        "priority": priority_diversity,
        "event_gain": {
            "gripper_unique_transition_step_count": transition_gain,
            "gripper_unique_pattern_count": pattern_gain,
            "any_positive": any(
                value > 0 for value in (*transition_gain.values(), *pattern_gain.values())
            ),
        },
        "selection_distance": {
            "natural": natural_distance,
            "priority": priority_distance,
            "minimum_relative_gain": relative_minimum_gain,
        },
    }
