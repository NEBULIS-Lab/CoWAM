"""Compare a selected candidate subset with the same draw pool's prefix."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .diversity import candidate_action_distance_matrix, summarize_candidate_actions


def compare_candidate_selection(
    actions: np.ndarray,
    *,
    selected_indices: Sequence[int],
    initial_state: Sequence[float],
    event_weight: float = 0.1,
    gripper_open_threshold: float = 0.8,
) -> dict[str, Any]:
    """Return like-for-like diversity metrics for prefix-K and selected-K."""
    array = np.asarray(actions, dtype=np.float64)
    indices = tuple(int(index) for index in selected_indices)
    if array.ndim != 3:
        raise ValueError(f"Expected draw actions [M,T,D], got {array.shape}")
    if len(indices) < 2 or len(indices) > len(array):
        raise ValueError("Selected indices must satisfy 2 <= K <= M")
    if len(indices) != len(set(indices)) or any(
        index < 0 or index >= len(array) for index in indices
    ):
        raise ValueError("Selected indices must be unique valid draw indices")

    prefix_indices = tuple(range(len(indices)))
    prefix = summarize_candidate_actions(
        array[np.asarray(prefix_indices)],
        initial_state=initial_state,
    )
    selected = summarize_candidate_actions(
        array[np.asarray(indices)],
        initial_state=initial_state,
    )
    distances = candidate_action_distance_matrix(
        array,
        initial_state=initial_state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )

    def distance_statistics(subset_indices: tuple[int, ...]) -> dict[str, float]:
        subset = distances[np.ix_(subset_indices, subset_indices)]
        values = subset[np.triu_indices(len(subset_indices), k=1)]
        return {
            "min": float(values.min()),
            "mean": float(values.mean()),
            "max": float(values.max()),
        }

    prefix_selection_distance = distance_statistics(prefix_indices)
    selected_selection_distance = distance_statistics(indices)
    return {
        "draw_count": len(array),
        "selected_count": len(indices),
        "prefix_indices": list(prefix_indices),
        "selected_indices": list(indices),
        "prefix": prefix,
        "selected": selected,
        "selection_distance": {
            "event_weight": event_weight,
            "gripper_open_threshold": gripper_open_threshold,
            "prefix": prefix_selection_distance,
            "selected": selected_selection_distance,
        },
        "delta": {
            "selection_distance": {
                statistic: (
                    selected_selection_distance[statistic]
                    - prefix_selection_distance[statistic]
                )
                for statistic in ("min", "mean", "max")
            },
            "pairwise_mean_abs": {
                component: (
                    selected["pairwise_mean_abs"][component]["mean"]
                    - prefix["pairwise_mean_abs"][component]["mean"]
                )
                for component in ("joint", "left", "right")
            },
            "endpoint_pairwise_mean_abs": {
                component: (
                    selected["endpoint_pairwise_mean_abs"][component]["mean"]
                    - prefix["endpoint_pairwise_mean_abs"][component]["mean"]
                )
                for component in ("joint", "left", "right")
            },
            "gripper_unique_transition_step_count": {
                agent: (
                    selected["gripper"][agent]["unique_transition_step_count"]
                    - prefix["gripper"][agent]["unique_transition_step_count"]
                )
                for agent in ("left", "right")
            },
        },
    }
