"""Action-space diversity diagnostics for fixed joint candidate pools."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..schemas import ROBOTWIN_QPOS_14, ActionSpec


def _statistics(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "mean": float(array.mean()),
        "max": float(array.max()),
    }


def candidate_action_distance_matrix(
    actions: np.ndarray,
    *,
    initial_state: Sequence[float],
    action_spec: ActionSpec = ROBOTWIN_QPOS_14,
    event_weight: float = 0.1,
    gripper_open_threshold: float = 0.8,
) -> np.ndarray:
    """Compute arm-qpos L1 plus weighted gripper-state Hamming distance."""
    array = np.asarray(actions, dtype=np.float64)
    if (
        array.ndim != 3
        or len(array) < 2
        or array.shape[1] <= 0
        or array.shape[2] != action_spec.dimension
        or not np.isfinite(array).all()
    ):
        raise ValueError(
            "Actions must be finite [M,T,D] with M>=2, T>0, and the configured D"
        )
    initial = np.asarray(initial_state, dtype=np.float64)
    if initial.shape != (action_spec.dimension,) or not np.isfinite(initial).all():
        raise ValueError(
            f"Initial state must be a finite ({action_spec.dimension},)-vector"
        )
    if event_weight < 0.0 or not np.isfinite(event_weight):
        raise ValueError("event_weight must be finite and non-negative")
    if not np.isfinite(gripper_open_threshold):
        raise ValueError("gripper_open_threshold must be finite")

    arm_indices: list[int] = []
    gripper_indices: list[int] = []
    offset = 0
    for agent in action_spec.agents:
        arm_indices.extend(range(offset, offset + agent.arm_dof))
        gripper_indices.extend(
            range(
                offset + agent.arm_dof,
                offset + agent.arm_dof + agent.gripper_dof,
            )
        )
        offset += agent.dimension

    arm_actions = array[:, :, arm_indices]
    arm_distance = np.abs(arm_actions[:, None] - arm_actions[None, :]).mean(
        axis=(2, 3)
    )
    if not gripper_indices:
        return arm_distance
    gripper_actions = array[:, :, gripper_indices] > gripper_open_threshold
    initial_grippers = initial[np.asarray(gripper_indices)] > gripper_open_threshold
    initial_patterns = np.broadcast_to(
        initial_grippers,
        (len(array), 1, len(gripper_indices)),
    )
    gripper_patterns = np.concatenate((initial_patterns, gripper_actions), axis=1)
    event_distance = np.not_equal(
        gripper_patterns[:, None], gripper_patterns[None, :]
    ).mean(axis=(2, 3))
    return arm_distance + event_weight * event_distance


def summarize_candidate_actions(
    actions: np.ndarray,
    *,
    initial_state: Sequence[float] | None = None,
    action_spec: ActionSpec = ROBOTWIN_QPOS_14,
    gripper_open_threshold: float = 0.8,
) -> dict[str, Any]:
    """Summarize joint, per-agent, endpoint, and gripper-event diversity."""
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(f"Expected candidate actions [K,T,D], got {array.shape}")
    candidate_count, horizon, action_dimension = array.shape
    if candidate_count < 2:
        raise ValueError("Diversity diagnostics require at least two candidates")
    if horizon <= 0 or action_dimension != action_spec.dimension:
        raise ValueError(
            f"Expected non-empty horizon and action dimension {action_spec.dimension}, "
            f"got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("Candidate actions must be finite")

    initial = None
    if initial_state is not None:
        initial = np.asarray(initial_state, dtype=np.float64)
        if initial.shape != (action_spec.dimension,):
            raise ValueError(
                f"Initial state must have shape ({action_spec.dimension},), got {initial.shape}"
            )

    slices: dict[str, slice] = {"joint": slice(0, action_dimension)}
    gripper_indices: dict[str, int] = {}
    offset = 0
    for agent in action_spec.agents:
        slices[agent.name] = slice(offset, offset + agent.dimension)
        if agent.gripper_dof == 1:
            gripper_indices[agent.name] = offset + agent.arm_dof
        offset += agent.dimension

    pairwise: dict[str, list[float]] = {name: [] for name in slices}
    endpoint_pairwise: dict[str, list[float]] = {name: [] for name in slices}
    for left in range(candidate_count):
        for right in range(left + 1, candidate_count):
            difference = np.abs(array[left] - array[right])
            endpoint_difference = difference[-1]
            for name, component_slice in slices.items():
                pairwise[name].append(float(difference[:, component_slice].mean()))
                endpoint_pairwise[name].append(
                    float(endpoint_difference[component_slice].mean())
                )

    mean_action_std = {
        name: float(array[:, :, component_slice].std(axis=0).mean())
        for name, component_slice in slices.items()
    }
    gripper = {}
    for agent_name, index in gripper_indices.items():
        patterns = tuple(
            tuple(bool(value > gripper_open_threshold) for value in candidate[:, index])
            for candidate in array
        )
        initial_open = None if initial is None else bool(initial[index] > gripper_open_threshold)
        transition_steps: list[int | None] = []
        for pattern in patterns:
            reference = pattern[0] if initial_open is None else initial_open
            transition_steps.append(
                next((step for step, is_open in enumerate(pattern) if is_open != reference), None)
            )
        gripper[agent_name] = {
            "initial_open": initial_open,
            "unique_pattern_count": len(set(patterns)),
            "transition_steps": transition_steps,
            "unique_transition_step_count": len(set(transition_steps)),
        }

    return {
        "candidate_count": candidate_count,
        "horizon": horizon,
        "action_dimension": action_dimension,
        "pairwise_mean_abs": {
            name: _statistics(values) for name, values in pairwise.items()
        },
        "endpoint_pairwise_mean_abs": {
            name: _statistics(values) for name, values in endpoint_pairwise.items()
        },
        "mean_action_std": mean_action_std,
        "gripper": gripper,
    }
