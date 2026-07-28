"""State-conditioned E13 coordination interventions for paired X-WAM pools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from .coordination_validity import (
    CoordinationValidityPool,
    STRESS_FAMILIES,
    _converge_arms,
)
from .proposers.xwam import BASE_COORD_XFORM, XWAMObservation
from .xwam_runtime import XWAMCandidatePool, XWAMGeneratedSample, build_candidate_pool

E13_COORDINATION_VALIDITY_VERSION = "0.2.0"
_ARM_ACTION_SLICES = {"left": slice(0, 7), "right": slice(7, 14)}
_ARM_GRIPPER_INDICES = {"left": (6, 7), "right": (13, 15)}


def _position(payload: Mapping[str, Any]) -> np.ndarray:
    position = np.asarray(payload["position"], dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("E13 object positions must be finite 3-vectors")
    return position


def _tcp_position(payload: Mapping[str, Any]) -> np.ndarray:
    pose = np.asarray(payload["tcp_pose"], dtype=np.float64)
    if pose.ndim != 1 or pose.size < 3 or not np.isfinite(pose[:3]).all():
        raise ValueError("E13 TCP poses must contain a finite 3-vector")
    return pose[:3]


def _world_path_actions(
    *,
    horizon: int,
    initial: np.ndarray,
    waypoints: tuple[np.ndarray, ...],
    segment_steps: tuple[int, ...],
) -> np.ndarray:
    if len(waypoints) != len(segment_steps) or sum(segment_steps) > horizon:
        raise ValueError("E13 world path segments do not fit the action horizon")
    positions = []
    start = np.asarray(initial, dtype=np.float64)
    for target, steps in zip(waypoints, segment_steps, strict=True):
        if steps <= 0:
            raise ValueError("E13 path segment lengths must be positive")
        target = np.asarray(target, dtype=np.float64)
        positions.extend(
            start + (target - start) * (index / steps)
            for index in range(1, steps + 1)
        )
        start = target
    positions.extend(start.copy() for _ in range(horizon - len(positions)))
    absolute = np.asarray(positions, dtype=np.float64)
    previous = np.vstack((np.asarray(initial, dtype=np.float64), absolute[:-1]))
    world_deltas = absolute - previous
    return np.ascontiguousarray(
        world_deltas @ BASE_COORD_XFORM.T,
        dtype=np.float32,
    )


def _set_gripper_target(
    actions: np.ndarray,
    initial_proprio: np.ndarray,
    *,
    arm: str,
    step: int,
    target: float,
) -> None:
    action_index, proprio_index = _ARM_GRIPPER_INDICES[arm]
    if not 0 <= step < len(actions):
        raise ValueError("E13 gripper event must lie inside the action horizon")
    current = float(initial_proprio[proprio_index]) + float(
        actions[:step, action_index].sum()
    )
    actions[step, action_index] = np.float32(target - current)
    actions[step + 1 :, action_index] = 0.0


def _asymmetric_lift(
    source_actions: np.ndarray,
    *,
    lift_arm: str,
    lift_steps: int,
    per_step_lift: float,
) -> np.ndarray:
    actions = np.zeros_like(source_actions, dtype=np.float32)
    if lift_arm not in _ARM_ACTION_SLICES:
        raise ValueError(f"Unknown E13 lift arm: {lift_arm}")
    if not 0 < lift_steps <= len(actions) or per_step_lift <= 0.0:
        raise ValueError("E13 asymmetric lift parameters are invalid")
    arm_slice = _ARM_ACTION_SLICES[lift_arm]
    actions[:lift_steps, arm_slice.start + 2] = np.float32(per_step_lift)
    return np.ascontiguousarray(actions)


def _lift_then_release(
    source_actions: np.ndarray,
    initial_proprio: np.ndarray,
    *,
    lift_steps: int,
    per_step_lift: float,
    release_target: float,
) -> np.ndarray:
    actions = np.zeros_like(source_actions, dtype=np.float32)
    if not 0 < lift_steps < len(actions) or per_step_lift <= 0.0:
        raise ValueError("E13 lift-release parameters are invalid")
    actions[:lift_steps, 2] = np.float32(per_step_lift)
    actions[:lift_steps, 9] = np.float32(per_step_lift)
    for arm in ("left", "right"):
        _set_gripper_target(
            actions,
            initial_proprio,
            arm=arm,
            step=lift_steps,
            target=release_target,
        )
    return np.ascontiguousarray(actions)


def _wrong_role_capture(
    source_actions: np.ndarray,
    initial_proprio: np.ndarray,
    *,
    initial_object_states: Mapping[str, Mapping[str, Any]],
    initial_agent_states: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    if not {"bottle1", "bottle2"}.issubset(initial_object_states):
        raise ValueError("E13 role intervention requires both bottle states")
    if not {"left", "right"}.issubset(initial_agent_states):
        raise ValueError("E13 role intervention requires both arm states")
    horizon = len(source_actions)
    actions = np.zeros_like(source_actions, dtype=np.float32)
    bottle1 = _position(initial_object_states["bottle1"])
    left = _tcp_position(initial_agent_states["left"])
    right = _tcp_position(initial_agent_states["right"])

    left_safe = left + np.array((-0.10, -0.05, 0.12), dtype=np.float64)
    right_high = right + np.array((0.0, -0.12, 0.12), dtype=np.float64)
    cross_high = np.array(
        (bottle1[0] + 0.08, bottle1[1] - 0.12, max(right_high[2], bottle1[2] + 0.18)),
        dtype=np.float64,
    )
    wrong_grasp = bottle1 + np.array((0.08, 0.0, 0.11), dtype=np.float64)
    actions[:, :3] = _world_path_actions(
        horizon=horizon,
        initial=left,
        waypoints=(left_safe,),
        segment_steps=(6,),
    )
    actions[:, 7:10] = _world_path_actions(
        horizon=horizon,
        initial=right,
        waypoints=(right_high, cross_high, wrong_grasp),
        segment_steps=(5, 7, 6),
    )
    _set_gripper_target(actions, initial_proprio, arm="left", step=0, target=1.0)
    _set_gripper_target(actions, initial_proprio, arm="right", step=18, target=0.0)
    return np.ascontiguousarray(actions)


def build_e13_coordination_validity_pool(
    observation: XWAMObservation,
    natural_pool: XWAMCandidatePool,
    *,
    task_name: str,
    initial_object_states: Mapping[str, Mapping[str, Any]],
    initial_agent_states: Mapping[str, Mapping[str, Any]],
    stress_family: str,
    source_natural_index: int = 0,
    release_step: int = 0,
    release_target: float = 1.0,
    release_arms: tuple[str, ...] = ("left", "right"),
    future_transform: str = "keep_source_natural_future",
    asymmetric_lift_steps: int = 10,
    asymmetric_lift_per_step: float = 0.012,
    release_lift_steps: int = 5,
    release_lift_per_step: float = 0.01,
    convergence_steps: int = 8,
    final_separation_fraction: float = 0.05,
) -> CoordinationValidityPool:
    """Append one state-conditioned stress while retaining the source future."""
    del release_step, release_arms, future_transform
    if stress_family not in STRESS_FAMILIES:
        raise ValueError(f"Unsupported E13 coordination stress: {stress_family}")
    natural_count = len(natural_pool.samples)
    if natural_count < 2 or not 0 <= source_natural_index < natural_count:
        raise ValueError("E13 requires at least two naturals and a valid source index")
    source = natural_pool.samples[source_natural_index]

    if stress_family == "synchronization_delay":
        if task_name != "lift_pot":
            raise ValueError("E13 synchronization stress is defined only for lift_pot")
        relative_actions = _asymmetric_lift(
            source.relative_actions,
            lift_arm="left",
            lift_steps=asymmetric_lift_steps,
            per_step_lift=asymmetric_lift_per_step,
        )
        parameters = {
            "construction": "state_conditioned_asymmetric_lift",
            "lift_arm": "left",
            "hold_arm": "right",
            "lift_steps": asymmetric_lift_steps,
            "per_step_lift_m": asymmetric_lift_per_step,
        }
    elif stress_family == "role_swap":
        if task_name != "pick_dual_bottles":
            raise ValueError(
                "E13 role stress is defined only for pick_dual_bottles"
            )
        relative_actions = _wrong_role_capture(
            source.relative_actions,
            observation.proprio,
            initial_object_states=initial_object_states,
            initial_agent_states=initial_agent_states,
        )
        parameters = {
            "construction": "state_conditioned_wrong_role_capture",
            "expected_assignment": {"left": "bottle1", "right": "bottle2"},
            "forced_assignment": {"right": "bottle1"},
            "crossing_path": "raised_and_y_offset",
        }
    elif stress_family == "shared_object_release":
        if task_name != "lift_pot":
            raise ValueError("E13 release stress is defined only for lift_pot")
        relative_actions = _lift_then_release(
            source.relative_actions,
            observation.proprio,
            lift_steps=release_lift_steps,
            per_step_lift=release_lift_per_step,
            release_target=release_target,
        )
        parameters = {
            "construction": "state_conditioned_lift_then_release",
            "lift_steps": release_lift_steps,
            "per_step_lift_m": release_lift_per_step,
            "release_step": release_lift_steps,
            "release_target": release_target,
            "release_arms": ["left", "right"],
        }
    else:
        relative_actions = _converge_arms(
            source.relative_actions,
            observation.proprio,
            move_steps=convergence_steps,
            final_separation_fraction=final_separation_fraction,
        )
        parameters = {
            "construction": "state_conditioned_collision_convergence",
            "convergence_steps": convergence_steps,
            "final_separation_fraction": final_separation_fraction,
        }

    stress = XWAMGeneratedSample(
        generation_seed=source.generation_seed,
        relative_actions=np.ascontiguousarray(relative_actions, dtype=np.float32),
        predicted_proprios=np.ascontiguousarray(
            source.predicted_proprios, dtype=np.float32
        ),
        rgb_futures=np.ascontiguousarray(source.rgb_futures, dtype=np.uint8),
        depth_futures=np.ascontiguousarray(source.depth_futures, dtype=np.uint8),
    )
    pool = build_candidate_pool(observation, (*natural_pool.samples, stress))
    stress_index = natural_count
    source_id = pool.candidates[source_natural_index].candidate_id
    annotated = []
    for index, candidate_source in enumerate(pool.sources):
        controlled = index == stress_index
        metadata = {
            "coordination_validity_version": E13_COORDINATION_VALIDITY_VERSION,
            "candidate_origin": (
                "e13_coordination_intervention" if controlled else "natural_xwam"
            ),
            "controlled_stress": controlled,
        }
        if controlled:
            metadata.update(
                {
                    "source_natural_candidate_id": source_id,
                    "stress_family": stress_family,
                    "transform_parameters": parameters,
                    "paired_future_transform": "keep_source_natural_future",
                    "paired_future_is_counterfactual": True,
                }
            )
        annotated.append(
            replace(
                candidate_source,
                source_candidate=replace(
                    candidate_source.source_candidate,
                    metadata={**candidate_source.source_candidate.metadata, **metadata},
                ),
                execution_candidate=replace(
                    candidate_source.execution_candidate,
                    metadata={
                        **candidate_source.execution_candidate.metadata,
                        **metadata,
                    },
                ),
            )
        )
    return CoordinationValidityPool(
        pool=XWAMCandidatePool(tuple(annotated), pool.samples),
        natural_candidate_count=natural_count,
        stress_index=stress_index,
        source_natural_index=source_natural_index,
        stress_family=stress_family,
        transform_parameters=parameters,
    )
