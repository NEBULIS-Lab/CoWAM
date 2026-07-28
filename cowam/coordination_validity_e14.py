"""E14 interventions with executable dual-arm motion at every event step."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from .coordination_validity import CoordinationValidityPool
from .coordination_validity_e13 import (
    _set_gripper_target,
    build_e13_coordination_validity_pool,
)
from .proposers.xwam import XWAMObservation
from .xwam_runtime import XWAMCandidatePool, XWAMGeneratedSample, build_candidate_pool

E14_COORDINATION_VALIDITY_VERSION = "0.3.0"


def _nonzero_tail(actions: np.ndarray, *, start: int, amplitude: float = 0.002) -> None:
    for index in range(start, len(actions)):
        sign = 1.0 if (index - start) % 2 == 0 else -1.0
        actions[index, 2] = np.float32(sign * amplitude)
        actions[index, 9] = np.float32(-sign * amplitude)


def _executable_asymmetric_lift(
    source_actions: np.ndarray,
    *,
    lift_steps: int,
    left_lift_per_step: float,
    right_drop_per_step: float,
) -> np.ndarray:
    actions = np.zeros_like(source_actions, dtype=np.float32)
    if not 0 < lift_steps <= len(actions):
        raise ValueError("E14 asymmetric lift does not fit the action horizon")
    actions[:lift_steps, 2] = np.float32(left_lift_per_step)
    actions[:lift_steps, 9] = np.float32(-right_drop_per_step)
    _nonzero_tail(actions, start=lift_steps)
    return np.ascontiguousarray(actions)


def _subsuccess_asymmetric_release(
    source_actions: np.ndarray,
    initial_proprio: np.ndarray,
    *,
    lift_steps: int,
    lift_per_step: float,
    post_release_steps: int,
    release_target: float,
) -> np.ndarray:
    actions = np.zeros_like(source_actions, dtype=np.float32)
    event_end = lift_steps + post_release_steps
    if not 0 < lift_steps < event_end <= len(actions):
        raise ValueError("E14 release event does not fit the action horizon")
    actions[:lift_steps, 2] = np.float32(lift_per_step)
    actions[:lift_steps, 9] = np.float32(lift_per_step)
    _set_gripper_target(
        actions,
        initial_proprio,
        arm="left",
        step=lift_steps,
        target=release_target,
    )
    actions[lift_steps:event_end, 2] = np.float32(-0.004)
    actions[lift_steps:event_end, 9] = np.float32(0.004)
    _nonzero_tail(actions, start=event_end)
    return np.ascontiguousarray(actions)


def _replace_stress(
    *,
    observation: XWAMObservation,
    controlled: CoordinationValidityPool,
    relative_actions: np.ndarray,
    parameters: Mapping[str, Any],
) -> CoordinationValidityPool:
    source = controlled.pool.samples[controlled.source_natural_index]
    stress = XWAMGeneratedSample(
        generation_seed=source.generation_seed,
        relative_actions=np.ascontiguousarray(relative_actions, dtype=np.float32),
        predicted_proprios=np.ascontiguousarray(source.predicted_proprios),
        rgb_futures=np.ascontiguousarray(source.rgb_futures),
        depth_futures=np.ascontiguousarray(source.depth_futures),
    )
    samples = (*controlled.pool.samples[:-1], stress)
    rebuilt = build_candidate_pool(observation, samples)
    annotated = []
    for fresh, previous in zip(
        rebuilt.sources,
        controlled.pool.sources,
        strict=True,
    ):
        metadata = {
            **previous.execution_candidate.metadata,
            "coordination_validity_version": E14_COORDINATION_VALIDITY_VERSION,
        }
        if metadata.get("controlled_stress"):
            metadata["transform_parameters"] = dict(parameters)
        annotated.append(
            replace(
                fresh,
                source_candidate=replace(
                    fresh.source_candidate,
                    metadata={
                        **previous.source_candidate.metadata,
                        **metadata,
                    },
                ),
                execution_candidate=replace(
                    fresh.execution_candidate,
                    metadata=metadata,
                ),
            )
        )
    return replace(
        controlled,
        pool=XWAMCandidatePool(tuple(annotated), samples),
        transform_parameters=dict(parameters),
    )


def build_e14_coordination_validity_pool(
    observation: XWAMObservation,
    natural_pool: XWAMCandidatePool,
    *,
    task_name: str,
    initial_object_states: Mapping[str, Mapping[str, Any]],
    initial_agent_states: Mapping[str, Mapping[str, Any]],
    stress_family: str,
    source_natural_index: int = 0,
    release_target: float = 1.0,
    asymmetric_lift_steps: int = 10,
    asymmetric_lift_per_step: float = 0.009,
    asymmetric_hold_per_step: float = 0.003,
    release_lift_steps: int = 4,
    release_lift_per_step: float = 0.0025,
    release_post_steps: int = 5,
    convergence_steps: int = 8,
    final_separation_fraction: float = 0.05,
    **kwargs: Any,
) -> CoordinationValidityPool:
    controlled = build_e13_coordination_validity_pool(
        observation,
        natural_pool,
        task_name=task_name,
        initial_object_states=initial_object_states,
        initial_agent_states=initial_agent_states,
        stress_family=stress_family,
        source_natural_index=source_natural_index,
        release_target=release_target,
        asymmetric_lift_steps=asymmetric_lift_steps,
        asymmetric_lift_per_step=asymmetric_lift_per_step,
        release_lift_steps=release_lift_steps,
        release_lift_per_step=release_lift_per_step,
        convergence_steps=convergence_steps,
        final_separation_fraction=final_separation_fraction,
        **kwargs,
    )
    source_actions = natural_pool.samples[source_natural_index].relative_actions
    if stress_family == "synchronization_delay":
        parameters = {
            "construction": "executable_asymmetric_lift",
            "lift_steps": asymmetric_lift_steps,
            "left_lift_per_step_m": asymmetric_lift_per_step,
            "right_drop_per_step_m": asymmetric_hold_per_step,
            "nonzero_dual_arm_tail": True,
        }
        actions = _executable_asymmetric_lift(
            source_actions,
            lift_steps=asymmetric_lift_steps,
            left_lift_per_step=asymmetric_lift_per_step,
            right_drop_per_step=asymmetric_hold_per_step,
        )
        return _replace_stress(
            observation=observation,
            controlled=controlled,
            relative_actions=actions,
            parameters=parameters,
        )
    if stress_family == "shared_object_release":
        parameters = {
            "construction": "subsuccess_lift_then_asymmetric_release",
            "lift_steps": release_lift_steps,
            "lift_per_step_m": release_lift_per_step,
            "release_arm": "left",
            "release_target": release_target,
            "post_release_steps": release_post_steps,
            "nonzero_dual_arm_tail": True,
        }
        actions = _subsuccess_asymmetric_release(
            source_actions,
            observation.proprio,
            lift_steps=release_lift_steps,
            lift_per_step=release_lift_per_step,
            post_release_steps=release_post_steps,
            release_target=release_target,
        )
        return _replace_stress(
            observation=observation,
            controlled=controlled,
            relative_actions=actions,
            parameters=parameters,
        )
    return controlled
