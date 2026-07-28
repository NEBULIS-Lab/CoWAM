"""Deterministic coordination-validity interventions for paired X-WAM pools."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .controlled_opportunity import force_gripper_release
from .proposers.xwam import XWAMObservation
from .xwam_runtime import XWAMCandidatePool, XWAMGeneratedSample, build_candidate_pool

COORDINATION_VALIDITY_VERSION = "0.1.0"
STRESS_FAMILIES = (
    "synchronization_delay",
    "role_swap",
    "shared_object_release",
    "collision_convergence",
)


@dataclass(frozen=True, slots=True)
class CoordinationValidityPool:
    """A natural pool augmented by one predeclared coordination intervention."""

    pool: XWAMCandidatePool
    natural_candidate_count: int
    stress_index: int
    source_natural_index: int
    stress_family: str
    transform_parameters: dict[str, Any]

    @property
    def stress_candidate_id(self) -> str:
        return self.pool.candidates[self.stress_index].candidate_id

    @property
    def natural_top1_candidate_id(self) -> str:
        return self.pool.candidates[0].candidate_id

    def ordered_indices(self, *, baseline_index: int) -> tuple[int, ...]:
        if not 0 <= baseline_index < len(self.pool.candidates):
            raise ValueError("baseline_index is outside the controlled pool")
        return (baseline_index,) + tuple(
            index
            for index in range(len(self.pool.candidates))
            if index != baseline_index
        )

    def manifest(self) -> dict[str, Any]:
        return {
            "schema_version": COORDINATION_VALIDITY_VERSION,
            "pool_origin": "coordination_validity_controlled_intervention",
            "synthetic": True,
            "oracle_free_construction": True,
            "candidate_ids": [
                candidate.candidate_id for candidate in self.pool.candidates
            ],
            "natural_candidate_count": self.natural_candidate_count,
            "natural_top1_candidate_id": self.natural_top1_candidate_id,
            "stress_candidate_id": self.stress_candidate_id,
            "stress_index": self.stress_index,
            "source_natural_index": self.source_natural_index,
            "stress_family": self.stress_family,
            "transform_parameters": self.transform_parameters,
            "paired_future_transform": "keep_source_natural_future",
            "strata": {
                "opportunity_positive_baseline_index": self.stress_index,
                "opportunity_negative_baseline_index": 0,
            },
            "sample_digests": [sample.digests() for sample in self.pool.samples],
        }


def _delay_right_arm(actions: np.ndarray, *, delay_steps: int) -> np.ndarray:
    delayed = np.asarray(actions, dtype=np.float32).copy()
    if not 0 < delay_steps < len(delayed):
        raise ValueError("delay_steps must lie inside the action horizon")
    delayed[:delay_steps, 7:] = 0.0
    delayed[delay_steps:, 7:] = actions[:-delay_steps, 7:]
    return np.ascontiguousarray(delayed)


def _swap_arm_roles(actions: np.ndarray) -> np.ndarray:
    swapped = np.asarray(actions, dtype=np.float32).copy()
    swapped[:, :7] = actions[:, 7:]
    swapped[:, 7:] = actions[:, :7]
    return np.ascontiguousarray(swapped)


def _converge_arms(
    actions: np.ndarray,
    proprio: np.ndarray,
    *,
    move_steps: int,
    final_separation_fraction: float,
) -> np.ndarray:
    converged = np.asarray(actions, dtype=np.float32).copy()
    if not 0 < move_steps <= len(converged):
        raise ValueError("move_steps must lie inside the action horizon")
    if not 0.0 <= final_separation_fraction < 1.0:
        raise ValueError("final_separation_fraction must be in [0,1)")
    left = np.asarray(proprio[:3], dtype=np.float64)
    right = np.asarray(proprio[8:11], dtype=np.float64)
    closure = 0.5 * (1.0 - final_separation_fraction) * (right - left)
    converged[:, (0, 1, 2, 7, 8, 9)] = 0.0
    converged[:move_steps, :3] = np.float32(closure / move_steps)
    converged[:move_steps, 7:10] = np.float32(-closure / move_steps)
    return np.ascontiguousarray(converged)


def build_coordination_validity_pool(
    observation: XWAMObservation,
    natural_pool: XWAMCandidatePool,
    *,
    stress_family: str,
    source_natural_index: int = 0,
    delay_steps: int = 6,
    release_step: int = 0,
    release_target: float = 1.0,
    release_arms: tuple[str, ...] = ("left", "right"),
    convergence_steps: int = 8,
    final_separation_fraction: float = 0.05,
) -> CoordinationValidityPool:
    """Append one deterministic action intervention and retain its natural future."""
    if stress_family not in STRESS_FAMILIES:
        raise ValueError(f"Unsupported coordination stress family: {stress_family}")
    natural_count = len(natural_pool.samples)
    if natural_count < 2:
        raise ValueError("At least two natural X-WAM samples are required")
    if not 0 <= source_natural_index < natural_count:
        raise ValueError("source_natural_index is outside the natural pool")
    source = natural_pool.samples[source_natural_index]

    parameters: dict[str, Any]
    if stress_family == "synchronization_delay":
        relative_actions = _delay_right_arm(
            source.relative_actions, delay_steps=delay_steps
        )
        parameters = {"delayed_arm": "right", "delay_steps": delay_steps}
    elif stress_family == "role_swap":
        relative_actions = _swap_arm_roles(source.relative_actions)
        parameters = {"left_right_action_chunks_swapped": True}
    elif stress_family == "shared_object_release":
        relative_actions = force_gripper_release(
            source.relative_actions,
            observation.proprio,
            release_step=release_step,
            release_target=release_target,
            arms=release_arms,
        )
        parameters = {
            "release_step": release_step,
            "release_target": release_target,
            "release_arms": list(release_arms),
        }
    else:
        relative_actions = _converge_arms(
            source.relative_actions,
            observation.proprio,
            move_steps=convergence_steps,
            final_separation_fraction=final_separation_fraction,
        )
        parameters = {
            "convergence_steps": convergence_steps,
            "final_separation_fraction": final_separation_fraction,
        }

    stress = XWAMGeneratedSample(
        generation_seed=source.generation_seed,
        relative_actions=relative_actions,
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
            "coordination_validity_version": COORDINATION_VALIDITY_VERSION,
            "candidate_origin": (
                "coordination_validity_intervention" if controlled else "natural_xwam"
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
