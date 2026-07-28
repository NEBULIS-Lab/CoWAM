"""Controlled X-WAM opportunity pools for selective-intervention evaluation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .proposers.xwam import XWAMObservation, array_sha256
from .xwam_runtime import (
    XWAMCandidatePool,
    XWAMGeneratedSample,
    build_candidate_pool,
)

CONTROLLED_OPPORTUNITY_VERSION = "0.1.0"
_ARM_GRIPPER_INDICES = {"left": (6, 7), "right": (13, 15)}


def force_gripper_release(
    relative_actions: np.ndarray,
    initial_proprio: np.ndarray,
    *,
    release_step: int,
    release_target: float,
    arms: tuple[str, ...] = ("left", "right"),
) -> np.ndarray:
    """Force selected X-WAM grippers to open and remain open."""
    actions = np.ascontiguousarray(relative_actions, dtype=np.float32).copy()
    proprio = np.asarray(initial_proprio, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 14:
        raise ValueError("X-WAM relative actions must have shape [T,14]")
    if proprio.shape != (16,) or not np.isfinite(proprio).all():
        raise ValueError("X-WAM initial proprio must be a finite 16-vector")
    if not 0 <= release_step < actions.shape[0]:
        raise ValueError("release_step must lie within the action horizon")
    if not np.isfinite(release_target):
        raise ValueError("release_target must be finite")
    if not arms or len(arms) != len(set(arms)):
        raise ValueError("arms must be unique and non-empty")
    if unknown := set(arms) - set(_ARM_GRIPPER_INDICES):
        raise ValueError(f"Unknown arms: {sorted(unknown)}")

    for arm in arms:
        action_index, proprio_index = _ARM_GRIPPER_INDICES[arm]
        gripper_before_release = float(proprio[proprio_index]) + float(
            actions[:release_step, action_index].sum()
        )
        actions[release_step, action_index] = np.float32(
            release_target - gripper_before_release
        )
        actions[release_step + 1 :, action_index] = 0.0
    return np.ascontiguousarray(actions, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class ControlledOpportunityPool:
    """A fixed natural pool augmented by one predeclared stress candidate."""

    pool: XWAMCandidatePool
    natural_candidate_count: int
    stress_index: int
    source_natural_index: int
    release_step: int
    release_target: float
    release_arms: tuple[str, ...]
    future_transform: str = "reverse_time_rgb_depth_proprio"

    def __post_init__(self) -> None:
        if self.natural_candidate_count < 2:
            raise ValueError("Controlled opportunity pools require at least two naturals")
        if len(self.pool.candidates) != self.natural_candidate_count + 1:
            raise ValueError("Controlled opportunity pool must add exactly one stress")
        if self.stress_index != self.natural_candidate_count:
            raise ValueError("Stress candidate must be the final fixed-pool candidate")
        if not 0 <= self.source_natural_index < self.natural_candidate_count:
            raise ValueError("Stress source index is outside the natural pool")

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
        candidates = self.pool.candidates
        samples = self.pool.samples
        return {
            "schema_version": CONTROLLED_OPPORTUNITY_VERSION,
            "pool_origin": "controlled_xwam_action_future_mismatch",
            "synthetic": True,
            "oracle_free_construction": True,
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
            "natural_candidate_count": self.natural_candidate_count,
            "natural_top1_candidate_id": self.natural_top1_candidate_id,
            "stress_candidate_id": self.stress_candidate_id,
            "stress_index": self.stress_index,
            "source_natural_index": self.source_natural_index,
            "release_step": self.release_step,
            "release_target": self.release_target,
            "release_arms": list(self.release_arms),
            "future_transform": self.future_transform,
            "strata": {
                "opportunity_positive_baseline_index": self.stress_index,
                "opportunity_negative_baseline_index": 0,
            },
            "sample_digests": [sample.digests() for sample in samples],
        }


def _annotate_pool(
    pool: XWAMCandidatePool,
    *,
    stress_index: int,
    source_natural_index: int,
    release_step: int,
    release_target: float,
    release_arms: tuple[str, ...],
) -> XWAMCandidatePool:
    sources = []
    source_id = pool.candidates[source_natural_index].candidate_id
    for index, source in enumerate(pool.sources):
        controlled = index == stress_index
        metadata = {
            "controlled_opportunity_version": CONTROLLED_OPPORTUNITY_VERSION,
            "candidate_origin": (
                "controlled_action_future_mismatch"
                if controlled
                else "natural_xwam"
            ),
            "controlled_stress": controlled,
        }
        if controlled:
            metadata.update(
                {
                    "source_natural_candidate_id": source_id,
                    "action_transform": "force_gripper_release",
                    "release_step": release_step,
                    "release_target": release_target,
                    "release_arms": list(release_arms),
                    "future_transform": "reverse_time_rgb_depth_proprio",
                    "paired_future_is_counterfactual": True,
                }
            )
        source_candidate = replace(
            source.source_candidate,
            metadata={**source.source_candidate.metadata, **metadata},
        )
        execution_candidate = replace(
            source.execution_candidate,
            metadata={**source.execution_candidate.metadata, **metadata},
        )
        sources.append(
            replace(
                source,
                source_candidate=source_candidate,
                execution_candidate=execution_candidate,
            )
        )
    return XWAMCandidatePool(tuple(sources), pool.samples)


def build_controlled_opportunity_pool(
    observation: XWAMObservation,
    natural_pool: XWAMCandidatePool,
    *,
    source_natural_index: int = 0,
    release_step: int = 0,
    release_target: float = 1.0,
    release_arms: tuple[str, ...] = ("left", "right"),
) -> ControlledOpportunityPool:
    """Append one deterministic stress action with time-reversed paired futures."""
    natural_count = len(natural_pool.samples)
    if natural_count < 2:
        raise ValueError("At least two natural X-WAM samples are required")
    if not 0 <= source_natural_index < natural_count:
        raise ValueError("source_natural_index is outside the natural pool")
    source = natural_pool.samples[source_natural_index]
    stress = XWAMGeneratedSample(
        generation_seed=source.generation_seed,
        relative_actions=force_gripper_release(
            source.relative_actions,
            observation.proprio,
            release_step=release_step,
            release_target=release_target,
            arms=release_arms,
        ),
        predicted_proprios=np.ascontiguousarray(
            source.predicted_proprios[::-1], dtype=np.float32
        ),
        rgb_futures=np.ascontiguousarray(source.rgb_futures[::-1], dtype=np.uint8),
        depth_futures=np.ascontiguousarray(
            source.depth_futures[::-1], dtype=np.uint8
        ),
    )
    pool = build_candidate_pool(observation, (*natural_pool.samples, stress))
    stress_index = natural_count
    pool = _annotate_pool(
        pool,
        stress_index=stress_index,
        source_natural_index=source_natural_index,
        release_step=release_step,
        release_target=release_target,
        release_arms=release_arms,
    )
    return ControlledOpportunityPool(
        pool=pool,
        natural_candidate_count=natural_count,
        stress_index=stress_index,
        source_natural_index=source_natural_index,
        release_step=release_step,
        release_target=release_target,
        release_arms=release_arms,
    )


def build_controlled_cross_modal_opportunity_pool(
    observation: XWAMObservation,
    natural_pool: XWAMCandidatePool,
    *,
    source_natural_index: int = 0,
    release_step: int = 0,
    release_target: float = 1.0,
    release_arms: tuple[str, ...] = ("left", "right"),
    future_transform: str = "reverse_time_rgb_depth_keep_proprio",
) -> ControlledOpportunityPool:
    """Append a release stress with an explicit cross-modal future transform."""
    allowed_transforms = {
        "reverse_time_rgb_depth_proprio",
        "reverse_time_rgb_depth_keep_proprio",
    }
    if future_transform not in allowed_transforms:
        raise ValueError(f"Unsupported controlled future transform: {future_transform}")
    natural_count = len(natural_pool.samples)
    if natural_count < 2:
        raise ValueError("At least two natural X-WAM samples are required")
    if not 0 <= source_natural_index < natural_count:
        raise ValueError("source_natural_index is outside the natural pool")
    source = natural_pool.samples[source_natural_index]
    predicted_proprios = (
        source.predicted_proprios[::-1]
        if future_transform == "reverse_time_rgb_depth_proprio"
        else source.predicted_proprios
    )
    stress = XWAMGeneratedSample(
        generation_seed=source.generation_seed,
        relative_actions=force_gripper_release(
            source.relative_actions,
            observation.proprio,
            release_step=release_step,
            release_target=release_target,
            arms=release_arms,
        ),
        predicted_proprios=np.ascontiguousarray(
            predicted_proprios, dtype=np.float32
        ),
        rgb_futures=np.ascontiguousarray(source.rgb_futures[::-1], dtype=np.uint8),
        depth_futures=np.ascontiguousarray(
            source.depth_futures[::-1], dtype=np.uint8
        ),
    )
    pool = build_candidate_pool(observation, (*natural_pool.samples, stress))
    stress_index = natural_count
    source_id = pool.candidates[source_natural_index].candidate_id
    annotated_sources = []
    for index, candidate_source in enumerate(pool.sources):
        controlled = index == stress_index
        metadata = {
            "controlled_opportunity_version": CONTROLLED_OPPORTUNITY_VERSION,
            "candidate_origin": (
                "controlled_action_future_mismatch"
                if controlled
                else "natural_xwam"
            ),
            "controlled_stress": controlled,
        }
        if controlled:
            metadata.update(
                {
                    "source_natural_candidate_id": source_id,
                    "action_transform": "force_gripper_release",
                    "release_step": release_step,
                    "release_target": release_target,
                    "release_arms": list(release_arms),
                    "future_transform": future_transform,
                    "paired_future_is_counterfactual": True,
                }
            )
        annotated_sources.append(
            replace(
                candidate_source,
                source_candidate=replace(
                    candidate_source.source_candidate,
                    metadata={
                        **candidate_source.source_candidate.metadata,
                        **metadata,
                    },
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
    annotated_pool = XWAMCandidatePool(tuple(annotated_sources), pool.samples)
    return ControlledOpportunityPool(
        pool=annotated_pool,
        natural_candidate_count=natural_count,
        stress_index=stress_index,
        source_natural_index=source_natural_index,
        release_step=release_step,
        release_target=release_target,
        release_arms=release_arms,
        future_transform=future_transform,
    )


def build_pairing_shuffle_ablation(
    observation: XWAMObservation,
    controlled: ControlledOpportunityPool,
    *,
    shift: int = 1,
) -> XWAMCandidatePool:
    """Rotate RGBD/proprio futures while preserving every candidate action."""
    samples = controlled.pool.samples
    count = len(samples)
    if not 0 < shift < count:
        raise ValueError("Pairing shuffle shift must satisfy 0 < shift < pool size")
    shuffled_samples = []
    for action_index, action_sample in enumerate(samples):
        future_index = (action_index + shift) % count
        future_sample = samples[future_index]
        shuffled_samples.append(
            XWAMGeneratedSample(
                generation_seed=action_sample.generation_seed,
                relative_actions=np.ascontiguousarray(
                    action_sample.relative_actions, dtype=np.float32
                ),
                predicted_proprios=np.ascontiguousarray(
                    future_sample.predicted_proprios, dtype=np.float32
                ),
                rgb_futures=np.ascontiguousarray(
                    future_sample.rgb_futures, dtype=np.uint8
                ),
                depth_futures=np.ascontiguousarray(
                    future_sample.depth_futures, dtype=np.uint8
                ),
            )
        )
    pool = build_candidate_pool(observation, shuffled_samples)
    sources = []
    for index, source in enumerate(pool.sources):
        future_index = (index + shift) % count
        metadata = {
            "candidate_origin": "controlled_pairing_shuffle",
            "controlled_opportunity_version": CONTROLLED_OPPORTUNITY_VERSION,
            "pairing_shuffle_shift": shift,
            "action_source_index": index,
            "future_source_index": future_index,
            "action_sha256": array_sha256(samples[index].relative_actions),
            "future_proprio_sha256": array_sha256(
                samples[future_index].predicted_proprios
            ),
        }
        sources.append(
            replace(
                source,
                source_candidate=replace(
                    source.source_candidate,
                    metadata={**source.source_candidate.metadata, **metadata},
                ),
                execution_candidate=replace(
                    source.execution_candidate,
                    metadata={**source.execution_candidate.metadata, **metadata},
                ),
            )
        )
    return XWAMCandidatePool(tuple(sources), tuple(shuffled_samples))
