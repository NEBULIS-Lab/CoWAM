"""Adapter from the released FastWAM policy to CoWAM candidate schemas."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..schemas import ROBOTWIN_QPOS_14, JointActionCandidate, Observation


class FastWAMProposer:
    """Generate a fixed candidate pool by varying only FastWAM's diffusion seed."""

    def __init__(self, policy: Any, *, base_seed: int = 0, seed_stride: int = 1) -> None:
        if not callable(getattr(policy, "_infer_action_chunk", None)):
            raise TypeError(
                "FastWAM policy must expose _infer_action_chunk(observation, instruction)"
            )
        if seed_stride <= 0:
            raise ValueError("seed_stride must be positive")
        self.policy = policy
        self.base_seed = int(base_seed)
        self.seed_stride = int(seed_stride)

    @staticmethod
    def _raw_observation(observation: Observation) -> dict[str, Any]:
        if len(observation.state) != ROBOTWIN_QPOS_14.dimension:
            raise ValueError(
                f"FastWAM RoboTwin proposer expects a 14-D state, got {len(observation.state)}"
            )
        required_cameras = {"head_camera", "left_camera", "right_camera"}
        missing = required_cameras - set(observation.sensors)
        if missing:
            raise ValueError(f"FastWAM observation is missing cameras: {sorted(missing)}")
        return {
            "observation": observation.sensors,
            "joint_action": {"vector": np.asarray(observation.state, dtype=np.float32)},
        }

    def propose(self, observation: Observation, count: int) -> tuple[JointActionCandidate, ...]:
        if count < 2:
            raise ValueError("CoWAM requires at least two candidates to test joint validity")
        raw_observation = self._raw_observation(observation)
        original_seed = getattr(self.policy, "seed", None)
        candidates: list[JointActionCandidate] = []
        try:
            for index in range(count):
                seed = self.base_seed + index * self.seed_stride
                self.policy.seed = seed
                action_chunk = np.asarray(
                    self.policy._infer_action_chunk(raw_observation, observation.instruction),
                    dtype=np.float32,
                )
                if action_chunk.ndim != 2:
                    raise ValueError(
                        f"FastWAM candidate {index} must have shape [T,D], got {action_chunk.shape}"
                    )
                if action_chunk.shape[1] != ROBOTWIN_QPOS_14.dimension:
                    raise ValueError(
                        f"FastWAM candidate {index} has action dimension {action_chunk.shape[1]}; "
                        f"expected {ROBOTWIN_QPOS_14.dimension}"
                    )
                candidates.append(
                    JointActionCandidate.from_sequence(
                        candidate_id=f"fastwam-seed-{seed}",
                        actions=action_chunk,
                        generation_seed=seed,
                        metadata={"proposer": "fastwam", "candidate_index": index},
                    )
                )
        finally:
            self.policy.seed = original_seed
        return tuple(candidates)
