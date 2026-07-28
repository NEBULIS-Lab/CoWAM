"""Auditable X-WAM RoboTwin observation and action contracts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..schemas import (
    ROBOTWIN_EE_16,
    ActionSpec,
    AgentActionSpec,
    JointActionCandidate,
)

XWAM_VIEW_ORDER = ("head_camera", "left_camera", "right_camera")
XWAM_RELATIVE_EE_14 = ActionSpec(
    representation="relative_dual_ee_xyz_axisangle_gripper",
    agents=(
        AgentActionSpec(name="left", arm_dof=6, gripper_dof=1),
        AgentActionSpec(name="right", arm_dof=6, gripper_dof=1),
    ),
)
# These are copied from the released X-WAM RoboTwin deployment adapter.
BASE_COORD_XFORM = np.array(
    ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    dtype=np.float64,
)
EEF_AXES_XFORM = np.array(
    ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
    dtype=np.float64,
)


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def official_xwam_seed(env_rank: int, rollout_id: int, step_id: int) -> int:
    key = f"{int(env_rank)}_{int(rollout_id)}_{int(step_id)}"
    return int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest(), 16) % (2**32)


def _canonical_wxyz(rotation: Rotation) -> np.ndarray:
    try:
        xyzw = rotation.as_quat(canonical=True)
    except TypeError:
        xyzw = rotation.as_quat()
        flattened = np.asarray(xyzw, dtype=np.float64).reshape(-1, 4).copy()
        for quaternion in flattened:
            vector = quaternion[:3]
            first_nonzero = next((value for value in vector if value != 0.0), 0.0)
            if quaternion[3] < 0.0 or (
                quaternion[3] == 0.0 and first_nonzero < 0.0
            ):
                quaternion *= -1.0
        xyzw = flattened.reshape(np.asarray(xyzw).shape)
    return np.asarray(xyzw, dtype=np.float64)[..., (3, 0, 1, 2)]


def _xwam_arm_proprio(endpose: Any, gripper: Any) -> np.ndarray:
    endpose = np.asarray(endpose, dtype=np.float64)
    if endpose.shape != (7,):
        raise ValueError(f"Expected xyz+wxyz end pose, got {endpose.shape}")
    xyz = endpose[:3] @ BASE_COORD_XFORM.T
    rotation = Rotation.from_quat(endpose[3:][[1, 2, 3, 0]]).as_matrix()
    rotation = BASE_COORD_XFORM @ rotation @ EEF_AXES_XFORM
    return np.concatenate(
        (xyz, _canonical_wxyz(Rotation.from_matrix(rotation)), [float(gripper)])
    )


@dataclass(frozen=True, slots=True)
class XWAMObservation:
    video: np.ndarray
    proprio: np.ndarray
    prompt: str
    view_order: tuple[str, ...] = XWAM_VIEW_ORDER

    def __post_init__(self) -> None:
        if self.video.ndim != 4 or self.video.shape[0] != len(self.view_order):
            raise ValueError("X-WAM video must have shape [3,H,W,3]")
        if self.video.shape[-1] != 3 or self.video.dtype != np.float32:
            raise ValueError("X-WAM video must be float32 RGB")
        if self.proprio.shape != (16,) or self.proprio.dtype != np.float64:
            raise ValueError("X-WAM proprio must be float64 with shape [16]")
        if not np.isfinite(self.video).all() or not np.isfinite(self.proprio).all():
            raise ValueError("X-WAM inputs must be finite")
        if not self.prompt.strip():
            raise ValueError("X-WAM prompt must not be empty")


def extract_xwam_observation(raw_observation: dict[str, Any], prompt: str) -> XWAMObservation:
    sensors = raw_observation.get("observation", {})
    missing = [name for name in XWAM_VIEW_ORDER if name not in sensors]
    if missing:
        raise ValueError(f"X-WAM observation is missing views: {missing}")
    rgbs = np.stack(
        [np.asarray(sensors[name]["rgb"], dtype=np.float32) for name in XWAM_VIEW_ORDER]
    )
    video = np.ascontiguousarray(rgbs / 127.5 - 1.0, dtype=np.float32)
    endpose = raw_observation.get("endpose", {})
    required = {
        "left_endpose",
        "left_gripper",
        "right_endpose",
        "right_gripper",
    }
    missing_endpose = sorted(required - set(endpose))
    if missing_endpose:
        raise ValueError(f"X-WAM observation is missing endpose fields: {missing_endpose}")
    proprio = np.concatenate(
        (
            _xwam_arm_proprio(endpose["left_endpose"], endpose["left_gripper"]),
            _xwam_arm_proprio(endpose["right_endpose"], endpose["right_gripper"]),
        )
    )
    return XWAMObservation(video=video, proprio=proprio, prompt=str(prompt))


def _accumulate_arm(initial: np.ndarray, actions: np.ndarray) -> np.ndarray:
    poses = np.zeros((actions.shape[0], 8), dtype=np.float64)
    position = initial[:3].copy()
    rotation = Rotation.from_quat(initial[3:7][[1, 2, 3, 0]])
    gripper = float(initial[7])
    for index, action in enumerate(actions):
        position += action[:3]
        rotation = Rotation.from_rotvec(action[3:6]) * rotation
        gripper += float(action[6])
        poses[index, :3] = position
        poses[index, 3:7] = _canonical_wxyz(rotation)
        poses[index, 7] = gripper
    return poses


def _decode_arm_to_robotwin(poses: np.ndarray) -> np.ndarray:
    xyz = poses[:, :3] @ BASE_COORD_XFORM
    rotation = Rotation.from_quat(poses[:, 3:7][:, (1, 2, 3, 0)]).as_matrix()
    rotation = BASE_COORD_XFORM.T @ rotation @ EEF_AXES_XFORM.T
    quaternion = _canonical_wxyz(Rotation.from_matrix(rotation))
    return np.concatenate((xyz, quaternion, poses[:, 7:8]), axis=1)


def relative_actions_to_absolute_ee(
    initial_proprio: np.ndarray,
    relative_actions: np.ndarray,
) -> np.ndarray:
    initial_proprio = np.asarray(initial_proprio, dtype=np.float64)
    relative_actions = np.asarray(relative_actions, dtype=np.float64)
    if initial_proprio.shape != (16,):
        raise ValueError("initial_proprio must have shape [16]")
    if relative_actions.ndim != 2 or relative_actions.shape[1] != 14:
        raise ValueError("relative_actions must have shape [T,14]")
    if not np.isfinite(relative_actions).all():
        raise ValueError("relative_actions contain non-finite values")
    left = _decode_arm_to_robotwin(
        _accumulate_arm(initial_proprio[:8], relative_actions[:, :7])
    )
    right = _decode_arm_to_robotwin(
        _accumulate_arm(initial_proprio[8:], relative_actions[:, 7:])
    )
    return np.ascontiguousarray(np.concatenate((left, right), axis=1))


@dataclass(frozen=True, slots=True)
class XWAMSourceCandidate:
    source_candidate: JointActionCandidate
    execution_candidate: JointActionCandidate
    absolute_ee_actions: np.ndarray
    relative_action_sha256: str
    absolute_ee_sha256: str

    @classmethod
    def from_output(
        cls,
        *,
        sample_index: int,
        generation_seed: int,
        initial_proprio: np.ndarray,
        relative_actions: np.ndarray,
    ) -> XWAMSourceCandidate:
        relative = np.ascontiguousarray(relative_actions, dtype=np.float32)
        absolute = relative_actions_to_absolute_ee(initial_proprio, relative)
        relative_digest = array_sha256(relative)
        absolute_digest = array_sha256(absolute)
        candidate_id = f"xwam-sample-{sample_index:02d}-seed-{generation_seed}"
        source_candidate = JointActionCandidate.from_sequence(
            candidate_id=candidate_id,
            actions=relative,
            action_spec=XWAM_RELATIVE_EE_14,
            generation_seed=int(generation_seed),
            metadata={
                "proposer": "xwam",
                "candidate_index": int(sample_index),
                "relative_action_sha256": relative_digest,
                "absolute_ee_sha256": absolute_digest,
            },
        )
        execution_candidate = JointActionCandidate.from_sequence(
            candidate_id=candidate_id,
            actions=absolute,
            action_spec=ROBOTWIN_EE_16,
            generation_seed=int(generation_seed),
            metadata={
                "proposer": "xwam",
                "candidate_index": int(sample_index),
                "source_representation": XWAM_RELATIVE_EE_14.representation,
                "relative_action_sha256": relative_digest,
                "executed_action_sha256": absolute_digest,
            },
        )
        return cls(
            source_candidate,
            execution_candidate,
            absolute,
            relative_digest,
            absolute_digest,
        )
