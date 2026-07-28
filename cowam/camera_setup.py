"""Project-local static-camera pose overrides for formal evidence capture."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _unit(vector: np.ndarray, *, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-9:
        raise ValueError(f"{name} must be a finite non-zero vector")
    return vector / norm


def apply_static_camera_pose_overrides(
    task_env: Any,
    overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Apply fixed recording poses without modifying RoboTwin configuration files."""
    cameras = getattr(task_env, "cameras", None)
    if cameras is None:
        raise ValueError("RoboTwin task does not expose cameras")
    names = tuple(str(name) for name in cameras.static_camera_name)
    static_cameras = tuple(cameras.static_camera_list)
    if len(names) != len(static_cameras):
        raise ValueError("RoboTwin static camera names and instances are misaligned")

    report: dict[str, Any] = {}
    for camera_name, raw_config in overrides.items():
        if camera_name not in names:
            raise ValueError(f"Unknown static camera override: {camera_name!r}")
        position = np.asarray(raw_config["position"], dtype=np.float64)
        target = np.asarray(raw_config["target"], dtype=np.float64)
        left_hint = np.asarray(raw_config["left"], dtype=np.float64)
        if position.shape != (3,) or target.shape != (3,) or left_hint.shape != (3,):
            raise ValueError("Camera position, target, and left vectors must be 3-D")
        if not all(np.isfinite(value).all() for value in (position, target, left_hint)):
            raise ValueError("Camera pose override contains non-finite values")

        forward = _unit(target - position, name="camera forward")
        left = left_hint - float(np.dot(left_hint, forward)) * forward
        left = _unit(left, name="camera left")
        up = _unit(np.cross(forward, left), name="camera up")
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = np.stack((forward, left, up), axis=1)
        matrix[:3, 3] = position

        camera = static_cameras[names.index(camera_name)]
        current_pose = camera.entity.get_pose()
        camera.entity.set_pose(type(current_pose)(matrix))
        report[camera_name] = {
            "position": position.tolist(),
            "target": target.tolist(),
            "left": left.tolist(),
            "forward": forward.tolist(),
            "up": up.tolist(),
            "transform": matrix.tolist(),
        }

    update_render = getattr(task_env.scene, "update_render", None)
    if report and callable(update_render):
        update_render()
    return report
