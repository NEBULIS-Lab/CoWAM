from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cowam.camera_setup import apply_static_camera_pose_overrides


class _Pose:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=np.float64)


class _Entity:
    def __init__(self) -> None:
        self.pose = _Pose(np.eye(4))

    def get_pose(self) -> _Pose:
        return self.pose

    def set_pose(self, pose: _Pose) -> None:
        self.pose = pose


def _task() -> SimpleNamespace:
    entity = _Entity()
    scene = SimpleNamespace(render_count=0)
    scene.update_render = lambda: setattr(scene, "render_count", scene.render_count + 1)
    cameras = SimpleNamespace(
        static_camera_name=["head_camera", "front_camera"],
        static_camera_list=[SimpleNamespace(entity=_Entity()), SimpleNamespace(entity=entity)],
    )
    return SimpleNamespace(cameras=cameras, scene=scene)


def test_applies_orthonormal_static_camera_pose() -> None:
    task = _task()
    report = apply_static_camera_pose_overrides(
        task,
        {
            "front_camera": {
                "position": [0.0, -1.1, 1.45],
                "target": [0.0, 0.0, 0.88],
                "left": [-1.0, 0.0, 0.0],
            }
        },
    )

    matrix = task.cameras.static_camera_list[1].entity.pose.matrix
    assert np.allclose(matrix[:3, 3], [0.0, -1.1, 1.45])
    assert np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3))
    assert np.linalg.det(matrix[:3, :3]) == pytest.approx(1.0)
    assert report["front_camera"]["position"] == [0.0, -1.1, 1.45]
    assert task.scene.render_count == 1


def test_rejects_unknown_or_degenerate_camera_pose() -> None:
    task = _task()
    with pytest.raises(ValueError, match="Unknown static camera"):
        apply_static_camera_pose_overrides(task, {"missing": {}})
    with pytest.raises(ValueError, match="camera forward"):
        apply_static_camera_pose_overrides(
            task,
            {
                "front_camera": {
                    "position": [0.0, 0.0, 1.0],
                    "target": [0.0, 0.0, 1.0],
                    "left": [-1.0, 0.0, 0.0],
                }
            },
        )
