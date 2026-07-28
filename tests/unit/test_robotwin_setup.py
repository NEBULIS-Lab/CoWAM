import copy

import pytest

from cowam.environments.robotwin_setup import _apply_camera_type


def _configs():
    task_config = {
        "camera": {
            "head_camera_type": "D435",
            "wrist_camera_type": "D435",
        }
    }
    robot_config = {
        "static_camera_list": [
            {"name": "head_camera", "type": "D435"},
            {"name": "front_camera", "type": "D435"},
        ]
    }
    return task_config, robot_config


def test_apply_camera_type_updates_all_four_recording_views() -> None:
    task_config, robot_config = _configs()
    _apply_camera_type(task_config, robot_config, "Large_D435")
    assert task_config["camera"] == {
        "head_camera_type": "Large_D435",
        "wrist_camera_type": "Large_D435",
    }
    assert [camera["type"] for camera in robot_config["static_camera_list"]] == [
        "Large_D435",
        "Large_D435",
    ]


def test_apply_camera_type_none_preserves_source_configuration() -> None:
    task_config, robot_config = _configs()
    expected = copy.deepcopy((task_config, robot_config))
    _apply_camera_type(task_config, robot_config, None)
    assert (task_config, robot_config) == expected


def test_apply_camera_type_rejects_empty_override() -> None:
    task_config, robot_config = _configs()
    with pytest.raises(ValueError, match="must not be empty"):
        _apply_camera_type(task_config, robot_config, "")
