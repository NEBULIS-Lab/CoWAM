"""Lazy RoboTwin task construction with per-run planner overrides."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import yaml


def _apply_camera_type(
    config: dict[str, Any],
    robot_config: dict[str, Any],
    camera_type: str | None,
) -> None:
    if camera_type is None:
        return
    if not camera_type:
        raise ValueError("camera_type must not be empty")
    config["camera"]["head_camera_type"] = camera_type
    config["camera"]["wrist_camera_type"] = camera_type
    for camera in robot_config.get("static_camera_list", ()):
        camera["type"] = camera_type


def load_robotwin_task(
    robotwin_root: Path,
    task_name: str,
    *,
    task_config: str = "demo_clean",
    seed: int = 100000,
    planner: str = "mplib_screw",
    instruction: str | None = None,
    camera_type: str | None = None,
) -> Any:
    """Build one task while leaving the shared embodiment config untouched."""
    robotwin_root = robotwin_root.expanduser().resolve()
    sys.path.insert(0, str(robotwin_root))
    os.chdir(robotwin_root)

    from envs import CONFIGS_PATH

    config_path = robotwin_root / "task_config" / f"{task_config}.yml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(
        task_name=task_name,
        task_config=task_config,
        eval_mode=True,
        eval_video_log=False,
        render_freq=0,
        save_data=False,
        need_plan=True,
    )

    embodiment_types = yaml.safe_load(
        (Path(CONFIGS_PATH) / "_embodiment_config.yml").read_text(encoding="utf-8")
    )
    embodiment = config["embodiment"]
    if len(embodiment) != 1:
        raise RuntimeError("CoWAM currently expects one dual-arm RoboTwin embodiment")
    robot_file = embodiment_types[embodiment[0]]["file_path"]
    config["left_robot_file"] = robot_file
    config["right_robot_file"] = robot_file
    config["dual_arm_embodied"] = True
    robot_config = yaml.safe_load(
        (robotwin_root / robot_file / "config.yml").read_text(encoding="utf-8")
    )
    robot_config["planner"] = planner
    _apply_camera_type(config, robot_config, camera_type)
    config["left_embodiment_config"] = robot_config
    config["right_embodiment_config"] = robot_config

    module = importlib.import_module(f"envs.{task_name}")
    task = getattr(module, task_name)()
    task.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
    task.set_instruction(instruction or f"CoWAM evaluation for {task_name}")
    return task
