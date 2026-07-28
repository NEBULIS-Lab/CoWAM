#!/usr/bin/env python3
"""Validate RoboTwin snapshot/restore and deterministic branch replay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _camera_rgb(observation: Any) -> dict[str, np.ndarray]:
    return {
        name: np.asarray(payload["rgb"]).copy()
        for name, payload in observation.sensors.items()
        if isinstance(payload, dict) and "rgb" in payload
    }


def _array_delta(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    if left.shape != right.shape:
        return {"max_abs": float("inf"), "mean_abs": float("inf"), "changed_fraction": 1.0}
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return {
        "max_abs": float(np.max(delta)),
        "mean_abs": float(np.mean(delta)),
        "changed_fraction": float(np.mean(delta != 0)),
    }


def _observation_delta(left: Any, right: Any) -> dict[str, Any]:
    left_state = np.asarray(left.state, dtype=np.float64)
    right_state = np.asarray(right.state, dtype=np.float64)
    left_rgb = _camera_rgb(left)
    right_rgb = _camera_rgb(right)
    camera_names = sorted(set(left_rgb) | set(right_rgb))
    return {
        "state": _array_delta(left_state, right_state),
        "cameras": {
            name: _array_delta(left_rgb[name], right_rgb[name])
            if name in left_rgb and name in right_rgb
            else {"max_abs": float("inf"), "mean_abs": float("inf"), "changed_fraction": 1.0}
            for name in camera_names
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--task", default="lift_pot")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--action-delta", type=float, default=0.04)
    parser.add_argument("--camera-mean-tolerance", type=float, default=1.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--export-observation", type=Path)
    args = parser.parse_args()

    # RoboTwin resolves assets relative to its repository and changes cwd below.
    # Freeze artifact paths first so generated files remain in the run repository.
    report_path = args.report.expanduser().resolve() if args.report else None
    observation_path = (
        args.export_observation.expanduser().resolve() if args.export_observation else None
    )

    sys.path.insert(0, str(args.cowam_root.resolve()))
    from cowam.environments import RoboTwinAdapter, load_robotwin_task

    task = load_robotwin_task(
        args.robotwin_root.resolve(),
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=f"snapshot smoke test for {args.task}",
    )
    try:
        adapter = RoboTwinAdapter(task, episode_id=f"{args.task}-seed-{args.seed}")
        initial = adapter.observe()
        if observation_path:
            cameras = _camera_rgb(initial)
            observation_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                observation_path,
                state=np.asarray(initial.state, dtype=np.float32),
                instruction=np.asarray(initial.instruction),
                **{f"{name}_rgb": image for name, image in cameras.items()},
            )
        snapshot = adapter.snapshot()
        initial_action = np.asarray(initial.state, dtype=np.float32)
        actions = []
        for step in range(args.horizon):
            action = initial_action.copy()
            fraction = (step + 1) / args.horizon
            action[step % 6] += args.action_delta * fraction
            action[7 + (step % 6)] -= args.action_delta * fraction
            actions.append(action)

        branch_a = None
        for action in actions:
            branch_a = adapter.step(action)
        assert branch_a is not None
        adapter.restore(snapshot)
        restored = adapter.observe()
        restored_physics, restored_poses = adapter.codec.pack(task.scene)

        branch_b = None
        for action in actions:
            branch_b = adapter.step(action)
        assert branch_b is not None
        adapter.restore(snapshot)

        restore_delta = _observation_delta(initial, restored)
        replay_delta = _observation_delta(branch_a, branch_b)
        report = {
            "schema_version": "0.1.0",
            "task": args.task,
            "seed": args.seed,
            "planner": args.planner,
            "action_dim": len(initial_action),
            "horizon": args.horizon,
            "action_delta": args.action_delta,
            "physics_bytes": len(snapshot.physics_state),
            "pose_bytes": len(snapshot.pose_state),
            "physics_exact_after_restore": restored_physics == snapshot.physics_state,
            "poses_exact_after_restore": restored_poses == snapshot.pose_state,
            "restore_delta": restore_delta,
            "branch_replay_delta": replay_delta,
        }
        camera_restore_ok = all(
            value["mean_abs"] <= args.camera_mean_tolerance
            for value in restore_delta["cameras"].values()
        )
        camera_replay_ok = all(
            value["mean_abs"] <= args.camera_mean_tolerance
            for value in replay_delta["cameras"].values()
        )
        report["camera_mean_tolerance"] = args.camera_mean_tolerance
        report["visual_within_tolerance"] = camera_restore_ok and camera_replay_ok
        report["visual_replay_exact"] = all(
            value["max_abs"] == 0.0 for value in replay_delta["cameras"].values()
        )
        report["physics_ok"] = bool(
            len(initial_action) == 14
            and restore_delta["state"]["max_abs"] <= 1e-6
            and replay_delta["state"]["max_abs"] <= 1e-6
            and report["physics_exact_after_restore"]
            and report["poses_exact_after_restore"]
        )
        report["ok"] = report["physics_ok"] and report["visual_within_tolerance"]
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
