#!/usr/bin/env python3
"""Capture counterfactual-ready states at RoboTwin expert primitive boundaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _control_summary(control_sequence: dict[str, Any]) -> dict[str, Any]:
    summary = {}
    for name, payload in control_sequence.items():
        if payload is None:
            summary[name] = None
        elif "position" in payload:
            summary[name] = {
                "kind": "arm",
                "control_steps": int(np.asarray(payload["position"]).shape[0]),
            }
        else:
            summary[name] = {
                "kind": "gripper",
                "control_steps": int(payload["num_step"]),
            }
    return summary


def _save_observation(path: Path, observation: Any) -> None:
    cameras = {
        f"{name}_rgb": np.asarray(payload["rgb"])
        for name, payload in observation.sensors.items()
        if isinstance(payload, dict) and "rgb" in payload
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        state=np.asarray(observation.state, dtype=np.float32),
        instruction=np.asarray(observation.instruction),
        **cameras,
    )


def _pose_payload(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "p") and hasattr(value, "q"):
        return {
            "position": np.asarray(value.p).tolist(),
            "quaternion_wxyz": np.asarray(value.q).tolist(),
        }
    return np.asarray(value).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    report_path = args.report.expanduser().resolve()

    sys.path.insert(0, str(args.cowam_root.expanduser().resolve()))
    from cowam.coordination import (
        PilotProgressEvaluator,
        load_pilot_coordination_specs,
    )
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.schemas import to_jsonable

    specs = load_pilot_coordination_specs(args.coordination_config)
    spec = specs[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=f"CoWAM expert-state capture for {args.task}",
    )
    try:
        progress = PilotProgressEvaluator.from_task(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        decisions = []

        def capture_before(primitive_kind: str, control: dict[str, Any]) -> dict[str, Any]:
            decision_index = len(decisions)
            observation = adapter.observe()
            snapshot = adapter.snapshot()
            observation_path = output_dir / f"decision-{decision_index:02d}.npz"
            _save_observation(observation_path, observation)
            record = {
                "decision_index": decision_index,
                "observation_path": str(observation_path),
                "state": observation.state,
                "progress_before": adapter.get_task_progress(),
                "agent_states_before": adapter.get_agent_states(),
                "object_states_before": adapter.get_object_states(),
                "primitive_kind": primitive_kind,
                "control": control,
                "snapshot_physics_bytes": len(snapshot.physics_state),
                "snapshot_pose_bytes": len(snapshot.pose_state),
            }
            decisions.append(record)
            return record

        def capture_after(record: dict[str, Any]) -> None:
            record.update(
                progress_after=adapter.get_task_progress(),
                success_after=adapter.get_success(),
                object_states_after=adapter.get_object_states(),
            )

        def capture_then_execute(control_sequence: dict[str, Any], save_freq: int = -1) -> Any:
            record = capture_before("dense_control", _control_summary(control_sequence))
            result = original_take_dense_action(control_sequence, save_freq=save_freq)
            capture_after(record)
            return result

        def capture_together_move(
            left_target_pose: Any,
            right_target_pose: Any,
            left_constraint_pose: Any = None,
            right_constraint_pose: Any = None,
            save_freq: int = -1,
        ) -> Any:
            record = capture_before(
                "together_move",
                {
                    "left_target_pose": _pose_payload(left_target_pose),
                    "right_target_pose": _pose_payload(right_target_pose),
                    "left_constraint_pose": _pose_payload(left_constraint_pose),
                    "right_constraint_pose": _pose_payload(right_constraint_pose),
                },
            )
            result = original_together_move_to_pose(
                left_target_pose,
                right_target_pose,
                left_constraint_pose=left_constraint_pose,
                right_constraint_pose=right_constraint_pose,
                save_freq=save_freq,
            )
            capture_after(record)
            return result

        task.take_dense_action = capture_then_execute
        task.together_move_to_pose = capture_together_move
        task.play_once()
        final_observation = adapter.observe()
        report = {
            "schema_version": "0.1.0",
            "task": args.task,
            "seed": args.seed,
            "decision_count": len(decisions),
            "plan_success": bool(task.plan_success),
            "task_success": adapter.get_success(),
            "final_progress": adapter.get_task_progress(),
            "final_state_dim": len(final_observation.state),
            "decisions": to_jsonable(decisions),
        }
        report["ok"] = bool(
            report["decision_count"] > 0
            and report["plan_success"]
            and report["task_success"]
            and report["final_state_dim"] == 14
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
