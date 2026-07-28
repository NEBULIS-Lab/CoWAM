#!/usr/bin/env python3
"""Run one model-independent RoboTwin expert and v0.3 media screen."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.camera_qa import audit_camera_coverage  # noqa: E402
from cowam.camera_setup import apply_static_camera_pose_overrides  # noqa: E402
from cowam.coordination.expanded import (  # noqa: E402
    ExpandedProgressEvaluator,
    load_expanded_coordination_specs,
)
from cowam.coordination.v031 import (  # noqa: E402
    V031ProgressEvaluator,
    install_v031_object_aliases,
    load_v031_coordination_specs,
)
from cowam.environments import RoboTwinAdapter, load_robotwin_task  # noqa: E402
from cowam.media import MediaSpec, MultiCameraRecorder, validate_media_manifest  # noqa: E402
from cowam.protocol import load_protocol, protocol_digest, validate_assignment  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            default=lambda value: value.tolist()
            if isinstance(value, np.ndarray)
            else str(value),
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _camera_shapes(observation: Any, camera_names: tuple[str, ...]) -> dict[str, list[int]]:
    return {
        name: list(np.asarray(observation.sensors[name]["rgb"]).shape)
        for name in camera_names
    }


def _workspace_points(adapter: RoboTwinAdapter, tracked_fields: tuple[str, ...]) -> dict[str, Any]:
    object_states = adapter.get_object_states()
    points = {
        f"object/{field}": object_states[field]["position"] for field in tracked_fields
    }
    points.update(
        {
            f"tcp/{side}": state["tcp_pose"][:3]
            for side, state in adapter.get_agent_states().items()
        }
    )
    return points


def _run_expert_trajectory(task: Any) -> tuple[Any | None, dict[str, str] | None]:
    try:
        return task.play_once(), None
    except Exception as error:  # The report must survive deterministic expert failures.
        return None, {
            "type": type(error).__name__,
            "message": str(error),
        }


def _uses_v031_contract(protocol: dict[str, Any]) -> bool:
    return bool(
        "v0.3.1" in str(protocol["framework_id"])
        or protocol.get("framework_status")
        == "evidence-consolidation-confirmatory-frozen"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--split-role",
        choices=("screen", "smoke", "discovery", "evaluation"),
        default="screen",
    )
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--camera-type", default="Large_D435")
    parser.add_argument("--capture-every", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.capture_every <= 0:
        raise ValueError("capture-every must be positive")
    for name in (
        "protocol_config",
        "coordination_config",
        "robotwin_root",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    protocol = load_protocol(args.protocol_config)
    validate_assignment(
        protocol,
        split_role=args.split_role,
        task=args.task,
        seed=args.seed,
    )
    is_v031 = _uses_v031_contract(protocol)
    specs = (
        load_v031_coordination_specs(args.coordination_config)
        if is_v031
        else load_expanded_coordination_specs(args.coordination_config)
    )
    spec = specs[args.task]
    media_spec = MediaSpec.from_mapping(protocol["runtime"]["media"])
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=protocol["instructions"][args.task],
        camera_type=args.camera_type,
    )
    started = time.perf_counter()
    try:
        media_config = protocol["runtime"]["media"]
        camera_pose_overrides = (
            apply_static_camera_pose_overrides(
                task,
                media_config.get("global_camera_pose_overrides", {}),
            )
            if is_v031
            else {}
        )
        if is_v031:
            install_v031_object_aliases(args.task, task)
            progress_evaluator = V031ProgressEvaluator.from_task(args.task, task)
        else:
            progress_evaluator = ExpandedProgressEvaluator.from_task(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-v03-{args.split_role}-screen",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress_evaluator,
        )
        recorder = MultiCameraRecorder(media_spec)
        coverage_records = []
        primary_global_camera = str(media_config.get("primary_global_camera", ""))
        camera_config = (
            task.cameras.get_config()[primary_global_camera] if is_v031 else None
        )

        def record(event: str) -> Any:
            observation = adapter.observe()
            recorder.append(observation, events=(event,))
            if camera_config is not None:
                coverage = audit_camera_coverage(
                    camera_config,
                    _workspace_points(adapter, spec.tracked_object_fields),
                    width=media_spec.width,
                    height=media_spec.height,
                    edge_margin_px=int(media_config["global_camera_edge_margin_px"]),
                )
                coverage_records.append(
                    {
                        "event": event,
                        "task_step": int(observation.step),
                        **coverage,
                    }
                )
            return observation

        initial = record("initial")
        initial_state = np.asarray(initial.state, dtype=np.float64)
        initial_images = {
            name: np.asarray(initial.sensors[name]["rgb"]).copy()
            for name in media_spec.camera_names
        }
        initial_progress = adapter.get_task_progress()
        object_states = adapter.get_object_states()

        snapshot = adapter.snapshot()
        adapter.restore(snapshot)
        restored = adapter.observe()
        restore_state_error = float(
            np.max(np.abs(np.asarray(restored.state, dtype=np.float64) - initial_state))
        )
        restore_images_equal = all(
            np.array_equal(restored.sensors[name]["rgb"], image)
            for name, image in initial_images.items()
        )

        original_move = task.move
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        expert_phase_count = 0
        expert_boundaries: list[dict[str, Any]] = []

        def counted_dense_action(
            control_sequence: dict[str, Any], save_freq: int = -1
        ) -> Any:
            expert_boundaries.append(
                {
                    "decision_index": len(expert_boundaries),
                    "primitive_kind": "dense_control",
                }
            )
            return original_take_dense_action(control_sequence, save_freq=save_freq)

        def counted_together_move(
            left_target_pose: Any,
            right_target_pose: Any,
            left_constraint_pose: Any = None,
            right_constraint_pose: Any = None,
            save_freq: int = -1,
        ) -> Any:
            expert_boundaries.append(
                {
                    "decision_index": len(expert_boundaries),
                    "primitive_kind": "together_move",
                }
            )
            return original_together_move_to_pose(
                left_target_pose,
                right_target_pose,
                left_constraint_pose=left_constraint_pose,
                right_constraint_pose=right_constraint_pose,
                save_freq=save_freq,
            )

        def recorded_move(*action_args: Any, **action_kwargs: Any) -> Any:
            nonlocal expert_phase_count
            result = original_move(*action_args, **action_kwargs)
            expert_phase_count += 1
            if expert_phase_count % args.capture_every == 0:
                record(f"expert_phase_{expert_phase_count:03d}")
            return result

        task.move = recorded_move
        task.take_dense_action = counted_dense_action
        task.together_move_to_pose = counted_together_move
        try:
            expert_info, expert_error = _run_expert_trajectory(task)
        finally:
            task.move = original_move
            task.take_dense_action = original_take_dense_action
            task.together_move_to_pose = original_together_move_to_pose
        final_success = bool(
            expert_error is None and task.plan_success and adapter.get_success()
        )
        final_event = (
            "expert_success"
            if final_success
            else "expert_exception"
            if expert_error is not None
            else "expert_failure"
        )
        record(final_event)
        final_progress = adapter.get_task_progress()

        prefix = f"cowam_v03_{args.task}_s{args.seed}_expert_screen"
        media_manifest = recorder.export(args.output_dir, prefix=prefix)
        media_qa = validate_media_manifest(media_manifest)
        media_qa_path = args.output_dir / f"{prefix}__media_qa.json"
        _write_json(media_qa_path, media_qa)
        coverage_path = args.output_dir / f"{prefix}__global_camera_coverage.json"
        coverage_report = {
            "schema_version": "0.1.0",
            "camera_name": primary_global_camera if is_v031 else None,
            "records": coverage_records,
            "passed": bool(
                not is_v031
                or (coverage_records and all(item["passed"] for item in coverage_records))
            ),
        }
        _write_json(coverage_path, coverage_report)
        checks = {
            "expert_success": final_success,
            "tracked_fields_present": set(spec.tracked_object_fields).issubset(object_states),
            "initial_progress_available": initial_progress is not None,
            "final_progress_available": final_progress is not None,
            "snapshot_state_restored": restore_state_error <= float(
                protocol["runtime"]["state_tolerance"]
            ),
            "snapshot_cameras_restored": restore_images_equal,
            "native_camera_shapes": all(
                shape == [media_spec.height, media_spec.width, 3]
                for shape in _camera_shapes(initial, media_spec.camera_names).values()
            ),
            "media_qa": media_qa["passed"],
            "global_camera_workspace_coverage": coverage_report["passed"],
        }
        report = {
            "schema_version": "0.1.0",
            "framework_id": protocol["framework_id"],
            "protocol_sha256": protocol_digest(args.protocol_config),
            "split_role": args.split_role,
            "task": args.task,
            "seed": args.seed,
            "model_independent": True,
            "official_expert": True,
            "camera_type": args.camera_type,
            "camera_pose_overrides": camera_pose_overrides,
            "capture_every": args.capture_every,
            "camera_shapes": _camera_shapes(initial, media_spec.camera_names),
            "tracked_object_fields": list(spec.tracked_object_fields),
            "tracked_object_count": len(object_states),
            "initial_progress": initial_progress,
            "final_progress": final_progress,
            "expert_step_count": int(task.take_action_cnt),
            "expert_phase_count": expert_phase_count,
            "expert_boundary_count": len(expert_boundaries),
            "expert_boundaries": expert_boundaries,
            "planner_success": bool(task.plan_success),
            "expert_info": expert_info,
            "expert_error": expert_error,
            "snapshot_restore_state_max_abs": restore_state_error,
            "snapshot_restore_cameras_equal": restore_images_equal,
            "media_manifest": media_manifest,
            "media_qa_path": str(media_qa_path),
            "global_camera_coverage_path": str(coverage_path),
            "global_camera_coverage": coverage_report,
            "checks": checks,
            "wall_seconds": time.perf_counter() - started,
            "ok": all(checks.values()),
        }
        _write_json(args.report, report)
        print(json.dumps(report, indent=2, default=str), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
