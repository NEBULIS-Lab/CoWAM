#!/usr/bin/env python3
"""Run one preregistered reserve-task expert and four-camera screen."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.environments import RoboTwinAdapter, load_robotwin_task  # noqa: E402
from cowam.media import MediaSpec, MultiCameraRecorder, validate_media_manifest  # noqa: E402
from cowam.protocol import load_protocol, protocol_digest  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_assignment(path: Path, task: str, seed: int) -> tuple[dict[str, Any], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in payload["tasks"] if row["task"] == task]
    if len(rows) != 1:
        raise ValueError(f"Reserve registry has {len(rows)} rows for {task!r}")
    row = rows[0]
    if seed not in {int(value) for value in row["seeds"]}:
        raise ValueError(f"Seed {seed} is not preregistered for reserve task {task}")
    return row, str(payload["screen_id"])


def _camera_shapes(observation: Any, camera_names: tuple[str, ...]) -> dict[str, list[int]]:
    return {
        name: list(np.asarray(observation.sensors[name]["rgb"]).shape)
        for name in camera_names
    }


def _agent_path(states: list[dict[str, Any]], side: str) -> float:
    positions = [
        np.asarray(state[side]["tcp_pose"], dtype=np.float64)[:3] for state in states
    ]
    return float(
        sum(
            np.linalg.norm(after - before)
            for before, after in zip(positions, positions[1:], strict=False)
        )
    )


def _failure_report(
    *,
    args: argparse.Namespace,
    assignment: dict[str, Any],
    screen_id: str,
    protocol: dict[str, Any],
    started: float,
    stage: str,
    error: Exception,
    task: Any | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "0.1.0",
        "screen_id": screen_id,
        "reserve_config": str(args.reserve_config),
        "framework_id": protocol["framework_id"],
        "protocol_sha256": protocol_digest(args.protocol_config),
        "task": args.task,
        "seed": args.seed,
        "reserve_order": assignment["reserve_order"],
        "family": assignment["family"],
        "instruction": assignment["instruction"],
        "model_independent": True,
        "official_expert": True,
        "camera_type": args.camera_type,
        "arm_motion_paths": {"left": 0.0, "right": 0.0},
        "expert_step_count": int(getattr(task, "take_action_cnt", 0)),
        "expert_phase_count": 0,
        "planner_success": bool(getattr(task, "plan_success", False)),
        "expert_info": None,
        "expert_error": {
            "stage": stage,
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        },
        "snapshot_restore_state_max_abs": None,
        "snapshot_restore_cameras_equal": False,
        "camera_shapes": {},
        "media_manifest": None,
        "media_qa_path": None,
        "checks": {
            "expert_success": False,
            "both_arms_moved": False,
            "snapshot_state_restored": False,
            "snapshot_cameras_restored": False,
            "native_camera_shapes": False,
            "media_qa": False,
        },
        "wall_seconds": time.perf_counter() - started,
        "ok": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--reserve-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_RRT")
    parser.add_argument("--camera-type", default="Large_D435")
    parser.add_argument("--capture-every", type=int, default=1)
    parser.add_argument("--minimum-arm-path", type=float, default=0.02)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in ("protocol_config", "reserve_config", "robotwin_root", "output_dir", "report"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.capture_every <= 0 or args.minimum_arm_path < 0.0:
        raise ValueError("Capture interval must be positive and arm path non-negative")

    started = time.perf_counter()
    assignment, screen_id = _load_assignment(args.reserve_config, args.task, args.seed)
    protocol = load_protocol(args.protocol_config)
    media_spec = MediaSpec.from_mapping(protocol["runtime"]["media"])
    task = None
    try:
        task = load_robotwin_task(
            args.robotwin_root,
            args.task,
            task_config=args.task_config,
            seed=args.seed,
            planner=args.planner,
            instruction=assignment["instruction"],
            camera_type=args.camera_type,
        )
    except Exception as error:
        report = _failure_report(
            args=args,
            assignment=assignment,
            screen_id=screen_id,
            protocol=protocol,
            started=started,
            stage="environment_setup",
            error=error,
        )
        _write_json(args.report, report)
        print(json.dumps(report, indent=2, default=str), flush=True)
        return 1
    try:
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-v03-reserve-screen",
        )
        recorder = MultiCameraRecorder(media_spec)
        initial = adapter.observe()
        recorder.append(initial, events=("initial",))
        initial_state = np.asarray(initial.state, dtype=np.float64)
        initial_images = {
            name: np.asarray(initial.sensors[name]["rgb"]).copy()
            for name in media_spec.camera_names
        }
        initial_snapshot = adapter.snapshot()
        adapter.restore(initial_snapshot)
        restored = adapter.observe()
        restore_error = float(
            np.max(np.abs(np.asarray(restored.state, dtype=np.float64) - initial_state))
        )
        restore_images_equal = all(
            np.array_equal(restored.sensors[name]["rgb"], image)
            for name, image in initial_images.items()
        )

        agent_states = [adapter.get_agent_states()]
        original_move = task.move
        expert_phase_count = 0

        def recorded_move(*action_args: Any, **action_kwargs: Any) -> Any:
            nonlocal expert_phase_count
            result = original_move(*action_args, **action_kwargs)
            expert_phase_count += 1
            agent_states.append(adapter.get_agent_states())
            if expert_phase_count % args.capture_every == 0:
                recorder.append(
                    adapter.observe(),
                    events=(f"expert_phase_{expert_phase_count:03d}",),
                )
            return result

        task.move = recorded_move
        expert_info = None
        expert_error = None
        try:
            expert_info = task.play_once()
        except Exception as error:  # preserve setup/planner failures as screen evidence
            expert_error = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
        finally:
            task.move = original_move

        final = adapter.observe()
        final_success = bool(
            expert_error is None and task.plan_success and adapter.get_success()
        )
        recorder.append(
            final,
            events=("expert_success" if final_success else "expert_failure",),
        )
        arm_paths = {side: _agent_path(agent_states, side) for side in ("left", "right")}
        prefix = f"cowam_v03_reserve_{args.task}_s{args.seed}_expert_screen"
        media_manifest = recorder.export(args.output_dir, prefix=prefix)
        media_qa = validate_media_manifest(media_manifest)
        media_qa_path = args.output_dir / f"{prefix}__media_qa.json"
        _write_json(media_qa_path, media_qa)
        checks = {
            "expert_success": final_success,
            "both_arms_moved": all(
                path >= args.minimum_arm_path for path in arm_paths.values()
            ),
            "snapshot_state_restored": restore_error
            <= float(protocol["runtime"]["state_tolerance"]),
            "snapshot_cameras_restored": restore_images_equal,
            "native_camera_shapes": all(
                shape == [media_spec.height, media_spec.width, 3]
                for shape in _camera_shapes(initial, media_spec.camera_names).values()
            ),
            "media_qa": media_qa["passed"],
        }
        report = {
            "schema_version": "0.1.0",
            "screen_id": screen_id,
            "reserve_config": str(args.reserve_config),
            "framework_id": protocol["framework_id"],
            "protocol_sha256": protocol_digest(args.protocol_config),
            "task": args.task,
            "seed": args.seed,
            "reserve_order": assignment["reserve_order"],
            "family": assignment["family"],
            "instruction": assignment["instruction"],
            "model_independent": True,
            "official_expert": True,
            "camera_type": args.camera_type,
            "arm_motion_paths": arm_paths,
            "expert_step_count": int(task.take_action_cnt),
            "expert_phase_count": expert_phase_count,
            "planner_success": bool(task.plan_success),
            "expert_info": expert_info,
            "expert_error": expert_error,
            "snapshot_restore_state_max_abs": restore_error,
            "snapshot_restore_cameras_equal": restore_images_equal,
            "camera_shapes": _camera_shapes(initial, media_spec.camera_names),
            "media_manifest": media_manifest,
            "media_qa_path": str(media_qa_path),
            "checks": checks,
            "wall_seconds": time.perf_counter() - started,
            "ok": all(checks.values()),
        }
        _write_json(args.report, report)
        print(json.dumps(report, indent=2, default=str), flush=True)
        return 0 if report["ok"] else 1
    except Exception as error:
        report = _failure_report(
            args=args,
            assignment=assignment,
            screen_id=screen_id,
            protocol=protocol,
            started=started,
            stage="screen_runtime",
            error=error,
            task=task,
        )
        _write_json(args.report, report)
        print(json.dumps(report, indent=2, default=str), flush=True)
        return 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
