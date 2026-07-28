#!/usr/bin/env python3
"""Capture and audit one initial v0.3.1 task view without running the expert."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.camera_qa import audit_camera_coverage  # noqa: E402
from cowam.camera_setup import apply_static_camera_pose_overrides  # noqa: E402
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
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--camera-type", default="Large_D435")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in ("protocol_config", "coordination_config", "robotwin_root", "output_dir", "report"):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    protocol = load_protocol(args.protocol_config)
    validate_assignment(protocol, split_role="screen", task=args.task, seed=args.seed)
    media_config = protocol["runtime"]["media"]
    media_spec = MediaSpec.from_mapping(media_config)
    spec = load_v031_coordination_specs(args.coordination_config)[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=protocol["instructions"][args.task],
        camera_type=args.camera_type,
    )
    try:
        camera_pose_overrides = apply_static_camera_pose_overrides(
            task, media_config.get("global_camera_pose_overrides", {})
        )
        install_v031_object_aliases(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-v031-camera-probe",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=V031ProgressEvaluator.from_task(args.task, task),
        )
        observation = adapter.observe()
        recorder = MultiCameraRecorder(media_spec)
        recorder.append(observation, events=("initial",))
        prefix = f"cowam_v031_{args.task}_s{args.seed}_camera_probe"
        manifest = recorder.export(args.output_dir, prefix=prefix)
        media_qa = validate_media_manifest(manifest)

        primary_camera = str(media_config["primary_global_camera"])
        object_states = adapter.get_object_states()
        points = {
            f"object/{field}": object_states[field]["position"]
            for field in spec.tracked_object_fields
        }
        points.update(
            {
                f"tcp/{side}": state["tcp_pose"][:3]
                for side, state in adapter.get_agent_states().items()
            }
        )
        coverage = audit_camera_coverage(
            task.cameras.get_config()[primary_camera],
            points,
            width=media_spec.width,
            height=media_spec.height,
            edge_margin_px=int(media_config["global_camera_edge_margin_px"]),
        )
        checks = {
            "media_qa": bool(media_qa["passed"]),
            "global_camera_initial_coverage": bool(coverage["passed"]),
        }
        report = {
            "schema_version": "0.1.0",
            "framework_id": protocol["framework_id"],
            "protocol_sha256": protocol_digest(args.protocol_config),
            "task": args.task,
            "seed": args.seed,
            "camera_pose_overrides": camera_pose_overrides,
            "media_manifest": manifest,
            "media_qa": media_qa,
            "global_camera_coverage": coverage,
            "checks": checks,
            "ok": all(checks.values()),
        }
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
