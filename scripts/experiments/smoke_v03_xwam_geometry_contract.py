#!/usr/bin/env python3
"""Smoke the native-EE, CLIK-proxy, and static-geometry X-WAM contracts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.baselines import (  # noqa: E402
    RoboTwinStaticCollisionChecker,
    RoboTwinXWAMGeometryConverter,
)
from cowam.coordination.expanded import (  # noqa: E402
    ExpandedProgressEvaluator,
    load_expanded_coordination_specs,
)
from cowam.environments import (  # noqa: E402
    RoboTwinAdapter,
    RoboTwinEEAdapter,
    load_robotwin_task,
)
from cowam.proposers.xwam import (  # noqa: E402
    XWAMSourceCandidate,
    array_sha256,
    extract_xwam_observation,
    official_xwam_seed,
)
from cowam.protocol import load_protocol, protocol_digest  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", default="pick_dual_bottles")
    parser.add_argument("--seed", type=int, default=120003)
    parser.add_argument("--planner", default="mplib_RRT")
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in ("protocol_config", "coordination_config", "robotwin_root", "report"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.horizon <= 0:
        raise ValueError("horizon must be positive")

    protocol = load_protocol(args.protocol_config)
    spec = load_expanded_coordination_specs(args.coordination_config)[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config="demo_clean",
        seed=args.seed,
        planner=args.planner,
        instruction=protocol["instructions"][args.task],
        camera_type="Large_D435",
    )
    try:
        progress = ExpandedProgressEvaluator.from_task(args.task, task)
        common = {
            "episode_id": f"{args.task}-seed-{args.seed}-xwam-contract",
            "tracked_object_fields": spec.tracked_object_fields,
            "progress_evaluator": progress,
        }
        qpos_adapter = RoboTwinAdapter(task, **common)
        ee_adapter = RoboTwinEEAdapter(task, **common)
        initial = qpos_adapter.observe()
        initial_state = np.asarray(initial.state, dtype=np.float64)
        initial_head = np.asarray(initial.sensors["head_camera"]["rgb"]).copy()
        initial_snapshot = qpos_adapter.snapshot()

        xwam_observation = extract_xwam_observation(
            task.get_obs(),
            protocol["instructions"][args.task],
        )
        relative = np.zeros((args.horizon, 14), dtype=np.float32)
        source = XWAMSourceCandidate.from_output(
            sample_index=0,
            generation_seed=official_xwam_seed(0, 0, int(initial.step)),
            initial_proprio=xwam_observation.proprio,
            relative_actions=relative,
        )
        conversion = RoboTwinXWAMGeometryConverter(task).convert(source)

        static_result = None
        if conversion.qpos_candidate is not None:
            checker = RoboTwinStaticCollisionChecker(task)
            checker.set_current_state(initial_state)
            static_result = checker.evaluate(
                conversion.qpos_candidate.candidate_id,
                np.asarray(conversion.qpos_candidate.actions, dtype=np.float64),
            )

        selected_execution = np.asarray(
            source.execution_candidate.actions,
            dtype=np.float64,
        )
        selected_execution_sha256 = array_sha256(selected_execution)
        native_observation = ee_adapter.step(selected_execution[0])
        native_step_advanced = native_observation.step == initial.step + 1
        qpos_adapter.restore(initial_snapshot)
        restored = qpos_adapter.observe()
        restore_error = float(
            np.max(np.abs(np.asarray(restored.state, dtype=np.float64) - initial_state))
        )
        camera_restored = bool(
            np.array_equal(restored.sensors["head_camera"]["rgb"], initial_head)
        )

        checks = {
            "three_view_input": xwam_observation.video.shape[0] == 3,
            "proprio_16d": xwam_observation.proprio.shape == (16,),
            "raw_relative_hash_present": bool(source.relative_action_sha256),
            "absolute_execution_hash_present": bool(source.absolute_ee_sha256),
            "selected_equals_executed_hash": selected_execution_sha256
            == source.absolute_ee_sha256,
            "clik_proxy_valid": conversion.valid,
            "clik_proxy_hash_present": bool(conversion.qpos_proxy_sha256),
            "static_geometry_checked": static_result is not None
            and static_result.checked_steps == args.horizon,
            "native_ee_step_advanced": native_step_advanced,
            "snapshot_state_restored": restore_error
            <= float(protocol["runtime"]["state_tolerance"]),
            "snapshot_camera_restored": camera_restored,
        }
        report = {
            "schema_version": "0.1.0",
            "framework_id": protocol["framework_id"],
            "protocol_sha256": protocol_digest(args.protocol_config),
            "task": args.task,
            "seed": args.seed,
            "horizon": args.horizon,
            "view_order": list(xwam_observation.view_order),
            "input_video_shape": list(xwam_observation.video.shape),
            "relative_action_sha256": source.relative_action_sha256,
            "absolute_ee_sha256": source.absolute_ee_sha256,
            "selected_execution_sha256": selected_execution_sha256,
            "geometry_conversion": conversion.to_dict(),
            "static_collision": static_result.to_dict() if static_result else None,
            "restore_state_max_abs": restore_error,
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
