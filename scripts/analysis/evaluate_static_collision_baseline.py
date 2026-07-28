#!/usr/bin/env python3
"""Evaluate E2 with RoboTwin FCL geometry and no future simulator rollout."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _set_object_poses(task: Any, states: dict[str, Any]) -> int:
    import sapien

    updated = 0
    for payload in states.values():
        field = payload.get("semantic_field")
        if not field or not hasattr(task, field):
            continue
        tracked = getattr(task, field)
        actor = getattr(tracked, "actor", tracked)
        actor.set_pose(
            sapien.Pose(
                np.asarray(payload["position"], dtype=np.float64),
                np.asarray(payload["quaternion_wxyz"], dtype=np.float64),
            )
        )
        updated += 1
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for name in ("dataset_dir", "robotwin_root", "cowam_root", "report", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    sys.path.insert(0, str(args.cowam_root))

    from cowam.baselines import RoboTwinStaticCollisionChecker
    from cowam.environments import load_robotwin_task

    groups = _jsonl(args.dataset_dir / "groups.jsonl")
    samples = _jsonl(args.dataset_dir / "samples.jsonl")
    samples_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        samples_by_group[sample["group_id"]].append(sample)
    for group_samples in samples_by_group.values():
        group_samples.sort(key=lambda sample: int(sample["candidate_index"]))

    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    active_key: tuple[str, int] | None = None
    task = None
    checker = None
    try:
        for group_index, group in enumerate(groups):
            key = (str(group["task"]), int(group["seed"]))
            if key != active_key:
                if task is not None:
                    task.close_env(clear_cache=True)
                task = load_robotwin_task(
                    args.robotwin_root,
                    key[0],
                    task_config="demo_clean",
                    seed=key[1],
                    planner="mplib_screw",
                )
                checker = RoboTwinStaticCollisionChecker(task)
                active_key = key
            assert checker is not None and task is not None
            decision_state = json.loads(
                (Path(group["source_dir"]) / "decision_state.json").read_text(
                    encoding="utf-8"
                )
            )
            object_pose_count = _set_object_poses(task, decision_state["object_states"])
            checker.set_current_state(np.asarray(decision_state["state"], dtype=np.float64))
            with np.load(args.dataset_dir / group["array_path"], allow_pickle=False) as data:
                actions = np.asarray(data["actions"], dtype=np.float64)
                action_mask = np.asarray(data["action_mask"], dtype=bool)
                labels = np.asarray(data["labels"], dtype=bool)
                candidate_ids = [str(value) for value in data["candidate_ids"]]
            results = [
                checker.evaluate(candidate_id, candidate_actions, candidate_mask)
                for candidate_id, candidate_actions, candidate_mask in zip(
                    candidate_ids, actions, action_mask, strict=True
                )
            ]
            selected_index = next(
                (index for index, result in enumerate(results) if result.collision_free),
                0,
            )
            group_samples = samples_by_group[group["group_id"]]
            row = {
                "group_id": group["group_id"],
                "task": group["task"],
                "seed": group["seed"],
                "primary_split": group["primary_split"],
                "object_pose_count": object_pose_count,
                "selected_index": selected_index,
                "selected_candidate_id": candidate_ids[selected_index],
                "selected_coordination_failure": bool(not labels[selected_index, 0]),
                "selected_task_success": bool(labels[selected_index, 7]),
                "policy_top1_coordination_failure": bool(not labels[0, 0]),
                "policy_top1_task_success": bool(labels[0, 7]),
                "candidate_results": [result.to_dict() for result in results],
                "oracle_collision_free": labels[:, 1].tolist(),
                "ivji": [bool(sample["ivji"]) for sample in group_samples],
            }
            rows.append(row)
            print(
                f"[{group_index + 1}/{len(groups)}] {group['group_id']} "
                f"selected={selected_index} rejected="
                f"{sum(not result.collision_free for result in results)}",
                flush=True,
            )
    finally:
        if task is not None:
            task.close_env(clear_cache=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "static_collision_rows.jsonl"
    rows_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    candidate_results = [result for row in rows for result in row["candidate_results"]]
    rejected = [result for result in candidate_results if not result["collision_free"]]
    static_selected_failures = sum(row["selected_coordination_failure"] for row in rows)
    policy_failures = sum(row["policy_top1_coordination_failure"] for row in rows)
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "E2-static-collision-filter",
        "dataset": str(args.dataset_dir),
        "protocol": (
            "RoboTwin FCL robot and fixed-environment geometry along absolute 14-D "
            "joint-action trajectories; manipulated objects are excluded and no physics step, "
            "future contact, object motion, or task outcome is read"
        ),
        "gripper_geometry": "frozen at current scene qpos; six arm joints updated per side",
        "group_count": len(rows),
        "candidate_count": len(candidate_results),
        "rejected_candidate_count": len(rejected),
        "static_selected_coordination_failure_count": static_selected_failures,
        "policy_top1_coordination_failure_count": policy_failures,
        "static_selected_coordination_failure_rate": static_selected_failures / len(rows),
        "policy_top1_coordination_failure_rate": policy_failures / len(rows),
        "rescue_count": sum(
            row["policy_top1_coordination_failure"]
            and not row["selected_coordination_failure"]
            for row in rows
        ),
        "harm_count": sum(
            not row["policy_top1_coordination_failure"]
            and row["selected_coordination_failure"]
            for row in rows
        ),
        "ivji_rejected_count": sum(
            ivji and not result["collision_free"]
            for row in rows
            for ivji, result in zip(row["ivji"], row["candidate_results"], strict=True)
        ),
        "runtime_seconds": time.perf_counter() - start,
        "details": str(rows_path),
    }
    report["ok"] = bool(len(rows) == len(groups) and len(candidate_results) == len(samples))
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
