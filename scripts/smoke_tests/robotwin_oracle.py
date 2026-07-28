#!/usr/bin/env python3
"""Run real SAPIEN branches through the CoWAM Oracle predictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--task", default="lift_pot")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--joint-delta", type=float, default=0.05)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report_path = args.report.expanduser().resolve() if args.report else None

    sys.path.insert(0, str(args.cowam_root.resolve()))
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.predictors import OraclePredictor
    from cowam.schemas import JointActionCandidate

    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
    )
    try:
        adapter = RoboTwinAdapter(task, episode_id=f"{args.task}-seed-{args.seed}")
        initial = adapter.observe()
        base = np.asarray(initial.state, dtype=np.float32)
        left = base.copy()
        left[0] += args.joint_delta
        right = base.copy()
        right[7] -= args.joint_delta
        candidates = tuple(
            JointActionCandidate.from_sequence(candidate_id, [action])
            for candidate_id, action in (
                ("stay", base),
                ("left-perturb", left),
                ("right-perturb", right),
            )
        )

        futures = OraclePredictor(adapter).predict_batch(initial, candidates)
        restored = adapter.observe()
        terminal_states = [np.asarray(future.frames[-1].state) for future in futures]
        pairwise = {}
        for left_index in range(len(futures)):
            for right_index in range(left_index + 1, len(futures)):
                key = f"{futures[left_index].candidate_id}__{futures[right_index].candidate_id}"
                pairwise[key] = float(
                    np.mean(np.abs(terminal_states[left_index] - terminal_states[right_index]))
                )
        restore_error = float(
            np.max(np.abs(np.asarray(initial.state) - np.asarray(restored.state)))
        )
        report = {
            "schema_version": "0.1.0",
            "task": args.task,
            "seed": args.seed,
            "candidate_count": len(candidates),
            "action_dim": len(initial.state),
            "restore_state_max_abs": restore_error,
            "pairwise_terminal_state_mean_abs": pairwise,
            "frame_counts": {
                future.candidate_id: len(future.frames) for future in futures
            },
            "contact_counts": {
                future.candidate_id: len(future.frames[-1].contacts) for future in futures
            },
            "contact_pairs": {
                future.candidate_id: sorted(
                    {
                        f"{contact['body_a']}::{contact['body_b']}"
                        for contact in future.frames[-1].contacts
                    }
                )
                for future in futures
            },
            "object_counts": {
                future.candidate_id: len(future.frames[-1].object_states) for future in futures
            },
            "agent_names": {
                future.candidate_id: sorted(future.frames[-1].agent_states) for future in futures
            },
        }
        report["action_sensitive"] = bool(pairwise and max(pairwise.values()) > 1e-6)
        report["ok"] = bool(
            report["action_dim"] == 14
            and restore_error <= 1e-6
            and report["action_sensitive"]
            and all(count == 1 for count in report["frame_counts"].values())
        )
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
