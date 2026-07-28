#!/usr/bin/env python3
"""Replay a persisted FastWAM pool through RoboTwin Oracle labels and selection."""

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
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--candidate-actions", type=Path, required=True)
    parser.add_argument("--task", default="lift_pot")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.report.expanduser().resolve()

    sys.path.insert(0, str(args.cowam_root.expanduser().resolve()))
    from cowam.coordination import (
        OracleCoordinationLabeler,
        PilotProgressEvaluator,
        load_pilot_coordination_specs,
    )
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.evaluation import build_candidate_outcomes, select_oracle_candidate
    from cowam.predictors import OraclePredictor
    from cowam.schemas import JointActionCandidate, to_jsonable

    observation_archive = np.load(args.observation.expanduser().resolve(), allow_pickle=False)
    reference_state = np.asarray(observation_archive["state"], dtype=np.float64)
    instruction = str(observation_archive["instruction"].item())
    candidate_archive = np.load(args.candidate_actions.expanduser().resolve(), allow_pickle=False)
    action_pools = np.asarray(candidate_archive["actions"], dtype=np.float32)
    seeds = np.asarray(candidate_archive["seeds"], dtype=np.int64)
    if action_pools.ndim != 3 or action_pools.shape[2] != 14:
        raise ValueError(f"Expected candidate actions [K,T,14], got {action_pools.shape}")
    if seeds.shape != (action_pools.shape[0],):
        raise ValueError("Candidate seed count does not match candidate actions")

    specs = load_pilot_coordination_specs(args.coordination_config)
    spec = specs[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=instruction,
    )
    try:
        progress = PilotProgressEvaluator.from_task(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        observation = adapter.observe()
        initial_state = np.asarray(observation.state, dtype=np.float64)
        state_max_abs = float(np.max(np.abs(initial_state - reference_state)))
        candidates = tuple(
            JointActionCandidate.from_sequence(
                candidate_id=f"fastwam-seed-{int(seed)}",
                actions=actions,
                generation_seed=int(seed),
                metadata={"proposer": "fastwam", "candidate_index": index},
            )
            for index, (seed, actions) in enumerate(zip(seeds, action_pools, strict=True))
        )
        labeler = OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=adapter.get_task_progress(),
            initial_agent_states=adapter.get_agent_states(),
        )
        futures = OraclePredictor(adapter).predict_batch(observation, candidates)
        labels = tuple(labeler.label(future) for future in futures)
        baseline_candidate_id = candidates[0].candidate_id
        oracle_candidate_id = select_oracle_candidate(labels)
        outcomes = build_candidate_outcomes(
            task=args.task,
            episode_id=observation.episode_id,
            candidates=candidates,
            labels=labels,
            baseline_candidate_id=baseline_candidate_id,
            oracle_candidate_id=oracle_candidate_id,
        )
        restored_state = np.asarray(adapter.observe().state, dtype=np.float64)
        restore_max_abs = float(np.max(np.abs(restored_state - initial_state)))
        report = {
            "schema_version": "0.1.0",
            "task": args.task,
            "seed": args.seed,
            "candidate_shape": list(action_pools.shape),
            "initial_state_max_abs_vs_export": state_max_abs,
            "restore_state_max_abs": restore_max_abs,
            "baseline_candidate_id": baseline_candidate_id,
            "oracle_candidate_id": oracle_candidate_id,
            "labels": [to_jsonable(label) for label in labels],
            "outcomes": [to_jsonable(outcome) for outcome in outcomes],
            "future_summaries": {
                future.candidate_id: {
                    "frame_count": len(future.frames),
                    "terminal_progress": future.frames[-1].progress,
                    "terminal_contact_count": len(future.frames[-1].contacts),
                }
                for future in futures
            },
        }
        report["ok"] = bool(
            state_max_abs <= 1e-6
            and restore_max_abs <= 1e-6
            and len(labels) == len(candidates)
            and {label.candidate_id for label in labels}
            == {candidate.candidate_id for candidate in candidates}
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
