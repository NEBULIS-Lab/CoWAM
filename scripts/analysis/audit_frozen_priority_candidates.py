#!/usr/bin/env python3
"""Audit controlled priority quartets on persisted natural policy states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from cowam.evaluation.priority_audit import compare_priority_candidates
from cowam.proposers import compose_timing_quartet
from cowam.schemas import JointActionCandidate


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_candidates(path: Path, candidates: tuple[JointActionCandidate, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            actions=np.asarray([candidate.actions for candidate in candidates], dtype=np.float32),
            candidate_ids=np.asarray([candidate.candidate_id for candidate in candidates]),
            generation_seeds=np.asarray(
                [
                    candidate.generation_seed
                    if candidate.generation_seed is not None
                    else -1
                    for candidate in candidates
                ],
                dtype=np.int64,
            ),
        )
    temporary.replace(path)


def _load_source_pool(replan_dir: Path) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    with np.load(replan_dir / "natural_candidates.npz", allow_pickle=False) as archive:
        actions = np.asarray(archive["actions"], dtype=np.float32)
        candidate_ids = [str(value) for value in archive["candidate_ids"].tolist()]
        generation_seeds = np.asarray(archive["generation_seeds"], dtype=np.int64)
    with np.load(replan_dir / "observation.npz", allow_pickle=False) as archive:
        state = np.asarray(archive["state"], dtype=np.float32)
    if actions.shape[0] != 4 or len(candidate_ids) != 4 or generation_seeds.shape != (4,):
        raise ValueError(f"Expected persisted natural K=4 pool in {replan_dir}")
    return actions, candidate_ids, generation_seeds, state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--delay-steps", type=int, default=8)
    parser.add_argument("--event-weight", type=float, default=0.1)
    parser.add_argument("--gripper-open-threshold", type=float, default=0.8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source_runs = [path.expanduser().resolve() for path in args.source_runs]
    output_dir = args.output_dir.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    if args.delay_steps <= 0:
        parser.error("delay steps must be positive")

    states = []
    for source_run in source_runs:
        if not source_run.is_dir():
            parser.error(f"source run does not exist: {source_run}")
        meta = json.loads((source_run / "meta.json").read_text(encoding="utf-8"))
        source_run_id = str(meta["run_id"])
        replan_dirs = sorted((source_run / "artifacts" / "replans").glob("replan-*"))
        for replan_dir in replan_dirs:
            natural_actions, candidate_ids, generation_seeds, state = _load_source_pool(
                replan_dir
            )
            source = JointActionCandidate.from_sequence(
                candidate_id=candidate_ids[0],
                actions=natural_actions[0],
                generation_seed=int(generation_seeds[0]),
                metadata={"proposer": "fastwam", "source_run_id": source_run_id},
            )
            quartet = compose_timing_quartet(
                source,
                initial_state=tuple(float(value) for value in state),
                delay_steps=args.delay_steps,
            )
            priority_actions = np.asarray(
                [candidate.actions for candidate in quartet.candidates],
                dtype=np.float32,
            )
            comparison = compare_priority_candidates(
                natural_actions,
                priority_actions,
                initial_state=tuple(float(value) for value in state),
                event_weight=args.event_weight,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            replan_index = int(replan_dir.name.removeprefix("replan-"))
            state_id = f"{source_run_id}/replan-{replan_index:03d}"
            state_output = output_dir / "states" / source_run_id / replan_dir.name
            _write_candidates(state_output / "priority_candidates.npz", quartet.candidates)
            state_summary = {
                "schema_version": "0.1.0",
                "state_id": state_id,
                "source_run": str(source_run),
                "source_run_id": source_run_id,
                "replan_index": replan_index,
                "policy_step": replan_index * 24,
                "delay_steps": args.delay_steps,
                "manifest": quartet.manifest(),
                "comparison": comparison,
                "ok": bool(
                    comparison["baseline_actions_max_abs"] == 0.0
                    and comparison["all_control_variants_distinct"]
                ),
            }
            _write_json(state_output / "summary.json", state_summary)
            states.append(state_summary)

    relative_gains = [
        state["comparison"]["selection_distance"]["minimum_relative_gain"]
        for state in states
        if state["comparison"]["selection_distance"]["minimum_relative_gain"] is not None
    ]
    aggregate = {
        "state_count": len(states),
        "baseline_exact_count": sum(
            state["comparison"]["baseline_actions_max_abs"] == 0.0 for state in states
        ),
        "all_control_variants_distinct_count": sum(
            state["comparison"]["all_control_variants_distinct"] for state in states
        ),
        "event_gain_state_count": sum(
            state["comparison"]["event_gain"]["any_positive"] for state in states
        ),
        "mean_minimum_distance_relative_gain": (
            float(np.mean(relative_gains)) if relative_gains else None
        ),
        "median_minimum_distance_relative_gain": (
            float(np.median(relative_gains)) if relative_gains else None
        ),
    }
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "E0-frozen-controlled-priority-audit",
        "evidence_scope": "controlled_priority_candidate_distribution",
        "oracle_free": True,
        "simulator_free": True,
        "gate_a_eligible": False,
        "delay_steps": args.delay_steps,
        "source_runs": [str(path) for path in source_runs],
        "aggregate": aggregate,
        "states": states,
        "ok": bool(states and all(state["ok"] for state in states)),
    }
    _write_json(report_path, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
