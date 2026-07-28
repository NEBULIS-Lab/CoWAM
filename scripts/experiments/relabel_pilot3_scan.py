#!/usr/bin/env python3
"""Relabel persisted Pilot-3 Oracle futures without regenerating candidates."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_candidates(episode_dir: Path) -> tuple[tuple[Any, ...], set[str]]:
    from cowam.schemas import JointActionCandidate

    archive = np.load(episode_dir / "expanded_candidates.npz", allow_pickle=False)
    actions = np.asarray(archive["actions"], dtype=np.float32)
    candidate_ids = tuple(str(value) for value in archive["candidate_ids"])
    seeds = np.asarray(archive["generation_seeds"], dtype=np.int64)
    manifest = json.loads((episode_dir / "candidate_manifest.json").read_text())
    source_ids = manifest["component_source_ids"]
    candidates = tuple(
        JointActionCandidate.from_sequence(
            candidate_id,
            candidate_actions,
            generation_seed=int(seed) if seed >= 0 else None,
            metadata={"component_source_ids": source_ids[candidate_id]},
        )
        for candidate_id, candidate_actions, seed in zip(
            candidate_ids,
            actions,
            seeds,
            strict=True,
        )
    )
    return candidates, set(manifest["base_candidate_ids"])


def _load_futures(episode_dir: Path) -> tuple[Any, ...]:
    from cowam.schemas import FutureFrame, FutureSource, PredictedFuture

    payload = json.loads((episode_dir / "futures.json").read_text(encoding="utf-8"))
    return tuple(
        PredictedFuture(
            candidate_id=str(future["candidate_id"]),
            source=FutureSource(future["source"]),
            frames=tuple(
                FutureFrame(
                    step=int(frame["step"]),
                    state=tuple(float(value) for value in frame["state"]),
                    agent_states=frame["agent_states"],
                    object_states=frame["object_states"],
                    contacts=tuple(frame["contacts"]),
                    progress=(
                        float(frame["progress"]) if frame["progress"] is not None else None
                    ),
                )
                for frame in future["frames"]
            ),
            uncertainty=float(future["uncertainty"]),
            metadata=future["metadata"],
        )
        for future in payload
    )


def _relabel_episode(
    *,
    args: argparse.Namespace,
    task_name: str,
    seed: int,
    spec: Any,
) -> tuple[dict[str, Any], tuple[Any, ...], tuple[Any, ...]]:
    from cowam.coordination import OracleCoordinationLabeler, PilotProgressEvaluator
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.evaluation.ivji import build_candidate_outcomes
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.schemas import to_jsonable

    source_episode = args.input_dir / "episodes" / task_name / f"seed-{seed}"
    output_episode = args.output_dir / "episodes" / task_name / f"seed-{seed}"
    observation_archive = np.load(source_episode / "observation.npz", allow_pickle=False)
    instruction = str(observation_archive["instruction"].item())
    candidates, base_ids = _load_candidates(source_episode)
    futures = _load_futures(source_episode)
    if {candidate.candidate_id for candidate in candidates} != {
        future.candidate_id for future in futures
    }:
        raise ValueError(f"Candidate/future ID mismatch for {task_name}/seed-{seed}")

    task = load_robotwin_task(
        args.robotwin_root,
        task_name,
        task_config=args.task_config,
        seed=seed,
        planner=args.planner,
        instruction=instruction,
    )
    try:
        progress = PilotProgressEvaluator.from_task(task_name, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{task_name}-seed-{seed}",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        labeler = OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=adapter.get_task_progress(),
            initial_agent_states=adapter.get_agent_states(),
        )
        labels = tuple(labeler.label(future) for future in futures)
        label_by_id = {label.candidate_id: label for label in labels}
        base_candidates = tuple(
            candidate for candidate in candidates if candidate.candidate_id in base_ids
        )
        base_labels = tuple(label_by_id[candidate.candidate_id] for candidate in base_candidates)
        baseline_candidate_id = base_candidates[0].candidate_id
        oracle_candidate_id = select_oracle_candidate(base_labels)
        expanded_outcomes = build_candidate_outcomes(
            task=task_name,
            episode_id=f"{task_name}-seed-{seed}",
            candidates=candidates,
            labels=labels,
            baseline_candidate_id=baseline_candidate_id,
            oracle_candidate_id=oracle_candidate_id,
        )
        natural_outcomes = tuple(
            outcome for outcome in expanded_outcomes if outcome.candidate_id in base_ids
        )
        recombined_outcomes = tuple(
            outcome for outcome in expanded_outcomes if outcome.candidate_id not in base_ids
        )
        _write_json(output_episode / "labels.json", [to_jsonable(label) for label in labels])
        _write_json(
            output_episode / "outcomes.json",
            {
                "natural": [to_jsonable(outcome) for outcome in natural_outcomes],
                "recombined": [to_jsonable(outcome) for outcome in recombined_outcomes],
                "expanded": [to_jsonable(outcome) for outcome in expanded_outcomes],
            },
        )
        summary = {
            "schema_version": "0.1.0",
            "labeler_version": labels[0].metadata["labeler_version"],
            "task": task_name,
            "seed": seed,
            "source_episode_dir": str(source_episode),
            "candidate_count": len(natural_outcomes),
            "expanded_candidate_count": len(expanded_outcomes),
            "baseline_candidate_id": baseline_candidate_id,
            "oracle_candidate_id": oracle_candidate_id,
            "natural": summarize_outcomes(natural_outcomes),
            "recombined": summarize_outcomes(recombined_outcomes),
            "ok": len(natural_outcomes) == len(base_ids) and bool(labels),
        }
        _write_json(output_episode / "summary.json", summary)
        return summary, natural_outcomes, recombined_outcomes
    finally:
        task.close_env(clear_cache=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    args = parser.parse_args()

    for name in ("robotwin_root", "cowam_root", "coordination_config", "input_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.output_dir = args.output_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    sys.path.insert(0, str(args.cowam_root))

    from cowam.coordination import load_pilot_coordination_specs
    from cowam.evaluation.gates import evaluate_gates
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.schemas import to_jsonable

    source_report = json.loads((args.input_dir.parent / "metrics.json").read_text())
    tasks = tuple(str(task) for task in source_report["tasks"])
    seeds = tuple(int(seed) for seed in source_report["seeds"])
    specs = load_pilot_coordination_specs(args.coordination_config)
    start = time.perf_counter()
    summaries = []
    natural_outcomes = []
    recombined_outcomes = []
    for task_name in tasks:
        for seed in seeds:
            summary, natural, recombined = _relabel_episode(
                args=args,
                task_name=task_name,
                seed=seed,
                spec=specs[task_name],
            )
            summaries.append(summary)
            natural_outcomes.extend(natural)
            recombined_outcomes.extend(recombined)
            print(
                f"relabel: {task_name}/seed-{seed} "
                f"valid={summary['natural']['jointly_valid_count']}/{len(natural)} "
                f"ivji={summary['natural']['ivji_count']}",
                flush=True,
            )

    report = {
        "schema_version": "0.1.0",
        "experiment_id": "E0-relabel",
        "source_artifact_dir": str(args.input_dir),
        "tasks": list(tasks),
        "seeds": list(seeds),
        "labeler_version": "0.2.0",
        "relabel_seconds": time.perf_counter() - start,
        "natural_pool_summary": summarize_outcomes(natural_outcomes),
        "recombined_pool_summary": summarize_outcomes(recombined_outcomes),
        "natural_gate_report": to_jsonable(evaluate_gates(natural_outcomes)),
        "episode_summaries": summaries,
    }
    report["ok"] = all(summary["ok"] for summary in summaries)
    _write_json(args.report, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
