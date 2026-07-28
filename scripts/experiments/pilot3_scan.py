#!/usr/bin/env python3
"""Run resumable Pilot-3 fixed-pool Oracle scans with strict IVJI evidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np


def _csv_values(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one comma-separated value")
    return values


def _seed_values(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in _csv_values(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers") from error


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _outcome_from_mapping(payload: dict[str, Any]) -> Any:
    from cowam.evaluation.gates import CandidateOutcome
    from cowam.schemas import CoordinationFailure

    return CandidateOutcome(
        task=str(payload["task"]),
        episode_id=str(payload["episode_id"]),
        candidate_id=str(payload["candidate_id"]),
        individual_validity={
            str(agent): bool(valid) for agent, valid in payload["individual_validity"].items()
        },
        jointly_valid=bool(payload["jointly_valid"]),
        task_success=bool(payload["task_success"]),
        failure_modes=tuple(CoordinationFailure(value) for value in payload["failure_modes"]),
        baseline_selected=bool(payload["baseline_selected"]),
        oracle_selected=bool(payload["oracle_selected"]),
    )


def _save_observation(path: Path, observation: Any) -> None:
    cameras = {
        f"{name}_rgb": np.asarray(payload["rgb"])
        for name, payload in observation.sensors.items()
        if isinstance(payload, dict) and "rgb" in payload
    }
    _write_npz(
        path,
        state=np.asarray(observation.state, dtype=np.float32),
        instruction=np.asarray(observation.instruction),
        **cameras,
    )


def _save_candidates(path: Path, candidates: tuple[Any, ...]) -> None:
    _write_npz(
        path,
        actions=np.asarray([candidate.actions for candidate in candidates], dtype=np.float32),
        candidate_ids=np.asarray([candidate.candidate_id for candidate in candidates]),
        generation_seeds=np.asarray(
            [candidate.generation_seed if candidate.generation_seed is not None else -1
             for candidate in candidates],
            dtype=np.int64,
        ),
    )


def _model_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sim_cfg_path": str(args.fastwam_root / "configs" / "sim_robotwin.yaml"),
        "sim_task": "robotwin_uncond_3cam_384_1e-4",
        "ckpt_setting": str(args.checkpoint),
        "device": args.device,
        "mixed_precision": "bf16",
        "dataset_stats_path": str(args.dataset_stats),
        "action_horizon": args.action_horizon,
        "replan_steps": args.action_horizon,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.base_candidate_seed,
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "rand_device": "cpu",
        "tiled": False,
        "timing_enabled": True,
    }


def _episode_paths(output_dir: Path, task_name: str, seed: int) -> dict[str, Path]:
    root = output_dir / "episodes" / task_name / f"seed-{seed}"
    return {
        "root": root,
        "summary": root / "summary.json",
        "outcomes": root / "outcomes.json",
        "error": root / "error.json",
    }


def _run_episode(
    *,
    args: argparse.Namespace,
    policy: Any,
    task_name: str,
    seed: int,
    episode_index: int,
    spec: Any,
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    from cowam.coordination import PilotProgressEvaluator
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.evaluation.candidate_pool import evaluate_candidate_pool
    from cowam.evaluation.ivji import component_source_ids
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.proposers import FastWAMProposer, propose_candidate_pool
    from cowam.schemas import to_jsonable

    paths = _episode_paths(args.output_dir, task_name, seed)
    task = load_robotwin_task(
        args.robotwin_root,
        task_name,
        task_config=args.task_config,
        seed=seed,
        planner=args.planner,
        instruction=args.instruction_template.format(task=task_name),
    )
    try:
        progress = PilotProgressEvaluator.from_task(task_name, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{task_name}-seed-{seed}",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        observation = adapter.observe()
        initial_state = np.asarray(observation.state, dtype=np.float64)
        initial_progress = adapter.get_task_progress()
        _save_observation(paths["root"] / "observation.npz", observation)

        proposer_seed = (
            args.base_candidate_seed + episode_index * args.proposal_draw_count
        )
        infer_start = time.perf_counter()
        proposal = propose_candidate_pool(
            FastWAMProposer(policy, base_seed=proposer_seed),
            observation,
            count=args.candidate_count,
            draw_count=args.proposal_draw_count,
            strategy=args.candidate_selection,
            event_weight=args.diversity_event_weight,
            gripper_open_threshold=args.gripper_open_threshold,
        )
        base_candidates = proposal.selected_candidates
        inference_seconds = time.perf_counter() - infer_start
        rollout_start = time.perf_counter()
        evaluation = evaluate_candidate_pool(
            task=task_name,
            observation=observation,
            environment=adapter,
            spec=spec,
            base_candidates=base_candidates,
        )
        rollout_seconds = time.perf_counter() - rollout_start
        expanded_candidates = evaluation.expanded_candidates
        _save_candidates(paths["root"] / "proposal_candidates.npz", proposal.draw_candidates)
        _save_candidates(paths["root"] / "base_candidates.npz", base_candidates)
        _save_candidates(paths["root"] / "expanded_candidates.npz", expanded_candidates)
        _write_json(
            paths["root"] / "candidate_manifest.json",
            {
                "proposal": proposal.manifest(),
                "base_candidate_ids": [candidate.candidate_id for candidate in base_candidates],
                "expanded_candidate_ids": [
                    candidate.candidate_id for candidate in expanded_candidates
                ],
                "component_source_ids": {
                    candidate.candidate_id: component_source_ids(candidate)
                    for candidate in expanded_candidates
                },
            },
        )

        futures = evaluation.futures
        labels = evaluation.labels
        baseline_candidate_id = evaluation.baseline_candidate_id
        oracle_candidate_id = evaluation.oracle_candidate_id
        expanded_outcomes = evaluation.expanded_outcomes
        natural_outcomes = evaluation.natural_outcomes
        recombined_outcomes = evaluation.recombined_outcomes
        restored_state = np.asarray(adapter.observe().state, dtype=np.float64)
        restore_max_abs = float(np.max(np.abs(restored_state - initial_state)))

        pairwise_mean_abs = []
        base_actions = [np.asarray(candidate.actions) for candidate in base_candidates]
        for left in range(len(base_actions)):
            for right in range(left + 1, len(base_actions)):
                pairwise_mean_abs.append(
                    float(np.mean(np.abs(base_actions[left] - base_actions[right])))
                )

        outcomes_payload = {
            "natural": [to_jsonable(outcome) for outcome in natural_outcomes],
            "recombined": [to_jsonable(outcome) for outcome in recombined_outcomes],
            "expanded": [to_jsonable(outcome) for outcome in expanded_outcomes],
        }
        _write_json(paths["outcomes"], outcomes_payload)
        _write_json(paths["root"] / "labels.json", [to_jsonable(label) for label in labels])
        if args.persist_futures:
            _write_json(
                paths["root"] / "futures.json",
                [to_jsonable(future) for future in futures],
            )

        summary = {
            "schema_version": "0.1.0",
            "task": task_name,
            "seed": seed,
            "episode_id": observation.episode_id,
            "candidate_count": len(base_candidates),
            "proposal_draw_count": len(proposal.draw_candidates),
            "candidate_selection": args.candidate_selection,
            "expanded_candidate_count": len(expanded_candidates),
            "action_horizon": base_candidates[0].horizon,
            "candidate_seeds": [candidate.generation_seed for candidate in base_candidates],
            "pairwise_mean_abs": pairwise_mean_abs,
            "baseline_candidate_id": baseline_candidate_id,
            "oracle_candidate_id": oracle_candidate_id,
            "initial_progress": initial_progress,
            "restore_state_max_abs": restore_max_abs,
            "inference_seconds": inference_seconds,
            "oracle_rollout_seconds": rollout_seconds,
            "natural": summarize_outcomes(natural_outcomes),
            "recombined": summarize_outcomes(recombined_outcomes),
            "ok": bool(
                restore_max_abs <= 1e-6
                and len(natural_outcomes) == args.candidate_count
                and len(expanded_outcomes) == args.candidate_count**2
                and pairwise_mean_abs
                and min(pairwise_mean_abs) > 0.0
            ),
        }
        _write_json(paths["summary"], summary)
        return summary, natural_outcomes
    finally:
        task.close_env(clear_cache=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=_csv_values,
        default=("handover_block", "lift_pot", "pick_dual_bottles"),
    )
    parser.add_argument("--seeds", type=_seed_values, default=(100000,))
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--instruction-template", default="CoWAM evaluation for {task}")
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--proposal-draw-count", type=int)
    parser.add_argument(
        "--candidate-selection",
        choices=("prefix", "diverse-fps"),
        default="prefix",
    )
    parser.add_argument("--diversity-event-weight", type=float, default=0.1)
    parser.add_argument("--gripper-open-threshold", type=float, default=0.8)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--persist-futures", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    args.fastwam_root = args.fastwam_root.expanduser().resolve()
    args.model_base_path = args.model_base_path.expanduser().resolve()
    args.robotwin_root = args.robotwin_root.expanduser().resolve()
    args.cowam_root = args.cowam_root.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.dataset_stats = args.dataset_stats.expanduser().resolve()
    args.coordination_config = args.coordination_config.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    if args.candidate_count < 2:
        parser.error("--candidate-count must be at least 2")
    if args.proposal_draw_count is None:
        args.proposal_draw_count = args.candidate_count
    if args.proposal_draw_count < args.candidate_count:
        parser.error("--proposal-draw-count must be at least --candidate-count")
    if not np.isfinite(args.diversity_event_weight) or args.diversity_event_weight < 0.0:
        parser.error("--diversity-event-weight must be non-negative")
    if not np.isfinite(args.gripper_open_threshold):
        parser.error("--gripper-open-threshold must be finite")
    if args.action_horizon <= 0 or args.num_inference_steps <= 0:
        parser.error("action horizon and inference steps must be positive")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.coordination import load_pilot_coordination_specs
    from cowam.evaluation.gates import evaluate_gates
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.schemas import to_jsonable

    specs = load_pilot_coordination_specs(args.coordination_config)
    unknown_tasks = set(args.tasks) - set(specs)
    if unknown_tasks:
        parser.error(f"Unknown Pilot-3 tasks: {sorted(unknown_tasks)}")
    requested = tuple((task, seed) for task in args.tasks for seed in args.seeds)

    load_start = time.perf_counter()
    policy = get_model(_model_args(args))
    model_load_seconds = time.perf_counter() - load_start
    args.output_dir.mkdir(parents=True, exist_ok=True)
    natural_outcomes = []
    episode_summaries = []
    failures = []

    for episode_index, (task_name, seed) in enumerate(requested):
        paths = _episode_paths(args.output_dir, task_name, seed)
        if args.resume and paths["summary"].is_file() and paths["outcomes"].is_file():
            summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
            payload = json.loads(paths["outcomes"].read_text(encoding="utf-8"))
            episode_summaries.append(summary)
            natural_outcomes.extend(_outcome_from_mapping(item) for item in payload["natural"])
            print(f"resume: {task_name}/seed-{seed}", flush=True)
            continue

        print(f"scan: {task_name}/seed-{seed}", flush=True)
        try:
            summary, episode_outcomes = _run_episode(
                args=args,
                policy=policy,
                task_name=task_name,
                seed=seed,
                episode_index=episode_index,
                spec=specs[task_name],
            )
            episode_summaries.append(summary)
            natural_outcomes.extend(episode_outcomes)
            print(
                f"done: {task_name}/seed-{seed} "
                f"valid={summary['natural']['jointly_valid_count']}/{args.candidate_count} "
                f"ivji={summary['natural']['ivji_count']}",
                flush=True,
            )
        except Exception as error:
            failure = {
                "task": task_name,
                "seed": seed,
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
            failures.append(failure)
            _write_json(paths["error"], failure)
            if not args.continue_on_error:
                raise

    gate_report = evaluate_gates(natural_outcomes) if natural_outcomes else None
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "E0",
        "tasks": list(args.tasks),
        "seeds": list(args.seeds),
        "candidate_count": args.candidate_count,
        "proposal_draw_count": args.proposal_draw_count,
        "candidate_selection": args.candidate_selection,
        "diversity_event_weight": args.diversity_event_weight,
        "gripper_open_threshold": args.gripper_open_threshold,
        "expanded_candidate_count_per_episode": args.candidate_count**2,
        "action_horizon": args.action_horizon,
        "num_inference_steps": args.num_inference_steps,
        "model_load_seconds": model_load_seconds,
        "requested_episode_count": len(requested),
        "completed_episode_count": len(episode_summaries),
        "failed_episode_count": len(failures),
        "complete": len(episode_summaries) == len(requested) and not failures,
        "natural_pool_summary": summarize_outcomes(natural_outcomes),
        "natural_gate_report": to_jsonable(gate_report) if gate_report is not None else None,
        "episode_summaries": episode_summaries,
        "failures": failures,
    }
    report["ok"] = bool(report["complete"] and all(item["ok"] for item in episode_summaries))
    _write_json(args.report, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
