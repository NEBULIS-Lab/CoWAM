#!/usr/bin/env python3
"""Replay a discovered natural opportunity with paired closed-loop selectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PILOT_INSTRUCTIONS = {
    "handover_block": (
        "Hand the red block from the left arm to the right arm, then place it on the blue target."
    ),
    "lift_pot": "Use both arms to lift the pot together.",
    "pick_dual_bottles": "Pick up both bottles, one with each arm.",
}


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
            [
                candidate.generation_seed if candidate.generation_seed is not None else -1
                for candidate in candidates
            ],
            dtype=np.int64,
        ),
    )


def _load_candidates(path: Path) -> tuple[Any, ...]:
    from cowam.schemas import JointActionCandidate

    with np.load(path, allow_pickle=False) as archive:
        actions = np.asarray(archive["actions"], dtype=np.float32)
        candidate_ids = tuple(str(value) for value in archive["candidate_ids"])
        generation_seeds = np.asarray(archive["generation_seeds"], dtype=np.int64)
    return tuple(
        JointActionCandidate.from_sequence(
            candidate_id,
            candidate_actions,
            generation_seed=int(seed) if seed >= 0 else None,
            metadata={"candidate_source": "frozen_discovery_artifact"},
        )
        for candidate_id, candidate_actions, seed in zip(
            candidate_ids,
            actions,
            generation_seeds,
            strict=True,
        )
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sim_cfg_path": str(args.fastwam_root / "configs" / "sim_robotwin.yaml"),
        "sim_task": "robotwin_uncond_3cam_384_1e-4",
        "ckpt_setting": str(args.checkpoint),
        "device": args.device,
        "mixed_precision": "bf16",
        "dataset_stats_path": str(args.dataset_stats),
        "action_horizon": args.action_horizon,
        "replan_steps": args.replan_steps,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.base_candidate_seed,
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "rand_device": "cpu",
        "tiled": False,
        "timing_enabled": True,
    }


def _compare_observations(observation: Any, expected_path: Path) -> dict[str, Any]:
    with np.load(expected_path) as expected:
        expected_state = np.asarray(expected["state"], dtype=np.float64)
        actual_state = np.asarray(observation.state, dtype=np.float64)
        camera_results = {}
        for name, payload in observation.sensors.items():
            key = f"{name}_rgb"
            if not isinstance(payload, dict) or "rgb" not in payload or key not in expected:
                continue
            actual_rgb = np.asarray(payload["rgb"])
            expected_rgb = np.asarray(expected[key])
            camera_results[name] = {
                "equal": bool(np.array_equal(actual_rgb, expected_rgb)),
                "max_abs": int(
                    np.max(
                        np.abs(actual_rgb.astype(np.int16) - expected_rgb.astype(np.int16))
                    )
                ),
            }
    return {
        "state_max_abs": float(np.max(np.abs(actual_state - expected_state))),
        "cameras": camera_results,
        "all_cameras_equal": bool(
            camera_results and all(result["equal"] for result in camera_results.values())
        ),
    }


def _compare_candidates(candidates: tuple[Any, ...], expected_path: Path) -> dict[str, Any]:
    with np.load(expected_path) as expected:
        expected_actions = np.asarray(expected["actions"], dtype=np.float32)
        expected_ids = [str(value) for value in expected["candidate_ids"].tolist()]
    actual_actions = np.asarray([candidate.actions for candidate in candidates], dtype=np.float32)
    actual_ids = [candidate.candidate_id for candidate in candidates]
    return {
        "candidate_source": "frozen_discovery_artifact",
        "archive_sha256": _sha256(expected_path),
        "candidate_ids_match": actual_ids == expected_ids,
        "actual_candidate_ids": actual_ids,
        "expected_candidate_ids": expected_ids,
        "actions_max_abs": float(np.max(np.abs(actual_actions - expected_actions))),
    }


def _run_branch(
    *,
    selector_name: str,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    policy: Any,
    spec: Any,
    initial_candidates: tuple[Any, ...],
    output_dir: Path,
) -> dict[str, Any]:
    from cowam.coordination import OracleCoordinationLabeler
    from cowam.evaluation import select_oracle_candidate
    from cowam.predictors import OraclePredictor
    from cowam.proposers import FastWAMProposer
    from cowam.schemas import to_jsonable

    if selector_name not in {"baseline", "oracle"}:
        raise ValueError(f"Unsupported selector: {selector_name}")
    start_step = int(task.take_action_cnt)
    official_limit = int(task.step_lim)
    effective_limit = official_limit
    if args.max_branch_steps is not None:
        effective_limit = min(official_limit, start_step + args.max_branch_steps)
    replans = []
    restore_errors = []
    interventions = 0
    branch_start = time.perf_counter()

    while task.take_action_cnt < effective_limit and not adapter.get_success():
        replan_index = len(replans)
        replan_root = output_dir / "replans" / f"replan-{replan_index:03d}"
        observation = adapter.observe()
        initial_state = np.asarray(observation.state, dtype=np.float64)
        initial_progress = adapter.get_task_progress()
        _save_observation(replan_root / "observation.npz", observation)

        inference_start = time.perf_counter()
        candidates = (
            initial_candidates
            if replan_index == 0
            else FastWAMProposer(policy, base_seed=args.base_candidate_seed).propose(
                observation,
                count=args.candidate_count,
            )
        )
        inference_seconds = time.perf_counter() - inference_start
        _save_candidates(replan_root / "candidates.npz", candidates)

        labeler = OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=initial_progress,
            initial_agent_states=adapter.get_agent_states(),
        )
        screening_start = time.perf_counter()
        futures = OraclePredictor(adapter).predict_batch(observation, candidates)
        labels = tuple(labeler.label(future) for future in futures)
        screening_seconds = time.perf_counter() - screening_start
        restored = np.asarray(adapter.observe().state, dtype=np.float64)
        screening_restore_max_abs = float(np.max(np.abs(restored - initial_state)))
        restore_errors.append(screening_restore_max_abs)
        if selector_name == "oracle":
            selected_id = select_oracle_candidate(labels)
        else:
            selected_id = candidates[0].candidate_id
        _write_json(
            replan_root / "labels.json",
            [to_jsonable(label) for label in labels],
        )
        _write_json(
            replan_root / "futures.json",
            [to_jsonable(future) for future in futures],
        )

        baseline_id = candidates[0].candidate_id
        interventions += selected_id != baseline_id
        selected = next(
            candidate for candidate in candidates if candidate.candidate_id == selected_id
        )
        execution = []
        for action_index, action in enumerate(selected.actions[: args.replan_steps]):
            next_observation = adapter.step(action)
            execution.append(
                {
                    "action_index": action_index,
                    "policy_step": next_observation.step,
                    "state": list(next_observation.state),
                    "progress": adapter.get_task_progress(),
                    "task_success": adapter.get_success(),
                }
            )
            if adapter.get_success() or task.take_action_cnt >= effective_limit:
                break

        summary = {
            "schema_version": "0.1.0",
            "selector": selector_name,
            "replan_index": replan_index,
            "policy_step_before": int(observation.step),
            "policy_step_after": int(task.take_action_cnt),
            "initial_progress": initial_progress,
            "progress_after": adapter.get_task_progress(),
            "task_success_after": adapter.get_success(),
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
            "baseline_candidate_id": baseline_id,
            "selected_candidate_id": selected_id,
            "selection_uses_screening": selector_name == "oracle",
            "screening_control": "oracle" if selector_name == "oracle" else "sham",
            "inference_seconds": inference_seconds,
            "screening_seconds": screening_seconds,
            "screening_restore_state_max_abs": screening_restore_max_abs,
            "executed_policy_steps": len(execution),
        }
        _write_json(replan_root / "execution.json", execution)
        _write_json(replan_root / "summary.json", summary)
        replans.append(summary)
        print(
            f"branch={selector_name} replan={replan_index} step={task.take_action_cnt} "
            f"selected={selected_id} success={adapter.get_success()}",
            flush=True,
        )

    return {
        "selector": selector_name,
        "start_step": start_step,
        "official_step_limit": official_limit,
        "effective_step_limit": effective_limit,
        "stop_reason": "task_success" if adapter.get_success() else "step_limit",
        "task_success": adapter.get_success(),
        "completion_step": int(task.take_action_cnt) if adapter.get_success() else None,
        "final_step": int(task.take_action_cnt),
        "final_progress": adapter.get_task_progress(),
        "screened_replan_count": sum(
            summary["screening_restore_state_max_abs"] is not None for summary in replans
        ),
        "replan_count": len(replans),
        "intervention_count": interventions,
        "max_screening_restore_state_abs": max(restore_errors, default=0.0),
        "wall_seconds": time.perf_counter() - branch_start,
        "replans": replans,
        "ok": bool(replans and max(restore_errors, default=0.0) <= args.state_tolerance),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--discovery-run", type=Path, required=True)
    parser.add_argument("--discovery-replan-index", type=int, required=True)
    parser.add_argument("--task", choices=tuple(PILOT_INSTRUCTIONS), required=True)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--instruction")
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=24)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--decision-step", type=int, required=True)
    parser.add_argument("--max-branch-steps", type=int)
    parser.add_argument("--state-tolerance", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    for name in (
        "fastwam_root",
        "model_base_path",
        "robotwin_root",
        "cowam_root",
        "checkpoint",
        "dataset_stats",
        "coordination_config",
        "discovery_run",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.candidate_count < 2:
        parser.error("--candidate-count must be at least 2")
    if not 0 < args.replan_steps <= args.action_horizon:
        parser.error("replan steps must satisfy 0 < replan <= action horizon")
    if args.decision_step <= 0 or args.decision_step % args.replan_steps:
        parser.error("decision step must be a positive multiple of replan steps")
    if args.max_branch_steps is not None and args.max_branch_steps <= 0:
        parser.error("max branch steps must be positive")
    if args.state_tolerance < 0.0:
        parser.error("state tolerance must be non-negative")

    instruction = args.instruction or PILOT_INSTRUCTIONS[args.task]
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.coordination import (
        OracleCoordinationLabeler,
        PilotProgressEvaluator,
        load_pilot_coordination_specs,
    )
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.evaluation import select_oracle_candidate
    from cowam.evaluation.opportunity_audit import summarize_selection_opportunity
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable

    discovery_root = (
        args.discovery_run
        / "artifacts"
        / "replans"
        / f"replan-{args.discovery_replan_index:03d}"
    )
    expected_observation_path = discovery_root / "observation.npz"
    expected_candidates_path = discovery_root / "natural_candidates.npz"
    expected_opportunity = json.loads(
        (discovery_root / "opportunity.json").read_text(encoding="utf-8")
    )
    for path in (expected_observation_path, expected_candidates_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not expected_opportunity.get("task_rescue_opportunity"):
        raise ValueError("Discovery pool is not a task-rescue opportunity")

    specs = load_pilot_coordination_specs(args.coordination_config)
    spec = specs[args.task]
    model_load_start = time.perf_counter()
    policy = get_model(_model_args(args))
    model_load_seconds = time.perf_counter() - model_load_start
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
            episode_id=f"{args.task}-seed-{args.seed}-paired-rescue",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        prefix = []
        prefix_replan_count = args.decision_step // args.replan_steps
        for replan_index in range(prefix_replan_count):
            if adapter.get_success():
                break
            observation = adapter.observe()
            source_replan_root = (
                args.discovery_run
                / "artifacts"
                / "replans"
                / f"replan-{replan_index:03d}"
            )
            source_observation_path = source_replan_root / "observation.npz"
            source_candidates_path = source_replan_root / "natural_candidates.npz"
            observation_comparison = _compare_observations(
                observation,
                source_observation_path,
            )
            candidates = _load_candidates(source_candidates_path)
            prefix_root = args.output_dir / "prefix" / f"replan-{replan_index:03d}"
            _save_observation(prefix_root / "observation.npz", observation)
            _save_candidates(prefix_root / "candidates.npz", candidates)
            screening_start = time.perf_counter()
            OraclePredictor(adapter).predict_batch(observation, candidates)
            screening_seconds = time.perf_counter() - screening_start
            restored = np.asarray(adapter.observe().state, dtype=np.float64)
            initial_state = np.asarray(observation.state, dtype=np.float64)
            screening_restore_error = float(
                np.max(np.abs(restored - initial_state))
            )
            remaining = args.decision_step - int(task.take_action_cnt)
            execute_count = min(args.replan_steps, remaining)
            for action in candidates[0].actions[:execute_count]:
                adapter.step(action)
            prefix.append(
                {
                    "replan_index": replan_index,
                    "policy_step_before": int(observation.step),
                    "policy_step_after": int(task.take_action_cnt),
                    "selected_candidate_id": candidates[0].candidate_id,
                    "candidate_archive_sha256": _sha256(source_candidates_path),
                    "observation_comparison": observation_comparison,
                    "screening_seconds": screening_seconds,
                    "screening_restore_state_max_abs": screening_restore_error,
                    "executed_policy_steps": execute_count,
                    "progress_after": adapter.get_task_progress(),
                }
            )
        if adapter.get_success() or task.take_action_cnt != args.decision_step:
            raise RuntimeError("Top-1 prefix did not reach the requested decision state")

        decision_observation = adapter.observe()
        observation_comparison = _compare_observations(
            decision_observation,
            expected_observation_path,
        )
        decision_candidates = _load_candidates(expected_candidates_path)
        candidate_comparison = _compare_candidates(
            decision_candidates,
            expected_candidates_path,
        )
        decision_snapshot = adapter.snapshot()
        labeler = OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=adapter.get_task_progress(),
            initial_agent_states=adapter.get_agent_states(),
        )
        decision_futures = OraclePredictor(adapter).predict_batch(
            decision_observation,
            decision_candidates,
        )
        decision_labels = tuple(labeler.label(future) for future in decision_futures)
        oracle_id = select_oracle_candidate(decision_labels)
        baseline_id = decision_candidates[0].candidate_id
        outcomes = [
            {
                "candidate_id": candidate.candidate_id,
                "jointly_valid": label.coordination_valid,
                "task_success": label.task_success,
                "baseline_selected": candidate.candidate_id == baseline_id,
                "oracle_selected": candidate.candidate_id == oracle_id,
            }
            for candidate, label in zip(decision_candidates, decision_labels, strict=True)
        ]
        replicated_opportunity = summarize_selection_opportunity(outcomes)
        decision_restored = np.asarray(adapter.observe().state, dtype=np.float64)
        decision_state = np.asarray(decision_observation.state, dtype=np.float64)
        screening_restore_error = float(np.max(np.abs(decision_restored - decision_state)))
        replication = {
            "prefix_replay_mode": "frozen_discovery_top1_actions",
            "prefix": prefix,
            "observation_comparison": observation_comparison,
            "candidate_comparison": candidate_comparison,
            "expected_opportunity": expected_opportunity,
            "replicated_opportunity": replicated_opportunity,
            "screening_restore_state_max_abs": screening_restore_error,
            "expected_oracle_candidate_id": expected_opportunity["oracle_candidate_id"],
            "replicated_oracle_candidate_id": oracle_id,
        }
        replication["prefix_exact"] = bool(
            len(prefix) == prefix_replan_count
            and all(
                item["observation_comparison"]["state_max_abs"]
                <= args.state_tolerance
                and item["observation_comparison"]["all_cameras_equal"]
                and item["screening_restore_state_max_abs"] <= args.state_tolerance
                for item in prefix
            )
        )
        replication["ok"] = bool(
            replication["prefix_exact"]
            and observation_comparison["state_max_abs"] <= args.state_tolerance
            and observation_comparison["all_cameras_equal"]
            and candidate_comparison["candidate_ids_match"]
            and candidate_comparison["actions_max_abs"] <= args.state_tolerance
            and screening_restore_error <= args.state_tolerance
            and replicated_opportunity["task_rescue_opportunity"]
            and oracle_id == expected_opportunity["oracle_candidate_id"]
        )
        _write_json(args.output_dir / "decision_replication.json", to_jsonable(replication))
        _write_json(
            args.output_dir / "decision_labels.json",
            [to_jsonable(label) for label in decision_labels],
        )
        _write_json(
            args.output_dir / "decision_futures.json",
            [to_jsonable(future) for future in decision_futures],
        )
        _save_observation(args.output_dir / "decision_observation.npz", decision_observation)
        _save_candidates(args.output_dir / "decision_candidates.npz", decision_candidates)
        if not replication["ok"]:
            report = {
                "schema_version": "0.1.0",
                "experiment_id": "E1-paired-rescue-replay",
                "task": args.task,
                "seed": args.seed,
                "model_load_seconds": model_load_seconds,
                "replication": replication,
                "ok": False,
                "stop_reason": "discovery_replication_failed",
            }
            _write_json(args.report, to_jsonable(report))
            return 1

        baseline = _run_branch(
            selector_name="baseline",
            args=args,
            adapter=adapter,
            task=task,
            policy=policy,
            spec=spec,
            initial_candidates=decision_candidates,
            output_dir=args.output_dir / "baseline",
        )
        adapter.restore(decision_snapshot)
        restored_between = np.asarray(adapter.observe().state, dtype=np.float64)
        between_branch_restore_error = float(
            np.max(np.abs(restored_between - decision_state))
        )
        oracle = _run_branch(
            selector_name="oracle",
            args=args,
            adapter=adapter,
            task=task,
            policy=policy,
            spec=spec,
            initial_candidates=decision_candidates,
            output_dir=args.output_dir / "oracle",
        )
        paired_rescue = bool(oracle["task_success"] and not baseline["task_success"])
        completion_step_gain = None
        if baseline["completion_step"] is not None and oracle["completion_step"] is not None:
            completion_step_gain = baseline["completion_step"] - oracle["completion_step"]
        report = {
            "schema_version": "0.1.0",
            "experiment_id": "E1-paired-rescue-replay",
            "task": args.task,
            "seed": args.seed,
            "instruction": instruction,
            "discovery_run": str(args.discovery_run),
            "discovery_replan_index": args.discovery_replan_index,
            "decision_step": args.decision_step,
            "candidate_count": args.candidate_count,
            "candidate_seeds": list(
                range(
                    args.base_candidate_seed,
                    args.base_candidate_seed + args.candidate_count,
                )
            ),
            "action_horizon": args.action_horizon,
            "replan_steps": args.replan_steps,
            "num_inference_steps": args.num_inference_steps,
            "model_load_seconds": model_load_seconds,
            "replication": replication,
            "between_branch_restore_state_max_abs": between_branch_restore_error,
            "baseline": baseline,
            "oracle": oracle,
            "paired_task_rescue": paired_rescue,
            "task_success_delta": int(oracle["task_success"])
            - int(baseline["task_success"]),
            "final_progress_gain": oracle["final_progress"] - baseline["final_progress"],
            "completion_step_gain": completion_step_gain,
            "evidence_scope": "single-seed-paired-engineering",
        }
        report["ok"] = bool(
            replication["ok"]
            and baseline["ok"]
            and oracle["ok"]
            and between_branch_restore_error <= args.state_tolerance
        )
        _write_json(args.report, to_jsonable(report))
        print(json.dumps(to_jsonable(report), indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
