#!/usr/bin/env python3
"""Mine Oracle-rescue opportunities along a FastWAM top-1 rollout."""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--task", choices=tuple(PILOT_INSTRUCTIONS), required=True)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--instruction")
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument(
        "--candidate-mode",
        choices=("natural", "priority-quartet"),
        default="natural",
    )
    parser.add_argument("--priority-delay-steps", type=int, default=8)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=24)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--max-policy-steps", type=int)
    parser.add_argument(
        "--stop-on-opportunity",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--confirm-k-squared",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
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
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.candidate_count < 2:
        parser.error("--candidate-count must be at least 2")
    if args.candidate_mode == "priority-quartet" and args.candidate_count != 4:
        parser.error("priority-quartet requires --candidate-count 4")
    if args.action_horizon <= 0 or args.num_inference_steps <= 0:
        parser.error("action horizon and inference steps must be positive")
    if not 0 < args.replan_steps <= args.action_horizon:
        parser.error("replan steps must satisfy 0 < replan <= action horizon")
    if args.max_policy_steps is not None and args.max_policy_steps <= 0:
        parser.error("max policy steps must be positive")
    if not 0 < args.priority_delay_steps < args.action_horizon:
        parser.error("priority delay must satisfy 0 < delay < action horizon")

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
    from cowam.evaluation.candidate_pool import evaluate_candidate_pool
    from cowam.evaluation.ivji import component_source_ids
    from cowam.evaluation.opportunity_audit import summarize_selection_opportunity
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.predictors import OraclePredictor
    from cowam.proposers import FastWAMProposer, compose_timing_quartet
    from cowam.schemas import to_jsonable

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
            episode_id=f"{args.task}-seed-{args.seed}-policy",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        step_limit = int(task.step_lim)
        effective_step_limit = min(
            step_limit,
            args.max_policy_steps if args.max_policy_steps is not None else step_limit,
        )
        replans = []
        restore_errors = []
        opportunity_count = 0
        confirmed_opportunity_count = 0
        stop_reason = "step_limit"
        wall_start = time.perf_counter()

        while task.take_action_cnt < effective_step_limit and not adapter.get_success():
            replan_index = len(replans)
            replan_root = args.output_dir / "replans" / f"replan-{replan_index:03d}"
            observation = adapter.observe()
            initial_state = np.asarray(observation.state, dtype=np.float64)
            initial_progress = adapter.get_task_progress()
            _save_observation(replan_root / "observation.npz", observation)
            _write_json(
                replan_root / "decision_state.json",
                to_jsonable(
                    {
                        "schema_version": "0.1.0",
                        "episode_id": observation.episode_id,
                        "replan_index": replan_index,
                        "policy_step": task.take_action_cnt,
                        "state": observation.state,
                        "instruction": observation.instruction,
                        "progress": initial_progress,
                        "agent_states": adapter.get_agent_states(),
                        "object_states": adapter.get_object_states(),
                        "contacts": adapter.get_contacts(),
                    }
                ),
            )

            inference_start = time.perf_counter()
            draw_candidates = FastWAMProposer(
                policy,
                base_seed=args.base_candidate_seed,
            ).propose(observation, count=args.candidate_count)
            if args.candidate_mode == "priority-quartet":
                priority_pool = compose_timing_quartet(
                    draw_candidates[0],
                    initial_state=observation.state,
                    delay_steps=args.priority_delay_steps,
                )
                candidates = priority_pool.candidates
                proposal_manifest = {
                    **priority_pool.manifest(),
                    "experiment_role": "controlled_priority_candidate_pool",
                    "candidate_mode": args.candidate_mode,
                    "natural_draw_count": len(draw_candidates),
                    "natural_draw_candidate_ids": [
                        candidate.candidate_id for candidate in draw_candidates
                    ],
                    "gate_a_eligible": False,
                }
            else:
                candidates = draw_candidates
                proposal_manifest = {
                    "protocol_version": "0.1.0",
                    "strategy": "policy-trajectory-prefix",
                    "pool_origin": "natural_fastwam",
                    "oracle_free": True,
                    "synthetic": False,
                    "candidate_mode": args.candidate_mode,
                    "candidate_seed_mode": "fixed_per_replan",
                    "draw_count": len(candidates),
                    "selected_count": len(candidates),
                    "draw_candidate_ids": [
                        candidate.candidate_id for candidate in candidates
                    ],
                    "selected_candidate_ids": [
                        candidate.candidate_id for candidate in candidates
                    ],
                    "policy_baseline_candidate_id": candidates[0].candidate_id,
                    "policy_baseline_retained": True,
                    "gate_a_eligible": True,
                }
            inference_seconds = time.perf_counter() - inference_start
            _save_candidates(replan_root / "natural_candidates.npz", draw_candidates)
            _save_candidates(replan_root / "screening_candidates.npz", candidates)
            candidate_manifest = {
                "proposal": proposal_manifest,
                "base_candidate_ids": [candidate.candidate_id for candidate in candidates],
            }

            labeler = OracleCoordinationLabeler(
                spec,
                initial_contacts=adapter.get_contacts(),
                initial_object_states=adapter.get_object_states(),
                initial_progress=initial_progress,
                initial_agent_states=adapter.get_agent_states(),
            )
            rollout_start = time.perf_counter()
            futures = OraclePredictor(adapter).predict_batch(observation, candidates)
            labels = tuple(labeler.label(future) for future in futures)
            rollout_seconds = time.perf_counter() - rollout_start
            restored = np.asarray(adapter.observe().state, dtype=np.float64)
            screening_restore_max_abs = float(np.max(np.abs(restored - initial_state)))
            restore_errors.append(screening_restore_max_abs)
            baseline_id = candidates[0].candidate_id
            oracle_id = select_oracle_candidate(labels)
            screening_outcomes = [
                {
                    "candidate_id": candidate.candidate_id,
                    "jointly_valid": label.coordination_valid,
                    "task_success": label.task_success,
                    "baseline_selected": candidate.candidate_id == baseline_id,
                    "oracle_selected": candidate.candidate_id == oracle_id,
                }
                for candidate, label in zip(candidates, labels, strict=True)
            ]
            opportunity = summarize_selection_opportunity(screening_outcomes)
            opportunity_detected = bool(
                opportunity["coordination_rescue_opportunity"]
                or opportunity["task_rescue_opportunity"]
            )
            opportunity_count += opportunity_detected
            _write_json(
                replan_root / "screening_labels.json",
                [to_jsonable(label) for label in labels],
            )
            _write_json(
                replan_root / "screening_futures.json",
                [to_jsonable(future) for future in futures],
            )
            _write_json(replan_root / "opportunity.json", opportunity)

            confirmation = None
            confirmation_restore_max_abs = None
            if opportunity_detected and args.confirm_k_squared:
                evaluation = evaluate_candidate_pool(
                    task=args.task,
                    observation=observation,
                    environment=adapter,
                    spec=spec,
                    base_candidates=candidates,
                )
                confirmation_restored = np.asarray(adapter.observe().state, dtype=np.float64)
                confirmation_restore_max_abs = float(
                    np.max(np.abs(confirmation_restored - initial_state))
                )
                restore_errors.append(confirmation_restore_max_abs)
                base_summary = summarize_outcomes(evaluation.natural_outcomes)
                base_pool_key = "natural" if args.candidate_mode == "natural" else "controlled"
                confirmation = {
                    base_pool_key: base_summary,
                    "recombined": summarize_outcomes(evaluation.recombined_outcomes),
                    "baseline_candidate_id": evaluation.baseline_candidate_id,
                    "oracle_candidate_id": evaluation.oracle_candidate_id,
                    "strict_ivji_count": base_summary["ivji_count"],
                    "gate_a_eligible": args.candidate_mode == "natural",
                }
                confirmed_opportunity_count += 1
                _save_candidates(replan_root / "base_candidates.npz", candidates)
                _save_candidates(
                    replan_root / "expanded_candidates.npz",
                    evaluation.expanded_candidates,
                )
                candidate_manifest.update(
                    {
                        "expanded_candidate_ids": [
                            candidate.candidate_id for candidate in evaluation.expanded_candidates
                        ],
                        "component_source_ids": {
                            candidate.candidate_id: component_source_ids(candidate)
                            for candidate in evaluation.expanded_candidates
                        },
                    }
                )
                _write_json(
                    replan_root / "labels.json",
                    [to_jsonable(label) for label in evaluation.labels],
                )
                _write_json(
                    replan_root / "futures.json",
                    [to_jsonable(future) for future in evaluation.futures],
                )
                _write_json(
                    replan_root / "outcomes.json",
                    {
                        base_pool_key: [
                            to_jsonable(outcome) for outcome in evaluation.natural_outcomes
                        ],
                        "recombined": [
                            to_jsonable(outcome) for outcome in evaluation.recombined_outcomes
                        ],
                        "expanded": [
                            to_jsonable(outcome) for outcome in evaluation.expanded_outcomes
                        ],
                    },
                )
            _write_json(replan_root / "candidate_manifest.json", candidate_manifest)

            replan_summary = {
                "schema_version": "0.1.0",
                "replan_index": replan_index,
                "policy_step_before": int(task.take_action_cnt),
                "initial_progress": initial_progress,
                "candidate_ids": [candidate.candidate_id for candidate in candidates],
                "candidate_seeds": [candidate.generation_seed for candidate in candidates],
                "inference_seconds": inference_seconds,
                "screening_rollout_seconds": rollout_seconds,
                "screening_restore_state_max_abs": screening_restore_max_abs,
                "opportunity": opportunity,
                "opportunity_detected": opportunity_detected,
                "confirmation_restore_state_max_abs": confirmation_restore_max_abs,
                "confirmation": confirmation,
            }
            if opportunity_detected and args.stop_on_opportunity:
                replan_summary["executed_policy_steps"] = 0
                replan_summary["policy_step_after"] = int(task.take_action_cnt)
                _write_json(replan_root / "summary.json", replan_summary)
                replans.append(replan_summary)
                stop_reason = "opportunity_detected"
                break

            execution = []
            for action_index, action in enumerate(candidates[0].actions[: args.replan_steps]):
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
                if adapter.get_success() or task.take_action_cnt >= effective_step_limit:
                    break
            _write_json(replan_root / "execution.json", execution)
            replan_summary["executed_policy_steps"] = len(execution)
            replan_summary["policy_step_after"] = int(task.take_action_cnt)
            replan_summary["progress_after"] = adapter.get_task_progress()
            replan_summary["task_success_after"] = adapter.get_success()
            _write_json(replan_root / "summary.json", replan_summary)
            replans.append(replan_summary)
            print(
                f"replan={replan_index} step={task.take_action_cnt} "
                f"baseline_valid={opportunity['baseline_coordination_valid']} "
                f"coord_rescue={opportunity['coordination_rescue_opportunity']} "
                f"task_rescue={opportunity['task_rescue_opportunity']}",
                flush=True,
            )

        if adapter.get_success():
            stop_reason = "task_success"
        elif task.take_action_cnt >= effective_step_limit and effective_step_limit < step_limit:
            stop_reason = "max_policy_steps"
        report = {
            "schema_version": "0.1.0",
            "experiment_id": "E0-policy-state-mining",
            "task": args.task,
            "seed": args.seed,
            "instruction": instruction,
            "instruction_source": (
                "cli" if args.instruction is not None else "fixed_pilot_literal"
            ),
            "candidate_count": args.candidate_count,
            "candidate_mode": args.candidate_mode,
            "priority_delay_steps": (
                args.priority_delay_steps if args.candidate_mode == "priority-quartet" else None
            ),
            "candidate_seed_mode": "fixed_per_replan",
            "candidate_seeds": list(
                range(
                    args.base_candidate_seed,
                    args.base_candidate_seed + args.candidate_count,
                )
            ),
            "action_horizon": args.action_horizon,
            "replan_steps": args.replan_steps,
            "num_inference_steps": args.num_inference_steps,
            "official_step_limit": step_limit,
            "effective_step_limit": effective_step_limit,
            "model_load_seconds": model_load_seconds,
            "wall_seconds": time.perf_counter() - wall_start,
            "screened_replan_count": len(replans),
            "opportunity_count": opportunity_count,
            "confirmed_opportunity_count": confirmed_opportunity_count,
            "stop_reason": stop_reason,
            "policy_steps": int(task.take_action_cnt),
            "task_success": adapter.get_success(),
            "final_progress": adapter.get_task_progress(),
            "max_restore_state_abs": max(restore_errors, default=0.0),
            "evidence_scope": (
                "natural_policy_trajectory"
                if args.candidate_mode == "natural"
                else "controlled_priority_policy_trajectory"
            ),
            "gate_a_eligible": args.candidate_mode == "natural",
            "replans": replans,
        }
        report["ok"] = bool(
            replans
            and report["max_restore_state_abs"] <= 1e-6
            and all(summary["executed_policy_steps"] >= 0 for summary in replans)
        )
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
