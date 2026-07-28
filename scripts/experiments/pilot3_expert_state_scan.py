#!/usr/bin/env python3
"""Scan FastWAM candidate pools at selected RoboTwin expert decision boundaries."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _integer_values(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Decision indices must be comma-separated integers"
        ) from error
    if not result or any(index < 0 for index in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("Decision indices must be unique non-negative integers")
    return result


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


def _control_summary(control_sequence: dict[str, Any]) -> dict[str, Any]:
    summary = {}
    for name, payload in control_sequence.items():
        if payload is None:
            summary[name] = None
        elif "position" in payload:
            summary[name] = {
                "kind": "arm",
                "control_steps": int(np.asarray(payload["position"]).shape[0]),
            }
        else:
            summary[name] = {
                "kind": "gripper",
                "control_steps": int(payload["num_step"]),
            }
    return summary


def _pose_payload(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "p") and hasattr(value, "q"):
        return {
            "position": np.asarray(value.p).tolist(),
            "quaternion_wxyz": np.asarray(value.q).tolist(),
        }
    return np.asarray(value).tolist()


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--instruction-template", default="CoWAM expert-state scan for {task}")
    parser.add_argument("--decision-indices", type=_integer_values, required=True)
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--proposal-draw-count", type=int)
    parser.add_argument(
        "--candidate-selection",
        choices=("prefix", "diverse-fps"),
        default="prefix",
    )
    parser.add_argument(
        "--pool-construction",
        choices=("natural", "timing-quartet", "handover-release-quartet"),
        default="natural",
    )
    parser.add_argument("--timing-delay-steps", type=int, default=8)
    parser.add_argument("--sender-release-step", type=int, default=8)
    parser.add_argument("--sender-release-target", type=float, default=1.0)
    parser.add_argument("--diversity-event-weight", type=float, default=0.1)
    parser.add_argument("--gripper-open-threshold", type=float, default=0.8)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--persist-futures", action=argparse.BooleanOptionalAction, default=True)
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
    if args.proposal_draw_count is None:
        args.proposal_draw_count = args.candidate_count
    if args.proposal_draw_count < args.candidate_count:
        parser.error("--proposal-draw-count must be at least --candidate-count")
    if not np.isfinite(args.diversity_event_weight) or args.diversity_event_weight < 0.0:
        parser.error("--diversity-event-weight must be non-negative")
    if not np.isfinite(args.gripper_open_threshold):
        parser.error("--gripper-open-threshold must be finite")
    if args.pool_construction != "natural":
        if args.candidate_count != 4:
            parser.error("structured quartets require --candidate-count 4")
        if not 0 < args.timing_delay_steps < args.action_horizon:
            parser.error("timing delay must satisfy 0 < delay < action horizon")
    if args.pool_construction == "handover-release-quartet":
        if args.task != "handover_block":
            parser.error("handover-release-quartet requires --task handover_block")
        if not 0 <= args.sender_release_step < args.action_horizon:
            parser.error("sender release step must be within the action horizon")
        if not np.isfinite(args.sender_release_target):
            parser.error("sender release target must be finite")
    if args.action_horizon <= 0 or args.num_inference_steps <= 0:
        parser.error("action horizon and inference steps must be positive")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.coordination import PilotProgressEvaluator, load_pilot_coordination_specs
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.evaluation.candidate_pool import evaluate_candidate_pool
    from cowam.evaluation.gates import evaluate_gates
    from cowam.evaluation.ivji import component_source_ids
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.proposers import (
        FastWAMProposer,
        compose_handover_release_quartet,
        compose_timing_quartet,
        propose_candidate_pool,
    )
    from cowam.schemas import to_jsonable

    specs = load_pilot_coordination_specs(args.coordination_config)
    if args.task not in specs:
        parser.error(f"Unknown Pilot-3 task: {args.task}")
    spec = specs[args.task]

    load_start = time.perf_counter()
    policy = get_model(_model_args(args))
    model_load_seconds = time.perf_counter() - load_start
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=args.instruction_template.format(task=args.task),
    )
    try:
        progress = PilotProgressEvaluator.from_task(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        requested_indices = set(args.decision_indices)
        boundaries: list[dict[str, Any]] = []
        scans: list[dict[str, Any]] = []
        base_outcomes = []

        def scan_boundary(
            decision_index: int,
            primitive_kind: str,
            control: dict[str, Any],
        ) -> dict[str, Any] | None:
            boundary = {
                "decision_index": decision_index,
                "primitive_kind": primitive_kind,
                "control": control,
                "selected_for_scan": decision_index in requested_indices,
                "expert_progress_before": adapter.get_task_progress(),
            }
            boundaries.append(boundary)
            if decision_index not in requested_indices:
                return None

            state_root = args.output_dir / "states" / f"decision-{decision_index:02d}"
            adapter.episode_id = f"{args.task}-seed-{args.seed}-decision-{decision_index}"
            observation = adapter.observe()
            initial_state = np.asarray(observation.state, dtype=np.float64)
            _save_observation(state_root / "observation.npz", observation)
            _write_json(
                state_root / "decision_state.json",
                to_jsonable(
                    {
                        "schema_version": "0.1.0",
                        "episode_id": observation.episode_id,
                        "step": observation.step,
                        "state": observation.state,
                        "instruction": observation.instruction,
                        "progress": adapter.get_task_progress(),
                        "agent_states": adapter.get_agent_states(),
                        "object_states": adapter.get_object_states(),
                        "contacts": adapter.get_contacts(),
                    }
                ),
            )

            candidate_seed = args.base_candidate_seed + len(scans) * args.proposal_draw_count
            infer_start = time.perf_counter()
            proposer = FastWAMProposer(policy, base_seed=candidate_seed)
            if args.pool_construction == "natural":
                proposal = propose_candidate_pool(
                    proposer,
                    observation,
                    count=args.candidate_count,
                    draw_count=args.proposal_draw_count,
                    strategy=args.candidate_selection,
                    event_weight=args.diversity_event_weight,
                    gripper_open_threshold=args.gripper_open_threshold,
                )
                proposal_candidates = proposal.draw_candidates
                base_candidates = proposal.selected_candidates
                proposal_manifest = proposal.manifest()
            else:
                proposal_candidates = proposer.propose(
                    observation,
                    count=args.proposal_draw_count,
                )
                if args.pool_construction == "timing-quartet":
                    structured_quartet = compose_timing_quartet(
                        proposal_candidates[0],
                        initial_state=observation.state,
                        delay_steps=args.timing_delay_steps,
                    )
                else:
                    structured_quartet = compose_handover_release_quartet(
                        proposal_candidates[0],
                        initial_state=observation.state,
                        receiver_delay_steps=args.timing_delay_steps,
                        sender_release_step=args.sender_release_step,
                        sender_release_target=args.sender_release_target,
                    )
                base_candidates = structured_quartet.candidates
                proposal_manifest = {
                    **structured_quartet.manifest(),
                    "draw_count": len(proposal_candidates),
                    "selected_count": len(base_candidates),
                    "draw_candidate_ids": [
                        candidate.candidate_id for candidate in proposal_candidates
                    ],
                    "selected_candidate_ids": [
                        candidate.candidate_id for candidate in base_candidates
                    ],
                }
            inference_seconds = time.perf_counter() - infer_start
            rollout_start = time.perf_counter()
            evaluation = evaluate_candidate_pool(
                task=args.task,
                observation=observation,
                environment=adapter,
                spec=spec,
                base_candidates=base_candidates,
            )
            rollout_seconds = time.perf_counter() - rollout_start
            restored_state = np.asarray(adapter.observe().state, dtype=np.float64)
            restore_max_abs = float(np.max(np.abs(restored_state - initial_state)))

            _save_candidates(
                state_root / "proposal_candidates.npz",
                proposal_candidates,
            )
            _save_candidates(state_root / "base_candidates.npz", base_candidates)
            _save_candidates(
                state_root / "expanded_candidates.npz",
                evaluation.expanded_candidates,
            )
            _write_json(
                state_root / "candidate_manifest.json",
                {
                    "proposal": proposal_manifest,
                    "base_candidate_ids": [candidate.candidate_id for candidate in base_candidates],
                    "expanded_candidate_ids": [
                        candidate.candidate_id for candidate in evaluation.expanded_candidates
                    ],
                    "component_source_ids": {
                        candidate.candidate_id: component_source_ids(candidate)
                        for candidate in evaluation.expanded_candidates
                    },
                },
            )
            _write_json(
                state_root / "labels.json",
                [to_jsonable(label) for label in evaluation.labels],
            )
            outcome_key = "natural" if args.pool_construction == "natural" else "structured"
            base_outcome_payload = [to_jsonable(outcome) for outcome in evaluation.natural_outcomes]
            _write_json(
                state_root / "outcomes.json",
                {
                    "base": base_outcome_payload,
                    outcome_key: base_outcome_payload,
                    "recombined": [
                        to_jsonable(outcome) for outcome in evaluation.recombined_outcomes
                    ],
                    "expanded": [to_jsonable(outcome) for outcome in evaluation.expanded_outcomes],
                },
            )
            if args.persist_futures:
                _write_json(
                    state_root / "futures.json",
                    [to_jsonable(future) for future in evaluation.futures],
                )

            pairwise_mean_abs = []
            actions = [np.asarray(candidate.actions) for candidate in base_candidates]
            for left in range(len(actions)):
                for right in range(left + 1, len(actions)):
                    pairwise_mean_abs.append(float(np.mean(np.abs(actions[left] - actions[right]))))
            base_pool_summary = summarize_outcomes(evaluation.natural_outcomes)
            summary = {
                "schema_version": "0.1.0",
                "task": args.task,
                "seed": args.seed,
                "decision_index": decision_index,
                "episode_id": observation.episode_id,
                "primitive_kind": primitive_kind,
                "control": control,
                "pool_construction": args.pool_construction,
                "pool_origin": proposal_manifest.get("pool_origin", "natural_fastwam"),
                "evidence_scope": (
                    "natural_policy"
                    if args.pool_construction == "natural"
                    else "structured_synthetic"
                ),
                "natural_gate_eligible": args.pool_construction == "natural",
                "candidate_count": len(base_candidates),
                "proposal_draw_count": len(proposal_candidates),
                "candidate_selection": proposal_manifest["strategy"],
                "expanded_candidate_count": len(evaluation.expanded_candidates),
                "candidate_seeds": [candidate.generation_seed for candidate in base_candidates],
                "pairwise_mean_abs": pairwise_mean_abs,
                "baseline_candidate_id": evaluation.baseline_candidate_id,
                "oracle_candidate_id": evaluation.oracle_candidate_id,
                "initial_progress": boundary["expert_progress_before"],
                "restore_state_max_abs": restore_max_abs,
                "inference_seconds": inference_seconds,
                "oracle_rollout_seconds": rollout_seconds,
                "base_pool": base_pool_summary,
                "recombined": summarize_outcomes(evaluation.recombined_outcomes),
                "ok": bool(
                    restore_max_abs <= 1e-6
                    and len(evaluation.natural_outcomes) == args.candidate_count
                    and len(evaluation.expanded_outcomes) == args.candidate_count**2
                    and pairwise_mean_abs
                    and min(pairwise_mean_abs) > 0.0
                ),
            }
            summary[outcome_key] = base_pool_summary
            _write_json(state_root / "summary.json", summary)
            scans.append(summary)
            base_outcomes.extend(evaluation.natural_outcomes)
            print(
                f"scan decision={decision_index} "
                f"valid={summary['base_pool']['jointly_valid_count']}/"
                f"{args.candidate_count} ivji={summary['base_pool']['ivji_count']}",
                flush=True,
            )
            return summary

        def finish_boundary(boundary: dict[str, Any], summary: dict[str, Any] | None) -> None:
            boundary["expert_progress_after"] = adapter.get_task_progress()
            boundary["expert_success_after"] = adapter.get_success()
            if summary is not None:
                summary["expert_progress_after"] = boundary["expert_progress_after"]
                summary["expert_success_after"] = boundary["expert_success_after"]
                state_root = (
                    args.output_dir / "states" / f"decision-{summary['decision_index']:02d}"
                )
                _write_json(state_root / "summary.json", summary)

        def capture_then_execute(control_sequence: dict[str, Any], save_freq: int = -1) -> Any:
            index = len(boundaries)
            summary = scan_boundary(index, "dense_control", _control_summary(control_sequence))
            result = original_take_dense_action(control_sequence, save_freq=save_freq)
            finish_boundary(boundaries[-1], summary)
            return result

        def capture_together_move(
            left_target_pose: Any,
            right_target_pose: Any,
            left_constraint_pose: Any = None,
            right_constraint_pose: Any = None,
            save_freq: int = -1,
        ) -> Any:
            index = len(boundaries)
            control = {
                "left_target_pose": _pose_payload(left_target_pose),
                "right_target_pose": _pose_payload(right_target_pose),
                "left_constraint_pose": _pose_payload(left_constraint_pose),
                "right_constraint_pose": _pose_payload(right_constraint_pose),
            }
            summary = scan_boundary(index, "together_move", control)
            result = original_together_move_to_pose(
                left_target_pose,
                right_target_pose,
                left_constraint_pose=left_constraint_pose,
                right_constraint_pose=right_constraint_pose,
                save_freq=save_freq,
            )
            finish_boundary(boundaries[-1], summary)
            return result

        task.take_dense_action = capture_then_execute
        task.together_move_to_pose = capture_together_move
        task.play_once()
        missing_indices = sorted(requested_indices - {item["decision_index"] for item in scans})
        gate_report = evaluate_gates(base_outcomes) if base_outcomes else None
        base_pool_summary = summarize_outcomes(base_outcomes)
        serialized_gate_report = to_jsonable(gate_report) if gate_report is not None else None
        report = {
            "schema_version": "0.1.0",
            "experiment_id": (
                "E0-expert-state-debug"
                if args.pool_construction == "natural"
                else (
                    "E0-structured-timing-debug"
                    if args.pool_construction == "timing-quartet"
                    else "E0-structured-handover-debug"
                )
            ),
            "task": args.task,
            "seed": args.seed,
            "requested_decision_indices": list(args.decision_indices),
            "missing_decision_indices": missing_indices,
            "expert_decision_count": len(boundaries),
            "scanned_state_count": len(scans),
            "pool_construction": args.pool_construction,
            "evidence_scope": (
                "natural_policy" if args.pool_construction == "natural" else "structured_synthetic"
            ),
            "natural_gate_eligible": args.pool_construction == "natural",
            "candidate_count": args.candidate_count,
            "proposal_draw_count": args.proposal_draw_count,
            "candidate_selection": (
                args.candidate_selection
                if args.pool_construction == "natural"
                else args.pool_construction
            ),
            "timing_delay_steps": (
                args.timing_delay_steps if args.pool_construction != "natural" else None
            ),
            "sender_release_step": (
                args.sender_release_step
                if args.pool_construction == "handover-release-quartet"
                else None
            ),
            "sender_release_target": (
                args.sender_release_target
                if args.pool_construction == "handover-release-quartet"
                else None
            ),
            "diversity_event_weight": args.diversity_event_weight,
            "gripper_open_threshold": args.gripper_open_threshold,
            "action_horizon": args.action_horizon,
            "num_inference_steps": args.num_inference_steps,
            "model_load_seconds": model_load_seconds,
            "plan_success": bool(task.plan_success),
            "task_success": adapter.get_success(),
            "final_progress": adapter.get_task_progress(),
            "boundaries": boundaries,
            "base_pool_summary": base_pool_summary,
            "base_gate_report": serialized_gate_report,
            "scan_summaries": scans,
        }
        if args.pool_construction == "natural":
            report["natural_pool_summary"] = base_pool_summary
            report["natural_gate_report"] = serialized_gate_report
        else:
            report["structured_pool_summary"] = base_pool_summary
            report["structured_gate_report"] = serialized_gate_report
        report["ok"] = bool(
            not missing_indices
            and report["plan_success"]
            and report["task_success"]
            and report["final_progress"] == 1.0
            and scans
            and all(summary["ok"] for summary in scans)
        )
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
