#!/usr/bin/env python3
"""Collect one registered v0.3.1 expert-boundary counterfactual assignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

INTERLEAVED_COLLECTION_MODE = "interleaved_candidate_rollout"
EXPERT_FIRST_COLLECTION_MODE = "expert_first_deferred_candidate_rollout"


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
        actions=np.asarray(
            [candidate.actions for candidate in candidates], dtype=np.float32
        ),
        candidate_ids=np.asarray(
            [candidate.candidate_id for candidate in candidates]
        ),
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


def _model_args(args: argparse.Namespace, pool: dict[str, Any]) -> dict[str, Any]:
    return {
        "sim_cfg_path": str(args.fastwam_root / "configs" / "sim_robotwin.yaml"),
        "sim_task": "robotwin_uncond_3cam_384_1e-4",
        "ckpt_setting": str(args.checkpoint),
        "device": args.device,
        "mixed_precision": "bf16",
        "dataset_stats_path": str(args.dataset_stats),
        "action_horizon": int(pool["action_horizon"]),
        "replan_steps": int(pool["action_horizon"]),
        "num_inference_steps": int(pool["num_inference_steps"]),
        "seed": args.seed * 100,
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "rand_device": "cpu",
        "tiled": False,
        "timing_enabled": True,
    }


def _run_expert_trajectory(task: Any) -> tuple[Any, dict[str, str] | None]:
    try:
        return task.play_once(), None
    except Exception as error:  # Preserve deterministic expert failures for audit.
        return None, {"type": type(error).__name__, "message": str(error)}


def _deferred_scan_ready(
    requested_indices: set[int],
    boundaries: list[dict[str, Any]],
    expert_error: dict[str, str] | None,
) -> bool:
    recorded = {int(boundary["decision_index"]) for boundary in boundaries}
    return expert_error is None and requested_indices <= recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unlock-heldout", action="store_true")
    parser.add_argument(
        "--collection-mode",
        choices=(INTERLEAVED_COLLECTION_MODE, EXPERT_FIRST_COLLECTION_MODE),
        default=INTERLEAVED_COLLECTION_MODE,
    )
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
        "protocol_config",
        "collection_config",
        "coordination_config",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    collection = json.loads(args.collection_config.read_text(encoding="utf-8"))
    development = tuple(collection["development_assignments"])
    heldout = tuple(collection["heldout_assignments"])
    assignment_rows = development + (heldout if args.unlock_heldout else ())
    matches = [
        row
        for row in assignment_rows
        if row["task"] == args.task and int(row["seed"]) == args.seed
    ]
    if len(matches) != 1:
        parser.error(
            "Task/seed is not one registered and currently released collection assignment"
        )
    assignment = matches[0]
    if assignment["dataset_split"] == "test" and not args.unlock_heldout:
        parser.error("Held-out collection is locked until model and thresholds freeze")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.camera_setup import apply_static_camera_pose_overrides
    from cowam.coordination.v031 import (
        V031ProgressEvaluator,
        install_v031_object_aliases,
        load_v031_coordination_specs,
    )
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.evaluation.ivji import component_source_ids
    from cowam.evaluation.pilot_scan import summarize_outcomes
    from cowam.evaluation.v031_candidate_pool import evaluate_v031_candidate_pool
    from cowam.proposers import FastWAMProposer, propose_candidate_pool
    from cowam.protocol import load_protocol, protocol_digest
    from cowam.schemas import to_jsonable

    protocol = load_protocol(args.protocol_config)
    digest = protocol_digest(args.protocol_config)
    if digest != collection["protocol_sha256_at_freeze"]:
        raise ValueError(
            "Collection config protocol digest does not match the active protocol"
        )
    specs = load_v031_coordination_specs(args.coordination_config)
    if args.task not in specs:
        parser.error(f"Task is missing from v0.3.1 coordination config: {args.task}")
    spec = specs[args.task]
    pool_config = collection["candidate_pool"]
    indices_by_task = collection.get("decision_indices_by_task")
    if indices_by_task is not None:
        if args.task not in indices_by_task:
            raise ValueError(f"Collection decision indices are missing {args.task!r}")
        raw_requested_indices = indices_by_task[args.task]
    else:
        raw_requested_indices = collection["decision_indices"]
    requested_indices = {int(index) for index in raw_requested_indices}
    if len(requested_indices) != len(raw_requested_indices):
        raise ValueError("Collection decision indices must be unique")

    load_start = time.perf_counter()
    policy = get_model(_model_args(args, pool_config))
    model_load_seconds = time.perf_counter() - load_start
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=str(collection["planner"]),
        instruction=protocol["instructions"][args.task],
        camera_type="Large_D435",
    )
    try:
        camera_overrides = apply_static_camera_pose_overrides(
            task,
            protocol["runtime"]["media"].get("global_camera_pose_overrides", {}),
        )
        install_v031_object_aliases(args.task, task)
        progress = V031ProgressEvaluator.from_task(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-v031-collection",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        deferred_mode = args.collection_mode == EXPERT_FIRST_COLLECTION_MODE
        boundaries: list[dict[str, Any]] = []
        scans: list[dict[str, Any]] = []
        natural_outcomes = []
        deferred_scans: list[tuple[dict[str, Any], Any]] = []

        def scan_boundary(
            decision_index: int,
            primitive_kind: str,
            control: dict[str, Any],
            *,
            deferred_boundary: dict[str, Any] | None = None,
            snapshot: Any | None = None,
        ) -> dict[str, Any] | None:
            if deferred_boundary is None:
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
                if deferred_mode:
                    deferred_scans.append((boundary, adapter.snapshot()))
                    return None
            else:
                if not deferred_mode or snapshot is None:
                    raise ValueError("Deferred scan requires expert-first mode and snapshot")
                boundary = deferred_boundary
                adapter.restore(snapshot)

            state_root = args.output_dir / "states" / f"decision-{decision_index:02d}"
            adapter.episode_id = (
                f"{args.task}-seed-{args.seed}-decision-{decision_index}"
            )
            observation = adapter.observe()
            initial_state = np.asarray(observation.state, dtype=np.float64)
            _save_observation(state_root / "observation.npz", observation)
            _write_json(
                state_root / "decision_state.json",
                to_jsonable(
                    {
                        "schema_version": "0.3.1",
                        "collection_id": collection["collection_id"],
                        "protocol_sha256": digest,
                        "dataset_split": assignment["dataset_split"],
                        "episode_id": observation.episode_id,
                        "decision_index": decision_index,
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

            candidate_seed = args.seed * 100 + len(scans) * int(
                pool_config["proposal_draw_count"]
            )
            infer_start = time.perf_counter()
            proposal = propose_candidate_pool(
                FastWAMProposer(policy, base_seed=candidate_seed),
                observation,
                count=int(pool_config["candidate_count"]),
                draw_count=int(pool_config["proposal_draw_count"]),
                strategy=str(pool_config["selection"]),
                event_weight=float(pool_config["diversity_event_weight"]),
                gripper_open_threshold=float(pool_config["gripper_open_threshold"]),
            )
            inference_seconds = time.perf_counter() - infer_start
            rollout_start = time.perf_counter()
            evaluation = evaluate_v031_candidate_pool(
                task=args.task,
                observation=observation,
                environment=adapter,
                spec=spec,
                base_candidates=proposal.selected_candidates,
            )
            rollout_seconds = time.perf_counter() - rollout_start
            restored_state = np.asarray(adapter.observe().state, dtype=np.float64)
            restore_max_abs = float(np.max(np.abs(restored_state - initial_state)))

            _save_candidates(
                state_root / "proposal_candidates.npz", proposal.draw_candidates
            )
            _save_candidates(
                state_root / "base_candidates.npz", proposal.selected_candidates
            )
            _save_candidates(
                state_root / "expanded_candidates.npz",
                evaluation.expanded_candidates,
            )
            _write_json(
                state_root / "candidate_manifest.json",
                {
                    "schema_version": "0.3.1",
                    "collection_id": collection["collection_id"],
                    "pool_origin": "natural_fastwam_v031",
                    "synthetic": False,
                    "proposal": proposal.manifest(),
                    "base_candidate_ids": [
                        candidate.candidate_id
                        for candidate in proposal.selected_candidates
                    ],
                    "expanded_candidate_ids": [
                        candidate.candidate_id
                        for candidate in evaluation.expanded_candidates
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
            _write_json(
                state_root / "outcomes.json",
                {
                    "natural": [
                        to_jsonable(outcome)
                        for outcome in evaluation.natural_outcomes
                    ],
                    "recombined": [
                        to_jsonable(outcome)
                        for outcome in evaluation.recombined_outcomes
                    ],
                    "expanded": [
                        to_jsonable(outcome)
                        for outcome in evaluation.expanded_outcomes
                    ],
                },
            )
            _write_json(
                state_root / "futures.json",
                [to_jsonable(future) for future in evaluation.futures],
            )

            actions = [
                np.asarray(candidate.actions)
                for candidate in proposal.selected_candidates
            ]
            pairwise_mean_abs = [
                float(np.mean(np.abs(actions[left] - actions[right])))
                for left in range(len(actions))
                for right in range(left + 1, len(actions))
            ]
            summary = {
                "schema_version": "0.3.1",
                "collection_id": collection["collection_id"],
                "task": args.task,
                "seed": args.seed,
                "dataset_split": assignment["dataset_split"],
                "decision_index": decision_index,
                "episode_id": observation.episode_id,
                "primitive_kind": primitive_kind,
                "control": control,
                "candidate_seed_base": candidate_seed,
                "candidate_count": len(proposal.selected_candidates),
                "proposal_draw_count": len(proposal.draw_candidates),
                "expanded_candidate_count": len(evaluation.expanded_candidates),
                "pairwise_mean_abs": pairwise_mean_abs,
                "baseline_candidate_id": evaluation.baseline_candidate_id,
                "oracle_candidate_id": evaluation.oracle_candidate_id,
                "initial_progress": boundary["expert_progress_before"],
                "expert_progress_after": boundary.get("expert_progress_after"),
                "expert_success_after": boundary.get("expert_success_after"),
                "restore_state_max_abs": restore_max_abs,
                "inference_seconds": inference_seconds,
                "oracle_rollout_seconds": rollout_seconds,
                "natural_pool": summarize_outcomes(evaluation.natural_outcomes),
                "expanded_pool": summarize_outcomes(evaluation.expanded_outcomes),
                "ok": bool(
                    restore_max_abs <= float(protocol["runtime"]["state_tolerance"])
                    and len(evaluation.natural_outcomes)
                    == int(pool_config["candidate_count"])
                    and len(evaluation.expanded_outcomes)
                    == int(pool_config["candidate_count"]) ** 2
                    and pairwise_mean_abs
                    and min(pairwise_mean_abs) > 0.0
                ),
            }
            _write_json(state_root / "summary.json", summary)
            scans.append(summary)
            natural_outcomes.extend(evaluation.natural_outcomes)
            print(
                f"scan task={args.task} seed={args.seed} decision={decision_index} "
                f"valid={summary['natural_pool']['jointly_valid_count']}/"
                f"{summary['candidate_count']}",
                flush=True,
            )
            return summary

        def finish_boundary(
            boundary: dict[str, Any], summary: dict[str, Any] | None
        ) -> None:
            boundary["expert_progress_after"] = adapter.get_task_progress()
            boundary["expert_success_after"] = adapter.get_success()
            if summary is not None:
                summary["expert_progress_after"] = boundary["expert_progress_after"]
                summary["expert_success_after"] = boundary["expert_success_after"]
                _write_json(
                    args.output_dir
                    / "states"
                    / f"decision-{summary['decision_index']:02d}"
                    / "summary.json",
                    summary,
                )

        def capture_then_execute(
            control_sequence: dict[str, Any], save_freq: int = -1
        ) -> Any:
            index = len(boundaries)
            summary = scan_boundary(
                index,
                "dense_control",
                _control_summary(control_sequence),
            )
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
        expert_info, expert_error = _run_expert_trajectory(task)
        expert_planner_success = bool(task.plan_success)
        expert_final_progress = adapter.get_task_progress()
        expert_final_success = bool(
            expert_error is None and expert_planner_success and adapter.get_success()
        )
        expert_final_snapshot = adapter.snapshot()
        missing_registered_boundary_indices = sorted(
            requested_indices - {item["decision_index"] for item in boundaries}
        )
        scan_error: dict[str, str] | None = None
        if deferred_mode and _deferred_scan_ready(
            requested_indices, boundaries, expert_error
        ):
            try:
                for boundary, snapshot in deferred_scans:
                    scan_boundary(
                        int(boundary["decision_index"]),
                        str(boundary["primitive_kind"]),
                        dict(boundary["control"]),
                        deferred_boundary=boundary,
                        snapshot=snapshot,
                    )
            except Exception as error:
                scan_error = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
            finally:
                adapter.restore(expert_final_snapshot)
        missing_indices = sorted(
            requested_indices - {item["decision_index"] for item in scans}
        )
        report = {
            "schema_version": "0.3.1",
            "experiment_id": "Learned-CoWAM-v031-counterfactual-collection",
            "collection_id": collection["collection_id"],
            "collection_config": str(args.collection_config),
            "protocol_sha256": digest,
            "task": args.task,
            "seed": args.seed,
            "dataset_split": assignment["dataset_split"],
            "heldout_unlocked": args.unlock_heldout,
            "collection_mode": args.collection_mode,
            "requested_decision_indices": sorted(requested_indices),
            "missing_decision_indices": missing_indices,
            "missing_registered_boundary_indices": missing_registered_boundary_indices,
            "expert_decision_count": len(boundaries),
            "scanned_state_count": len(scans),
            "candidate_count": int(pool_config["candidate_count"]),
            "proposal_draw_count": int(pool_config["proposal_draw_count"]),
            "model_load_seconds": model_load_seconds,
            "planner_success": expert_planner_success,
            "expert_success": expert_final_success,
            "expert_error": expert_error,
            "scan_error": scan_error,
            "expert_info": expert_info,
            "final_progress": expert_final_progress,
            "camera_pose_overrides": camera_overrides,
            "boundaries": boundaries,
            "natural_pool_summary": summarize_outcomes(natural_outcomes),
            "scan_summaries": scans,
        }
        report["data_acceptance"] = {
            "expert_execution_completed_without_exception": expert_error is None,
            "all_registered_boundaries_present": not missing_registered_boundary_indices,
            "all_scans_pass": bool(scans and all(item["ok"] for item in scans)),
            "deferred_scans_completed_without_error": scan_error is None,
            "expert_success_recorded_as_covariate": True,
            "heldout_separation_enforced": bool(
                not collection["fit_contract"]["heldout_used_for_fit"]
                and not collection["fit_contract"][
                    "heldout_used_for_threshold_selection"
                ]
            ),
        }
        report["ok"] = all(report["data_acceptance"].values())
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
