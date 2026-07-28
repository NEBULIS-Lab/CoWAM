#!/usr/bin/env python3
"""Execute paired controlled handover prefixes at an expert decision boundary."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiments.learned_cowam_closed_loop import (  # noqa: E402
    _head_frame,
    _json_text,
    _model_args,
    _post_selection_audit,
    _save_candidates,
    _save_observation,
    _write_json,
    _write_npz,
    _write_video,
)


def _pose_payload(pose: Any) -> Any:
    if pose is None:
        return None
    if hasattr(pose, "p") and hasattr(pose, "q"):
        return {
            "position": [float(value) for value in pose.p],
            "quaternion_wxyz": [float(value) for value in pose.q],
        }
    if isinstance(pose, dict):
        return {str(key): _pose_payload(value) for key, value in pose.items()}
    if isinstance(pose, (list, tuple)):
        return [_pose_payload(value) for value in pose]
    if hasattr(pose, "tolist"):
        return pose.tolist()
    return pose


def _control_summary(control: dict[str, Any]) -> dict[str, Any]:
    summary = {}
    for key, value in control.items():
        array = np.asarray(value)
        if array.ndim == 0:
            first = array.item()
            if hasattr(first, "tolist"):
                first = first.tolist()
            last = first
        else:
            first = array[0].tolist() if array.size else None
            last = array[-1].tolist() if array.size else None
        summary[key] = {
            "shape": list(array.shape),
            "first": first,
            "last": last,
        }
    return summary


def _execute_branch(
    *,
    branch_name: str,
    selected_candidate: Any,
    selected_label: Any,
    adapter: Any,
    snapshot: Any,
    execution_steps: int,
    output_dir: Path,
    state_tolerance: float,
    video_fps: int,
) -> dict[str, Any]:
    adapter.restore(snapshot)
    initial_observation = adapter.observe()
    initial_state = np.asarray(initial_observation.state, dtype=np.float64)
    initial_progress = adapter.get_task_progress()
    frames = [_head_frame(initial_observation)]
    execution = []
    for action_index, action in enumerate(selected_candidate.actions[:execution_steps]):
        observation = adapter.step(action)
        frames.append(_head_frame(observation))
        execution.append(
            {
                "action_index": action_index,
                "policy_step": observation.step,
                "state": list(observation.state),
                "progress": adapter.get_task_progress(),
                "task_success": adapter.get_success(),
            }
        )
    final_state = np.asarray(adapter.observe().state, dtype=np.float64)
    video_path = output_dir / "media" / f"{branch_name}.mp4"
    _write_video(video_path, frames, fps=video_fps)
    _write_npz(
        output_dir / "media" / f"{branch_name}_endpoints.npz",
        first_rgb=frames[0],
        last_rgb=frames[-1],
    )
    _write_json(output_dir / "execution.json", execution)
    result = {
        "branch": branch_name,
        "selected_candidate_id": selected_candidate.candidate_id,
        "selected_coordination_valid": selected_label.coordination_valid,
        "selected_task_success_in_horizon": selected_label.task_success,
        "selected_failure_modes": [mode.value for mode in selected_label.failure_modes],
        "initial_progress": initial_progress,
        "final_progress": adapter.get_task_progress(),
        "task_success_after_prefix": adapter.get_success(),
        "executed_steps": len(execution),
        "state_delta_max_abs": float(np.max(np.abs(final_state - initial_state))),
        "video": str(video_path),
        "video_frame_count": len(frames),
    }
    adapter.restore(snapshot)
    restored_state = np.asarray(adapter.observe().state, dtype=np.float64)
    result["restore_state_max_abs"] = float(
        np.max(np.abs(restored_state - initial_state))
    )
    result["ok"] = bool(
        len(execution) == min(execution_steps, selected_candidate.horizon)
        and result["restore_state_max_abs"] <= state_tolerance
        and video_path.is_file()
    )
    _write_json(output_dir / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--fastwam-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--visual-encoder-dir", type=Path, required=True)
    parser.add_argument("--evaluation-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--decision-index", type=int, default=8)
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=24)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--receiver-delay-steps", type=int, default=8)
    parser.add_argument("--sender-release-step", type=int, default=8)
    parser.add_argument("--sender-release-target", type=float, default=1.0)
    parser.add_argument("--execution-steps", type=int, default=16)
    parser.add_argument("--state-tolerance", type=float, default=1e-6)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "fastwam_root",
        "model_base_path",
        "robotwin_root",
        "cowam_root",
        "fastwam_checkpoint",
        "dataset_stats",
        "coordination_config",
        "visual_encoder_dir",
        "normalization",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.evaluation_reports = [path.expanduser().resolve() for path in args.evaluation_reports]
    if args.candidate_count != 4:
        parser.error("handover release stress requires exactly four candidates")
    if not 0 < args.execution_steps <= args.action_horizon:
        parser.error("execution steps must be within the action horizon")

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
    from cowam.learned.runtime import LearnedCoWAMEnsemble, SafeLearnedSelector
    from cowam.predictors import OraclePredictor
    from cowam.proposers import FastWAMProposer, compose_handover_release_quartet
    from cowam.schemas import to_jsonable

    model_load_start = time.perf_counter()
    policy = get_model(_model_args(args))
    ensemble = LearnedCoWAMEnsemble(
        visual_encoder_dir=args.visual_encoder_dir,
        evaluation_reports=args.evaluation_reports,
        normalization_path=args.normalization,
        device=torch.device(args.device),
    )
    model_load_seconds = time.perf_counter() - model_load_start
    spec = load_pilot_coordination_specs(args.coordination_config)["handover_block"]
    task = load_robotwin_task(
        args.robotwin_root,
        "handover_block",
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=(
            "Hand the red block from the left arm to the right arm, "
            "then place it on the blue target."
        ),
    )
    try:
        progress = PilotProgressEvaluator.from_task("handover_block", task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"handover_block-seed-{args.seed}-boundary-replay",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        selector = SafeLearnedSelector()
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        boundaries = []
        boundary_result: dict[str, Any] | None = None

        def evaluate_boundary(
            decision_index: int,
            primitive_kind: str,
            control: dict[str, Any],
        ) -> None:
            nonlocal boundary_result
            if decision_index != args.decision_index:
                return
            boundary_root = args.output_dir / f"decision-{decision_index:02d}"
            observation = adapter.observe()
            initial_state = np.asarray(observation.state, dtype=np.float64)
            snapshot = adapter.snapshot()
            _save_observation(boundary_root / "observation.npz", observation)
            proposal = FastWAMProposer(
                policy, base_seed=args.base_candidate_seed
            ).propose(observation, count=args.candidate_count)
            quartet = compose_handover_release_quartet(
                proposal[0],
                initial_state=observation.state,
                receiver_delay_steps=args.receiver_delay_steps,
                sender_release_step=args.sender_release_step,
                sender_release_target=args.sender_release_target,
            )
            candidates = quartet.candidates
            _save_candidates(boundary_root / "candidates.npz", candidates)
            _write_json(boundary_root / "candidate_manifest.json", quartet.manifest())

            scores, diagnostics = ensemble.score(
                observation, candidates, task="handover_block"
            )
            learned_decision = selector.select(
                candidates, scores, current_state=observation.state
            )
            selection_finalized = time.perf_counter()
            labeler = OracleCoordinationLabeler(
                spec,
                initial_contacts=adapter.get_contacts(),
                initial_object_states=adapter.get_object_states(),
                initial_progress=adapter.get_task_progress(),
                initial_agent_states=adapter.get_agent_states(),
            )
            audit_start = time.perf_counter()
            futures = OraclePredictor(adapter).predict_batch(observation, candidates)
            labels = tuple(labeler.label(future) for future in futures)
            label_by_id = {label.candidate_id: label for label in labels}
            audit_restored = np.asarray(adapter.observe().state, dtype=np.float64)
            audit_restore_error = float(np.max(np.abs(audit_restored - initial_state)))
            _write_json(boundary_root / "learned_selection.json", learned_decision.to_dict())
            _write_json(
                boundary_root / "oracle_labels.json",
                [to_jsonable(label) for label in labels],
            )
            _write_json(
                boundary_root / "oracle_futures.json",
                [to_jsonable(future) for future in futures],
            )
            stress_candidate = candidates[1]
            post_selection_audit = _post_selection_audit(
                labels,
                scores,
                baseline_candidate_id=stress_candidate.candidate_id,
                selected_candidate_id=learned_decision.selected_candidate_id,
            )
            learned_candidate = (
                next(
                    candidate
                    for candidate in candidates
                    if candidate.candidate_id == learned_decision.selected_candidate_id
                )
                if learned_decision.selected_candidate_id is not None
                else None
            )
            stress = _execute_branch(
                branch_name="stress_prior",
                selected_candidate=stress_candidate,
                selected_label=label_by_id[stress_candidate.candidate_id],
                adapter=adapter,
                snapshot=snapshot,
                execution_steps=args.execution_steps,
                output_dir=boundary_root / "stress_prior",
                state_tolerance=args.state_tolerance,
                video_fps=args.video_fps,
            )
            learned = None
            if learned_candidate is not None:
                learned = _execute_branch(
                    branch_name="learned",
                    selected_candidate=learned_candidate,
                    selected_label=label_by_id[learned_candidate.candidate_id],
                    adapter=adapter,
                    snapshot=snapshot,
                    execution_steps=args.execution_steps,
                    output_dir=boundary_root / "learned",
                    state_tolerance=args.state_tolerance,
                    video_fps=args.video_fps,
                )
            adapter.restore(snapshot)
            final_restored = np.asarray(adapter.observe().state, dtype=np.float64)
            final_restore_error = float(np.max(np.abs(final_restored - initial_state)))
            learned_rescue = bool(
                learned is not None
                and not stress["selected_coordination_valid"]
                and learned["selected_coordination_valid"]
            )
            boundary_result = {
                "schema_version": "0.2.0",
                "decision_index": decision_index,
                "primitive_kind": primitive_kind,
                "control": control,
                "candidate_manifest": quartet.manifest(),
                "selection_finalized_before_oracle_audit": selection_finalized <= audit_start,
                "learned_latency_ms": diagnostics["latency_ms"],
                "audit_restore_state_max_abs": audit_restore_error,
                "final_restore_state_max_abs": final_restore_error,
                "learned_selection": learned_decision.to_dict(),
                "post_selection_oracle_audit": post_selection_audit,
                "stress_prior": stress,
                "learned": learned,
                "learned_rescue": learned_rescue,
                "ok": bool(
                    stress["ok"]
                    and learned is not None
                    and learned["ok"]
                    and selection_finalized <= audit_start
                    and audit_restore_error <= args.state_tolerance
                    and final_restore_error <= args.state_tolerance
                    and learned_rescue
                ),
            }
            _write_json(boundary_root / "summary.json", boundary_result)

        def capture_then_execute(control_sequence: dict[str, Any], save_freq: int = -1) -> Any:
            index = len(boundaries)
            control = _control_summary(control_sequence)
            boundaries.append(
                {"decision_index": index, "primitive_kind": "dense_control", "control": control}
            )
            evaluate_boundary(index, "dense_control", control)
            return original_take_dense_action(control_sequence, save_freq=save_freq)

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
            boundaries.append(
                {"decision_index": index, "primitive_kind": "together_move", "control": control}
            )
            evaluate_boundary(index, "together_move", control)
            return original_together_move_to_pose(
                left_target_pose,
                right_target_pose,
                left_constraint_pose=left_constraint_pose,
                right_constraint_pose=right_constraint_pose,
                save_freq=save_freq,
            )

        task.take_dense_action = capture_then_execute
        task.together_move_to_pose = capture_together_move
        task.play_once()
        report = {
            "schema_version": "0.2.0",
            "experiment_id": "E3-Learned-CoWAM-controlled-boundary-replay",
            "evidence_scope": "structured_synthetic_stress_only",
            "natural_gate_eligible": False,
            "task": "handover_block",
            "seed": args.seed,
            "decision_index": args.decision_index,
            "execution_steps": args.execution_steps,
            "model_load_seconds": model_load_seconds,
            "ensemble_seeds": list(ensemble.seeds),
            "expert_plan_success": bool(task.plan_success),
            "expert_task_success": adapter.get_success(),
            "expert_final_progress": adapter.get_task_progress(),
            "boundary": boundary_result,
            "ok": bool(
                boundary_result is not None
                and boundary_result["ok"]
                and task.plan_success
                and adapter.get_success()
            ),
        }
        _write_json(args.report, report)
        print(_json_text(report), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
