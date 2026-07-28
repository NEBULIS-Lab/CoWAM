#!/usr/bin/env python3
"""Run paired FastWAM top-1 and Learned-CoWAM receding-horizon branches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch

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
    temporary.write_text(_json_text(payload) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_text(payload: Any) -> str:
    return json.dumps(payload, indent=2, default=_json_default)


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


def _candidate_digest(candidates: tuple[Any, ...]) -> str:
    digest = hashlib.sha256()
    for candidate in candidates:
        digest.update(candidate.candidate_id.encode("utf-8"))
        digest.update(np.asarray(candidate.actions, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _head_frame(observation: Any) -> np.ndarray:
    payload = observation.sensors.get("head_camera")
    if not isinstance(payload, dict) or "rgb" not in payload:
        raise ValueError("RoboTwin observation does not contain head_camera.rgb")
    return np.asarray(payload["rgb"], dtype=np.uint8)


def _write_video(path: Path, frames: list[np.ndarray], *, fps: int = 10) -> None:
    if not frames:
        raise ValueError("Cannot write an empty execution video")
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


def _model_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sim_cfg_path": str(args.fastwam_root / "configs" / "sim_robotwin.yaml"),
        "sim_task": "robotwin_uncond_3cam_384_1e-4",
        "ckpt_setting": str(args.fastwam_checkpoint),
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


def _post_selection_audit(
    labels: tuple[Any, ...],
    learned_scores: dict[str, Any],
    *,
    baseline_candidate_id: str,
    selected_candidate_id: str | None,
) -> dict[str, Any]:
    """Summarize Oracle evidence produced after the learned decision is frozen."""
    from cowam.evaluation.oracle_selection import select_oracle_candidate

    label_by_id = {label.candidate_id: label for label in labels}
    if set(label_by_id) != set(learned_scores):
        raise ValueError("Oracle labels and learned scores must cover the same candidates")
    if baseline_candidate_id not in label_by_id:
        raise ValueError("Baseline candidate is missing from the Oracle audit")
    if selected_candidate_id is not None and selected_candidate_id not in label_by_id:
        raise ValueError("Selected candidate is missing from the Oracle audit")

    oracle_candidate_id = select_oracle_candidate(labels)
    oracle_label = label_by_id[oracle_candidate_id]
    baseline_label = label_by_id[baseline_candidate_id]
    selected_label = (
        label_by_id[selected_candidate_id]
        if selected_candidate_id is not None
        else None
    )
    selected_score = learned_scores.get(selected_candidate_id)
    uncertainty = [
        float(score.uncertainty)
        for score in learned_scores.values()
        if getattr(score, "uncertainty", None) is not None
    ]
    epistemic = [
        float(score.epistemic_uncertainty)
        for score in learned_scores.values()
        if getattr(score, "epistemic_uncertainty", None) is not None
    ]
    aleatoric = [
        float(score.aleatoric_uncertainty)
        for score in learned_scores.values()
        if getattr(score, "aleatoric_uncertainty", None) is not None
    ]
    coordination_opportunity = bool(
        not baseline_label.coordination_valid and oracle_label.coordination_valid
    )
    task_success_opportunity = bool(
        not baseline_label.task_success and oracle_label.task_success
    )
    return {
        "oracle_candidate_id": oracle_candidate_id,
        "oracle_coordination_valid": bool(oracle_label.coordination_valid),
        "oracle_task_success_in_horizon": bool(oracle_label.task_success),
        "oracle_progress_delta": float(oracle_label.progress_delta),
        "oracle_agreement": selected_candidate_id == oracle_candidate_id,
        "coordination_rescue_opportunity": coordination_opportunity,
        "task_success_rescue_opportunity": task_success_opportunity,
        "coordination_rescue_retained": bool(
            coordination_opportunity
            and selected_label is not None
            and selected_label.coordination_valid
        ),
        "task_success_rescue_retained": bool(
            task_success_opportunity
            and selected_label is not None
            and selected_label.task_success
        ),
        "coordination_valid_candidate_count": sum(
            bool(label.coordination_valid) for label in labels
        ),
        "task_success_candidate_count": sum(bool(label.task_success) for label in labels),
        "oracle_minus_selected_coordination_valid": (
            int(oracle_label.coordination_valid)
            - int(selected_label.coordination_valid)
            if selected_label is not None
            else None
        ),
        "oracle_minus_selected_task_success": (
            int(oracle_label.task_success) - int(selected_label.task_success)
            if selected_label is not None
            else None
        ),
        "oracle_progress_delta_minus_selected": (
            float(oracle_label.progress_delta - selected_label.progress_delta)
            if selected_label is not None
            else None
        ),
        "selected_uncertainty": (
            float(selected_score.uncertainty)
            if getattr(selected_score, "uncertainty", None) is not None
            else None
        ),
        "selected_epistemic_uncertainty": (
            float(selected_score.epistemic_uncertainty)
            if getattr(selected_score, "epistemic_uncertainty", None) is not None
            else None
        ),
        "selected_aleatoric_uncertainty": (
            float(selected_score.aleatoric_uncertainty)
            if getattr(selected_score, "aleatoric_uncertainty", None) is not None
            else None
        ),
        "candidate_uncertainty_mean": (
            float(np.mean(uncertainty)) if uncertainty else None
        ),
        "candidate_uncertainty_max": max(uncertainty) if uncertainty else None,
        "candidate_epistemic_uncertainty_mean": (
            float(np.mean(epistemic)) if epistemic else None
        ),
        "candidate_aleatoric_uncertainty_mean": (
            float(np.mean(aleatoric)) if aleatoric else None
        ),
    }


def _mean_present(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _run_branch(
    *,
    branch_name: str,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    policy: Any,
    ensemble: Any,
    selector: Any,
    spec: Any,
    output_dir: Path,
) -> dict[str, Any]:
    from cowam.coordination import OracleCoordinationLabeler
    from cowam.predictors import OraclePredictor
    from cowam.proposers import FastWAMProposer
    from cowam.schemas import to_jsonable

    if branch_name not in {"baseline", "learned"}:
        raise ValueError(f"Unsupported branch {branch_name!r}")
    branch_start_step = int(task.take_action_cnt)
    effective_limit = int(task.step_lim)
    if args.max_branch_steps is not None:
        effective_limit = min(effective_limit, branch_start_step + args.max_branch_steps)
    replans = []
    video_frames = [_head_frame(adapter.observe())]
    restore_errors = []
    intervention_count = 0
    fallback_count = 0
    rescue_count = 0
    harm_count = 0
    selected_invalid_count = 0
    consecutive_fallbacks = 0
    stop_reason = "step_limit"
    branch_start = time.perf_counter()

    while task.take_action_cnt < effective_limit and not adapter.get_success():
        replan_index = len(replans)
        replan_root = output_dir / "replans" / f"replan-{replan_index:03d}"
        observation = adapter.observe()
        initial_state = np.asarray(observation.state, dtype=np.float64)
        initial_progress = adapter.get_task_progress()
        _save_observation(replan_root / "observation.npz", observation)

        inference_start = time.perf_counter()
        candidate_seed = args.base_candidate_seed + replan_index * args.candidate_count
        candidates = FastWAMProposer(policy, base_seed=candidate_seed).propose(
            observation, count=args.candidate_count
        )
        proposal_seconds = time.perf_counter() - inference_start
        _save_candidates(replan_root / "candidates.npz", candidates)

        learned_scores, learned_diagnostics = ensemble.score(
            observation, candidates, task=args.task
        )
        shadow_decision = selector.select(
            candidates,
            learned_scores,
            current_state=observation.state,
        )
        decision = shadow_decision if branch_name == "learned" else None
        selected_id = (
            decision.selected_candidate_id
            if decision is not None and not decision.fallback_used
            else candidates[0].candidate_id
        )
        fallback_actions = ()
        if decision is not None and decision.fallback_used:
            selected_id = None
            fallback_actions = decision.fallback_actions

        selection_finalized_at = time.perf_counter()
        labeler = OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=initial_progress,
            initial_agent_states=adapter.get_agent_states(),
        )
        audit_start = time.perf_counter()
        futures = OraclePredictor(adapter).predict_batch(observation, candidates)
        labels = tuple(labeler.label(future) for future in futures)
        oracle_audit_seconds = time.perf_counter() - audit_start
        restored = np.asarray(adapter.observe().state, dtype=np.float64)
        restore_error = float(np.max(np.abs(restored - initial_state)))
        restore_errors.append(restore_error)
        label_by_id = {label.candidate_id: label for label in labels}
        baseline_id = candidates[0].candidate_id
        baseline_label = label_by_id[baseline_id]
        selected_label = label_by_id.get(selected_id) if selected_id is not None else None
        post_selection_audit = _post_selection_audit(
            labels,
            learned_scores,
            baseline_candidate_id=baseline_id,
            selected_candidate_id=selected_id,
        )
        intervention_count += selected_id not in {None, baseline_id}
        fallback_count += selected_id is None
        rescue_count += bool(
            selected_label is not None
            and not baseline_label.coordination_valid
            and selected_label.coordination_valid
        )
        harm_count += bool(
            selected_label is not None
            and baseline_label.coordination_valid
            and not selected_label.coordination_valid
        )
        selected_invalid_count += bool(
            selected_label is not None and not selected_label.coordination_valid
        )
        _write_json(replan_root / "learned_scores.json", shadow_decision.to_dict())
        _write_json(replan_root / "oracle_labels.json", [to_jsonable(label) for label in labels])
        if args.persist_oracle_futures:
            _write_json(
                replan_root / "oracle_futures.json",
                [to_jsonable(future) for future in futures],
            )

        execution = []
        if selected_id is None:
            consecutive_fallbacks += 1
            execution_actions = fallback_actions
        else:
            consecutive_fallbacks = 0
            selected = next(
                candidate for candidate in candidates if candidate.candidate_id == selected_id
            )
            execution_actions = selected.actions[: args.replan_steps]
        for action_index, action in enumerate(execution_actions):
            next_observation = adapter.step(action)
            video_frames.append(_head_frame(next_observation))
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
            "schema_version": "0.2.0",
            "branch": branch_name,
            "replan_index": replan_index,
            "policy_step_before": int(observation.step),
            "policy_step_after": int(task.take_action_cnt),
            "initial_progress": initial_progress,
            "progress_after": adapter.get_task_progress(),
            "task_success_after": adapter.get_success(),
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
            "candidate_digest": _candidate_digest(candidates),
            "candidate_seed_start": candidate_seed,
            "baseline_candidate_id": baseline_id,
            "selected_candidate_id": selected_id,
            "fallback_used": selected_id is None,
            "selection_reason": (
                shadow_decision.reason if branch_name == "learned" else "fastwam_top1"
            ),
            "selection_finalized_before_oracle_audit": selection_finalized_at <= audit_start,
            "baseline_coordination_valid": baseline_label.coordination_valid,
            "selected_coordination_valid": (
                selected_label.coordination_valid if selected_label is not None else None
            ),
            "baseline_task_success_in_horizon": baseline_label.task_success,
            "selected_task_success_in_horizon": (
                selected_label.task_success if selected_label is not None else None
            ),
            "proposal_seconds": proposal_seconds,
            "learned_latency_ms": learned_diagnostics["latency_ms"],
            "oracle_audit_seconds": oracle_audit_seconds,
            "oracle_audit_restore_state_max_abs": restore_error,
            "post_selection_oracle_audit": post_selection_audit,
            "executed_policy_steps": len(execution),
        }
        _write_json(replan_root / "execution.json", execution)
        _write_json(replan_root / "summary.json", summary)
        replans.append(summary)
        print(
            f"branch={branch_name} replan={replan_index} step={task.take_action_cnt} "
            f"selected={selected_id} fallback={selected_id is None} "
            f"success={adapter.get_success()}",
            flush=True,
        )
        if consecutive_fallbacks >= args.max_consecutive_fallbacks:
            stop_reason = "safe_stop_repeated_fallback"
            break

    if adapter.get_success():
        stop_reason = "task_success"
    elif task.take_action_cnt >= effective_limit:
        stop_reason = "step_limit"
    video_path = output_dir / "media" / f"{branch_name}.mp4"
    _write_video(video_path, video_frames, fps=args.video_fps)
    _write_npz(
        output_dir / "media" / "endpoint_frames.npz",
        first_rgb=video_frames[0],
        last_rgb=video_frames[-1],
    )
    audit_rows = [replan["post_selection_oracle_audit"] for replan in replans]
    coordination_opportunities = sum(
        row["coordination_rescue_opportunity"] for row in audit_rows
    )
    task_success_opportunities = sum(
        row["task_success_rescue_opportunity"] for row in audit_rows
    )
    coordination_retained = sum(
        row["coordination_rescue_retained"] for row in audit_rows
    )
    task_success_retained = sum(
        row["task_success_rescue_retained"] for row in audit_rows
    )
    return {
        "branch": branch_name,
        "start_step": branch_start_step,
        "effective_step_limit": effective_limit,
        "stop_reason": stop_reason,
        "task_success": adapter.get_success(),
        "completion_step": int(task.take_action_cnt) if adapter.get_success() else None,
        "final_step": int(task.take_action_cnt),
        "final_progress": adapter.get_task_progress(),
        "replan_count": len(replans),
        "intervention_count": intervention_count,
        "fallback_count": fallback_count,
        "rescue_count": rescue_count,
        "harm_count": harm_count,
        "selected_invalid_count": selected_invalid_count,
        "oracle_agreement_count": sum(row["oracle_agreement"] for row in audit_rows),
        "oracle_agreement_rate": (
            float(np.mean([row["oracle_agreement"] for row in audit_rows]))
            if audit_rows
            else None
        ),
        "oracle_coordination_rescue_opportunity_count": coordination_opportunities,
        "oracle_task_success_rescue_opportunity_count": task_success_opportunities,
        "coordination_rescue_retained_count": coordination_retained,
        "task_success_rescue_retained_count": task_success_retained,
        "coordination_oracle_gain_retained": (
            coordination_retained / coordination_opportunities
            if coordination_opportunities
            else None
        ),
        "task_success_oracle_gain_retained": (
            task_success_retained / task_success_opportunities
            if task_success_opportunities
            else None
        ),
        "mean_selected_uncertainty": _mean_present(
            [row["selected_uncertainty"] for row in audit_rows]
        ),
        "mean_selected_epistemic_uncertainty": _mean_present(
            [row["selected_epistemic_uncertainty"] for row in audit_rows]
        ),
        "mean_selected_aleatoric_uncertainty": _mean_present(
            [row["selected_aleatoric_uncertainty"] for row in audit_rows]
        ),
        "mean_candidate_uncertainty": _mean_present(
            [row["candidate_uncertainty_mean"] for row in audit_rows]
        ),
        "mean_oracle_progress_delta_minus_selected": _mean_present(
            [row["oracle_progress_delta_minus_selected"] for row in audit_rows]
        ),
        "max_oracle_audit_restore_state_abs": max(restore_errors, default=0.0),
        "mean_learned_latency_ms": float(
            np.mean([replan["learned_latency_ms"] for replan in replans])
        ),
        "video": str(video_path),
        "video_frame_count": len(video_frames),
        "wall_seconds": time.perf_counter() - branch_start,
        "replans": replans,
        "ok": bool(
            replans
            and max(restore_errors, default=0.0) <= args.state_tolerance
            and all(item["selection_finalized_before_oracle_audit"] for item in replans)
            and video_path.is_file()
        ),
    }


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
    parser.add_argument("--task", choices=tuple(PILOT_INSTRUCTIONS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=24)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--max-branch-steps", type=int, default=160)
    parser.add_argument("--max-consecutive-fallbacks", type=int, default=3)
    parser.add_argument("--state-tolerance", type=float, default=1e-6)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument("--persist-oracle-futures", action="store_true")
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
    if args.candidate_count < 2:
        parser.error("candidate count must be at least two")
    if not 0 < args.replan_steps <= args.action_horizon:
        parser.error("replan steps must satisfy 0 < replan <= action horizon")
    if args.max_branch_steps is not None and args.max_branch_steps <= 0:
        parser.error("max branch steps must be positive")
    if args.max_consecutive_fallbacks <= 0:
        parser.error("max consecutive fallbacks must be positive")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.coordination import PilotProgressEvaluator, load_pilot_coordination_specs
    from cowam.environments import RoboTwinAdapter, load_robotwin_task
    from cowam.learned.runtime import LearnedCoWAMEnsemble, SafeLearnedSelector

    device = torch.device(args.device)
    model_load_start = time.perf_counter()
    policy = get_model(_model_args(args))
    ensemble = LearnedCoWAMEnsemble(
        visual_encoder_dir=args.visual_encoder_dir,
        evaluation_reports=args.evaluation_reports,
        normalization_path=args.normalization,
        device=device,
    )
    model_load_seconds = time.perf_counter() - model_load_start
    specs = load_pilot_coordination_specs(args.coordination_config)
    spec = specs[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=PILOT_INSTRUCTIONS[args.task],
    )
    try:
        progress = PilotProgressEvaluator.from_task(args.task, task)
        adapter = RoboTwinAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-learned-closed-loop",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=progress,
        )
        selector = SafeLearnedSelector()
        initial_observation = adapter.observe()
        initial_state = np.asarray(initial_observation.state, dtype=np.float64)
        initial_images = {
            key: np.asarray(value["rgb"])
            for key, value in initial_observation.sensors.items()
            if isinstance(value, dict) and "rgb" in value
        }
        initial_snapshot = adapter.snapshot()
        baseline = _run_branch(
            branch_name="baseline",
            args=args,
            adapter=adapter,
            task=task,
            policy=policy,
            ensemble=ensemble,
            selector=selector,
            spec=spec,
            output_dir=args.output_dir / "baseline",
        )
        adapter.restore(initial_snapshot)
        restored_observation = adapter.observe()
        between_branch_state_error = float(
            np.max(np.abs(np.asarray(restored_observation.state) - initial_state))
        )
        between_branch_images_equal = bool(
            initial_images
            and all(
                np.array_equal(restored_observation.sensors[key]["rgb"], image)
                for key, image in initial_images.items()
            )
        )
        learned = _run_branch(
            branch_name="learned",
            args=args,
            adapter=adapter,
            task=task,
            policy=policy,
            ensemble=ensemble,
            selector=selector,
            spec=spec,
            output_dir=args.output_dir / "learned",
        )
        first_pool_equal = bool(
            baseline["replans"][0]["candidate_digest"]
            == learned["replans"][0]["candidate_digest"]
        )
        completion_step_gain = None
        if baseline["completion_step"] is not None and learned["completion_step"] is not None:
            completion_step_gain = baseline["completion_step"] - learned["completion_step"]
        report = {
            "schema_version": "0.2.0",
            "experiment_id": "E3-Learned-CoWAM-paired-closed-loop",
            "evidence_scope": "natural_fastwam_candidates",
            "task": args.task,
            "seed": args.seed,
            "candidate_count": args.candidate_count,
            "action_horizon": args.action_horizon,
            "replan_steps": args.replan_steps,
            "ensemble_seeds": list(ensemble.seeds),
            "model_load_seconds": model_load_seconds,
            "selection_protocol": {
                "future_source": "learned_only",
                "oracle_audit_timing": "after_selection_finalized",
                "safe_fallback": "hold_one_step_then_reobserve",
                "maximum_consecutive_fallbacks": args.max_consecutive_fallbacks,
            },
            "between_branch_restore_state_max_abs": between_branch_state_error,
            "between_branch_all_cameras_equal": between_branch_images_equal,
            "first_candidate_pool_equal": first_pool_equal,
            "baseline": baseline,
            "learned": learned,
            "task_success_delta": int(learned["task_success"])
            - int(baseline["task_success"]),
            "completion_step_gain": completion_step_gain,
            "ok": bool(
                baseline["ok"]
                and learned["ok"]
                and between_branch_state_error <= args.state_tolerance
                and between_branch_images_equal
                and first_pool_equal
            ),
        }
        _write_json(args.report, report)
        print(_json_text(report), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
