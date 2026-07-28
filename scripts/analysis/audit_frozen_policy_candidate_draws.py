#!/usr/bin/env python3
"""Audit larger natural FastWAM draws on persisted policy decision states."""

from __future__ import annotations

import argparse
import json
import os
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


def _write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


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


def _load_observation(replan_dir: Path) -> tuple[Any, dict[str, Any]]:
    from cowam.schemas import Observation

    decision = json.loads((replan_dir / "decision_state.json").read_text(encoding="utf-8"))
    with np.load(replan_dir / "observation.npz", allow_pickle=False) as archive:
        state = np.asarray(archive["state"], dtype=np.float32)
        instruction = str(np.asarray(archive["instruction"]).item())
        sensors = {
            key.removesuffix("_rgb"): {"rgb": np.asarray(archive[key]).copy()}
            for key in archive.files
            if key.endswith("_rgb")
        }

    decision_state = np.asarray(decision["state"], dtype=np.float32)
    if state.shape != decision_state.shape or not np.array_equal(state, decision_state):
        raise ValueError(f"NPZ/decision state mismatch in {replan_dir}")
    if instruction != str(decision["instruction"]):
        raise ValueError(f"NPZ/decision instruction mismatch in {replan_dir}")
    required_cameras = {"head_camera", "left_camera", "right_camera"}
    if missing := required_cameras - set(sensors):
        raise ValueError(f"Missing frozen cameras in {replan_dir}: {sorted(missing)}")

    return (
        Observation(
            episode_id=str(decision["episode_id"]),
            step=int(decision["policy_step"]),
            instruction=instruction,
            state=tuple(float(value) for value in state),
            sensors=sensors,
            metadata={"source_replan_dir": str(replan_dir)},
        ),
        decision,
    )


def _compare_frozen_prefix(
    candidates: tuple[Any, ...],
    frozen_path: Path,
) -> dict[str, Any]:
    with np.load(frozen_path, allow_pickle=False) as archive:
        expected_actions = np.asarray(archive["actions"], dtype=np.float32)
        expected_ids = [str(value) for value in archive["candidate_ids"].tolist()]
        expected_seeds = np.asarray(archive["generation_seeds"], dtype=np.int64)
    count = len(expected_actions)
    if len(candidates) < count:
        raise ValueError(f"Generated {len(candidates)} candidates for a frozen prefix of {count}")
    actual_actions = np.asarray(
        [candidate.actions for candidate in candidates[:count]],
        dtype=np.float32,
    )
    if actual_actions.shape != expected_actions.shape:
        raise ValueError(
            f"Generated/frozen action shapes differ: {actual_actions.shape} vs "
            f"{expected_actions.shape}"
        )
    actual_ids = [candidate.candidate_id for candidate in candidates[:count]]
    actual_seeds = np.asarray(
        [
            candidate.generation_seed if candidate.generation_seed is not None else -1
            for candidate in candidates[:count]
        ],
        dtype=np.int64,
    )
    return {
        "frozen_candidate_count": count,
        "candidate_ids_match": actual_ids == expected_ids,
        "generation_seeds_match": bool(np.array_equal(actual_seeds, expected_seeds)),
        "actions_max_abs": float(np.max(np.abs(actual_actions - expected_actions))),
    }


def _event_signature_summary(
    actions: np.ndarray,
    *,
    initial_state: tuple[float, ...],
    action_spec: Any,
    gripper_open_threshold: float,
) -> dict[str, Any]:
    array = np.asarray(actions, dtype=np.float64)
    initial = np.asarray(initial_state, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] != action_spec.dimension:
        raise ValueError("Candidate actions must have shape [K,T,D]")
    if initial.shape != (action_spec.dimension,):
        raise ValueError("Initial state does not match the action specification")

    gripper_names: list[str] = []
    gripper_indices: list[int] = []
    offset = 0
    for agent in action_spec.agents:
        if agent.gripper_dof == 1:
            gripper_names.append(agent.name)
            gripper_indices.append(offset + agent.arm_dof)
        offset += agent.dimension
    if not gripper_indices:
        return {
            "gripper_names": [],
            "joint_unique_pattern_count": 0,
            "joint_unique_transition_signature_count": 0,
            "transition_signatures": [],
        }

    patterns = array[:, :, gripper_indices] > gripper_open_threshold
    initial_pattern = initial[np.asarray(gripper_indices)] > gripper_open_threshold
    full_patterns = np.concatenate(
        (
            np.broadcast_to(initial_pattern, (len(array), 1, len(gripper_indices))),
            patterns,
        ),
        axis=1,
    )
    pattern_signatures = [tuple(bool(value) for value in row.reshape(-1)) for row in full_patterns]
    transition_signatures: list[dict[str, int | None]] = []
    transition_tuples: list[tuple[int | None, ...]] = []
    for candidate_pattern in patterns:
        signature: list[int | None] = []
        for gripper_index, reference in enumerate(initial_pattern):
            sequence = candidate_pattern[:, gripper_index]
            signature.append(
                next(
                    (
                        step
                        for step, is_open in enumerate(sequence)
                        if bool(is_open) != bool(reference)
                    ),
                    None,
                )
            )
        transition_tuples.append(tuple(signature))
        transition_signatures.append(dict(zip(gripper_names, signature, strict=True)))
    return {
        "gripper_names": gripper_names,
        "joint_unique_pattern_count": len(set(pattern_signatures)),
        "joint_unique_transition_signature_count": len(set(transition_tuples)),
        "transition_signatures": transition_signatures,
    }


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


def _event_gain(
    reference_diversity: dict[str, Any],
    candidate_diversity: dict[str, Any],
    reference_events: dict[str, Any],
    candidate_events: dict[str, Any],
) -> dict[str, Any]:
    agents = tuple(reference_diversity["gripper"])
    transition_delta = {
        agent: (
            candidate_diversity["gripper"][agent]["unique_transition_step_count"]
            - reference_diversity["gripper"][agent]["unique_transition_step_count"]
        )
        for agent in agents
    }
    pattern_delta = {
        agent: (
            candidate_diversity["gripper"][agent]["unique_pattern_count"]
            - reference_diversity["gripper"][agent]["unique_pattern_count"]
        )
        for agent in agents
    }
    joint_pattern_delta = (
        candidate_events["joint_unique_pattern_count"]
        - reference_events["joint_unique_pattern_count"]
    )
    joint_transition_delta = (
        candidate_events["joint_unique_transition_signature_count"]
        - reference_events["joint_unique_transition_signature_count"]
    )
    return {
        "gripper_unique_transition_step_count": transition_delta,
        "gripper_unique_pattern_count": pattern_delta,
        "joint_unique_pattern_count": joint_pattern_delta,
        "joint_unique_transition_signature_count": joint_transition_delta,
        "any_positive": bool(
            any(value > 0 for value in transition_delta.values())
            or any(value > 0 for value in pattern_delta.values())
            or joint_pattern_delta > 0
            or joint_transition_delta > 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--source-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--draw-count", type=int, default=16)
    parser.add_argument("--selected-count", type=int, default=4)
    parser.add_argument("--base-candidate-seed", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=24)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--event-weight", type=float, default=0.1)
    parser.add_argument("--gripper-open-threshold", type=float, default=0.8)
    parser.add_argument("--reproduction-tolerance", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    for name in (
        "fastwam_root",
        "model_base_path",
        "cowam_root",
        "checkpoint",
        "dataset_stats",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.source_runs = tuple(path.expanduser().resolve() for path in args.source_runs)
    if not 2 <= args.selected_count <= args.draw_count:
        parser.error("candidate counts must satisfy 2 <= selected <= draw")
    if args.action_horizon <= 0 or args.num_inference_steps <= 0:
        parser.error("action horizon and inference steps must be positive")
    if not 0 < args.replan_steps <= args.action_horizon:
        parser.error("replan steps must satisfy 0 < replan <= action horizon")
    if args.event_weight < 0.0 or not np.isfinite(args.event_weight):
        parser.error("event weight must be finite and non-negative")
    if not np.isfinite(args.gripper_open_threshold):
        parser.error("gripper threshold must be finite")
    if args.reproduction_tolerance < 0.0 or not np.isfinite(args.reproduction_tolerance):
        parser.error("reproduction tolerance must be finite and non-negative")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.evaluation.diversity import summarize_candidate_actions
    from cowam.evaluation.selection_audit import compare_candidate_selection
    from cowam.proposers import FastWAMProposer, select_diverse_candidates

    source_specs = []
    for source_run in args.source_runs:
        metrics = json.loads((source_run / "metrics.json").read_text(encoding="utf-8"))
        meta = json.loads((source_run / "meta.json").read_text(encoding="utf-8"))
        replan_root = source_run / "artifacts" / "replans"
        replan_dirs = sorted(path for path in replan_root.glob("replan-*") if path.is_dir())
        if not replan_dirs:
            raise ValueError(f"No persisted replans under {replan_root}")
        source_specs.append(
            {
                "path": source_run,
                "run_id": str(meta["run_id"]),
                "task": str(metrics["task"]),
                "environment_seed": int(metrics["seed"]),
                "replan_dirs": replan_dirs,
            }
        )
    if len({spec["task"] for spec in source_specs}) != 1:
        raise ValueError("All source runs must use the same task")

    load_start = time.perf_counter()
    policy = get_model(_model_args(args))
    model_load_seconds = time.perf_counter() - load_start
    audit_start = time.perf_counter()
    state_summaries = []
    for source in source_specs:
        for replan_dir in source["replan_dirs"]:
            replan_index = int(replan_dir.name.removeprefix("replan-"))
            observation, decision = _load_observation(replan_dir)
            inference_start = time.perf_counter()
            draws = FastWAMProposer(
                policy,
                base_seed=args.base_candidate_seed,
            ).propose(observation, args.draw_count)
            inference_seconds = time.perf_counter() - inference_start
            selection = select_diverse_candidates(
                draws,
                count=args.selected_count,
                initial_state=observation.state,
                event_weight=args.event_weight,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            prefix = draws[: args.selected_count]
            selected = selection.selected_candidates
            draw_actions = np.asarray([candidate.actions for candidate in draws])
            prefix_actions = draw_actions[: args.selected_count]
            selected_actions = np.asarray([candidate.actions for candidate in selected])
            draw_diversity = summarize_candidate_actions(
                draw_actions,
                initial_state=observation.state,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            prefix_diversity = summarize_candidate_actions(
                prefix_actions,
                initial_state=observation.state,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            selected_diversity = summarize_candidate_actions(
                selected_actions,
                initial_state=observation.state,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            draw_events = _event_signature_summary(
                draw_actions,
                initial_state=observation.state,
                action_spec=draws[0].action_spec,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            prefix_events = _event_signature_summary(
                prefix_actions,
                initial_state=observation.state,
                action_spec=draws[0].action_spec,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            selected_events = _event_signature_summary(
                selected_actions,
                initial_state=observation.state,
                action_spec=draws[0].action_spec,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            draw_gain = _event_gain(
                prefix_diversity,
                draw_diversity,
                prefix_events,
                draw_events,
            )
            selected_gain = _event_gain(
                prefix_diversity,
                selected_diversity,
                prefix_events,
                selected_events,
            )
            comparison = compare_candidate_selection(
                draw_actions,
                selected_indices=selection.selected_indices,
                initial_state=observation.state,
                event_weight=args.event_weight,
                gripper_open_threshold=args.gripper_open_threshold,
            )
            reproduction = _compare_frozen_prefix(
                draws,
                replan_dir / "natural_candidates.npz",
            )
            state_id = f"{source['run_id']}/replan-{replan_index:03d}"
            output_state = (
                args.output_dir
                / "states"
                / source["run_id"]
                / f"replan-{replan_index:03d}"
            )
            _save_candidates(output_state / "draw_candidates.npz", draws)
            _save_candidates(output_state / "prefix_candidates.npz", prefix)
            _save_candidates(output_state / "selected_candidates.npz", selected)
            summary = {
                "schema_version": "0.1.0",
                "state_id": state_id,
                "source_run": str(source["path"]),
                "source_run_id": source["run_id"],
                "environment_seed": source["environment_seed"],
                "replan_index": replan_index,
                "policy_step": int(decision["policy_step"]),
                "draw_count": len(draws),
                "selected_count": len(selected),
                "candidate_seeds": [candidate.generation_seed for candidate in draws],
                "inference_seconds": inference_seconds,
                "frozen_prefix_reproduction": reproduction,
                "selection_manifest": selection.manifest(),
                "selection_comparison": comparison,
                "diversity": {
                    "prefix": prefix_diversity,
                    "draw": draw_diversity,
                    "selected": selected_diversity,
                },
                "event_signatures": {
                    "prefix": prefix_events,
                    "draw": draw_events,
                    "selected": selected_events,
                },
                "event_gain": {
                    "draw_vs_prefix": draw_gain,
                    "selected_vs_prefix": selected_gain,
                },
            }
            summary["ok"] = bool(
                reproduction["candidate_ids_match"]
                and reproduction["generation_seeds_match"]
                and reproduction["actions_max_abs"] <= args.reproduction_tolerance
                and selection.selected_indices[0] == 0
                and len(draws) == args.draw_count
                and len(selected) == args.selected_count
            )
            _write_json(output_state / "summary.json", summary)
            state_summaries.append(summary)
            print(
                f"state={state_id} exact={summary['ok']} "
                f"draw_event_gain={draw_gain['any_positive']} "
                f"selected_event_gain={selected_gain['any_positive']}",
                flush=True,
            )

    agents = tuple(state_summaries[0]["diversity"]["prefix"]["gripper"])
    draw_agent_gain_counts = {
        agent: sum(
            summary["event_gain"]["draw_vs_prefix"][
                "gripper_unique_transition_step_count"
            ][agent]
            > 0
            for summary in state_summaries
        )
        for agent in agents
    }
    selected_agent_gain_counts = {
        agent: sum(
            summary["event_gain"]["selected_vs_prefix"][
                "gripper_unique_transition_step_count"
            ][agent]
            > 0
            for summary in state_summaries
        )
        for agent in agents
    }
    minimum_distance_gains = [
        summary["selection_comparison"]["delta"]["selection_distance"]["min"]
        for summary in state_summaries
    ]
    minimum_distance_relative_gains = []
    for summary in state_summaries:
        distances = summary["selection_comparison"]["selection_distance"]
        prefix_min = distances["prefix"]["min"]
        if prefix_min > 0.0:
            minimum_distance_relative_gains.append(
                (distances["selected"]["min"] - prefix_min) / prefix_min
            )

    aggregate = {
        "state_count": len(state_summaries),
        "frozen_prefix_exact_count": sum(summary["ok"] for summary in state_summaries),
        "frozen_prefix_actions_max_abs": max(
            summary["frozen_prefix_reproduction"]["actions_max_abs"]
            for summary in state_summaries
        ),
        "draw_event_gain_state_count": sum(
            summary["event_gain"]["draw_vs_prefix"]["any_positive"]
            for summary in state_summaries
        ),
        "selected_event_gain_state_count": sum(
            summary["event_gain"]["selected_vs_prefix"]["any_positive"]
            for summary in state_summaries
        ),
        "draw_transition_gain_state_count_by_agent": draw_agent_gain_counts,
        "selected_transition_gain_state_count_by_agent": selected_agent_gain_counts,
        "mean_minimum_distance_gain": float(np.mean(minimum_distance_gains)),
        "mean_minimum_distance_relative_gain": (
            float(np.mean(minimum_distance_relative_gains))
            if minimum_distance_relative_gains
            else None
        ),
    }
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "E0-frozen-policy-natural-draw-audit",
        "task": source_specs[0]["task"],
        "source_runs": [
            {
                "run_id": source["run_id"],
                "path": str(source["path"]),
                "environment_seed": source["environment_seed"],
                "state_count": len(source["replan_dirs"]),
            }
            for source in source_specs
        ],
        "evidence_scope": "natural_candidate_distribution",
        "oracle_free": True,
        "simulator_free": True,
        "natural_candidate_source": True,
        "gate_a_outcome_eligible": False,
        "draw_count": args.draw_count,
        "selected_count": args.selected_count,
        "base_candidate_seed": args.base_candidate_seed,
        "action_horizon": args.action_horizon,
        "replan_steps": args.replan_steps,
        "num_inference_steps": args.num_inference_steps,
        "event_weight": args.event_weight,
        "gripper_open_threshold": args.gripper_open_threshold,
        "reproduction_tolerance": args.reproduction_tolerance,
        "model_load_seconds": model_load_seconds,
        "audit_wall_seconds": time.perf_counter() - audit_start,
        "aggregate": aggregate,
        "states": state_summaries,
    }
    report["ok"] = bool(
        state_summaries
        and aggregate["frozen_prefix_exact_count"] == len(state_summaries)
    )
    _write_json(args.report, report)
    print(json.dumps({"ok": report["ok"], "aggregate": aggregate}, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
