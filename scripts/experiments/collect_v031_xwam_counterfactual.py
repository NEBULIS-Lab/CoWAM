#!/usr/bin/env python3
"""Collect paired X-WAM futures and simulator labels at frozen v0.3.1 boundaries."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.experiments.collect_v031_counterfactual import (  # noqa: E402
    _control_summary,
    _pose_payload,
    _save_observation,
    _write_json,
)


def _label_summary(labels: tuple[Any, ...]) -> dict[str, Any]:
    failure_counts: dict[str, int] = {}
    for label in labels:
        for failure in label.failure_modes:
            failure_counts[failure.value] = failure_counts.get(failure.value, 0) + 1
    return {
        "candidate_count": len(labels),
        "jointly_valid_count": sum(label.coordination_valid for label in labels),
        "task_success_count": sum(label.task_success for label in labels),
        "non_collision_failure_count": sum(
            not label.coordination_valid and label.collision_free for label in labels
        ),
        "failure_mode_counts": failure_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--xwam-cache-root", type=Path, required=True)
    parser.add_argument("--xwam-timeout-seconds", type=float, default=21600.0)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--unlock-heldout", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "protocol_config",
        "collection_config",
        "coordination_config",
        "robotwin_root",
        "xwam_cache_root",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    from cowam.camera_setup import apply_static_camera_pose_overrides
    from cowam.coordination.v031 import (
        V031OracleCoordinationLabeler,
        V031ProgressEvaluator,
        install_v031_object_aliases,
        load_v031_coordination_specs,
    )
    from cowam.data.v031_xwam import (
        V031_XWAM_COLLECTION_MODE,
        requires_xwam_expert_phase_observation_sync,
        requires_xwam_initial_snapshot_roundtrip,
    )
    from cowam.environments import RoboTwinEEAdapter, load_robotwin_task
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.predictors import OraclePredictor
    from cowam.protocol import load_protocol, protocol_digest
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import XWAMProposalProvider
    from cowam.xwam_runtime import XWAMRPCClient, save_candidate_pool

    protocol = load_protocol(args.protocol_config)
    digest = protocol_digest(args.protocol_config)
    collection = json.loads(args.collection_config.read_text(encoding="utf-8"))
    if digest != collection["protocol_sha256_at_freeze"]:
        raise ValueError("Collection config protocol digest does not match the active protocol")
    assignments = tuple(collection["development_assignments"]) + (
        tuple(collection["heldout_assignments"]) if args.unlock_heldout else ()
    )
    matches = [
        row
        for row in assignments
        if row["task"] == args.task and int(row["seed"]) == args.seed
    ]
    if len(matches) != 1:
        parser.error("Task/seed is not one registered and currently released assignment")
    assignment = matches[0]
    if assignment["dataset_split"] == "test" and not args.unlock_heldout:
        parser.error("Held-out X-WAM collection is locked until calibration freezes")
    indices_by_task = collection["decision_indices_by_task"]
    requested_indices = {int(index) for index in indices_by_task[args.task]}
    if len(requested_indices) != 4:
        raise ValueError("X-WAM collection requires exactly four frozen boundaries")

    proposer = protocol["proposers"]["xwam"]
    endpoint = args.endpoint or str(proposer["runtime_endpoint"])
    namespace = (
        f"{digest[:16]}-{proposer['checkpoint_revision'][:12]}-"
        f"{proposer['base_revision'][:12]}"
    )
    provider = XWAMProposalProvider(
        XWAMRPCClient(endpoint, timeout_seconds=args.xwam_timeout_seconds),
        cache_root=args.xwam_cache_root,
        cache_namespace=namespace,
    )
    health = provider.client.health()
    if health.get("state") != "ready":
        raise RuntimeError(f"X-WAM service is not ready: {health}")

    specs = load_v031_coordination_specs(args.coordination_config)
    spec = specs[args.task]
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
        adapter = RoboTwinEEAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-v031-xwam-collection",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=V031ProgressEvaluator.from_task(args.task, task),
        )
        initialization_required = requires_xwam_initial_snapshot_roundtrip(
            collection, task=args.task, seed=args.seed
        )
        expert_initialization = {
            "required": initialization_required,
            "applied": False,
            "amendment_id": None,
            "restore_state_max_abs": None,
            "state_restored_within_tolerance": not initialization_required,
            "rgb_cameras_restored_exactly": not initialization_required,
            "passed": not initialization_required,
        }
        if initialization_required:
            initial = adapter.observe()
            initial_state = np.asarray(initial.state, dtype=np.float64)
            initial_images = {
                name: np.asarray(payload["rgb"]).copy()
                for name, payload in initial.sensors.items()
                if isinstance(payload, dict) and "rgb" in payload
            }
            adapter.get_task_progress()
            adapter.get_object_states()
            adapter.get_agent_states()
            initial_snapshot = adapter.snapshot()
            adapter.restore(initial_snapshot)
            restored = adapter.observe()
            restore_state_max_abs = float(
                np.max(
                    np.abs(
                        np.asarray(restored.state, dtype=np.float64) - initial_state
                    )
                )
            )
            cameras_restored = bool(initial_images) and all(
                name in restored.sensors
                and np.array_equal(restored.sensors[name]["rgb"], image)
                for name, image in initial_images.items()
            )
            state_restored = restore_state_max_abs <= float(
                protocol["runtime"]["state_tolerance"]
            )
            amendment = collection["execution_reliability_amendment"]
            expert_initialization = {
                "required": True,
                "applied": True,
                "amendment_id": amendment["amendment_id"],
                "restore_state_max_abs": restore_state_max_abs,
                "state_restored_within_tolerance": state_restored,
                "rgb_cameras_restored_exactly": cameras_restored,
                "passed": state_restored and cameras_restored,
            }
            if not expert_initialization["passed"]:
                raise RuntimeError(
                    "A9 expert initialization snapshot roundtrip did not restore exactly"
                )
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        original_move = task.move
        phase_sync_required = requires_xwam_expert_phase_observation_sync(
            collection, task=args.task, seed=args.seed
        )
        phase_sync_count = 0

        def synchronized_move(*move_args: Any, **move_kwargs: Any) -> Any:
            nonlocal phase_sync_count
            result = original_move(*move_args, **move_kwargs)
            if phase_sync_required:
                adapter.observe()
                adapter.get_task_progress()
                adapter.get_object_states()
                adapter.get_agent_states()
                phase_sync_count += 1
            return result

        if phase_sync_required:
            task.move = synchronized_move
        boundaries: list[dict[str, Any]] = []
        scans: list[dict[str, Any]] = []
        all_labels: list[Any] = []
        deferred_scans: list[tuple[dict[str, Any], Any]] = []

        def record_boundary(
            decision_index: int,
            primitive_kind: str,
            control: dict[str, Any],
        ) -> dict[str, Any]:
            boundary = {
                "decision_index": decision_index,
                "primitive_kind": primitive_kind,
                "control": control,
                "selected_for_scan": decision_index in requested_indices,
                "expert_progress_before": adapter.get_task_progress(),
            }
            boundaries.append(boundary)
            if boundary["selected_for_scan"]:
                deferred_scans.append((boundary, adapter.snapshot()))
            return boundary

        def scan_boundary(
            boundary: dict[str, Any],
            snapshot: Any,
        ) -> dict[str, Any]:
            adapter.restore(snapshot)
            decision_index = int(boundary["decision_index"])
            primitive_kind = str(boundary["primitive_kind"])
            control = dict(boundary["control"])

            state_root = args.output_dir / "states" / f"decision-{decision_index:02d}"
            adapter.episode_id = (
                f"{args.task}-seed-{args.seed}-xwam-decision-{decision_index}"
            )
            observation = adapter.observe()
            initial_qpos = np.asarray(observation.state, dtype=np.float64)
            initial_progress = adapter.get_task_progress()
            initial_contacts = adapter.get_contacts()
            initial_objects = adapter.get_object_states()
            initial_agents = adapter.get_agent_states()
            _save_observation(state_root / "observation.npz", observation)
            _write_json(
                state_root / "decision_state.json",
                to_jsonable(
                    {
                        "schema_version": "0.3.1",
                        "collection_id": collection["collection_id"],
                        "source": "xwam",
                        "protocol_sha256": digest,
                        "dataset_split": assignment["dataset_split"],
                        "episode_id": observation.episode_id,
                        "decision_index": decision_index,
                        "step": observation.step,
                        "state": observation.state,
                        "instruction": observation.instruction,
                        "progress": initial_progress,
                        "agent_states": initial_agents,
                        "object_states": initial_objects,
                        "contacts": initial_contacts,
                    }
                ),
            )

            proposal_start = time.perf_counter()
            proposal = provider.propose(
                task.get_obs(),
                prompt=protocol["instructions"][args.task],
                task_index=list(protocol["tasks"]).index(args.task),
                episode_seed=args.seed,
                replan_index=decision_index,
                count=int(proposer["sample_count"]),
            )
            proposal_seconds = time.perf_counter() - proposal_start
            paired_manifest = save_candidate_pool(state_root, proposal.pool)
            labeler = V031OracleCoordinationLabeler(
                spec,
                initial_contacts=initial_contacts,
                initial_object_states=initial_objects,
                initial_progress=initial_progress,
                initial_agent_states=initial_agents,
            )
            rollout_start = time.perf_counter()
            futures = OraclePredictor(adapter).predict_batch_resilient(
                observation,
                proposal.pool.candidates,
                execution_exceptions=(
                    RuntimeError,
                    ValueError,
                    AssertionError,
                    IndexError,
                ),
            )
            labels = tuple(labeler.label(future) for future in futures)
            rollout_seconds = time.perf_counter() - rollout_start
            restored_qpos = np.asarray(adapter.observe().state, dtype=np.float64)
            restore_max_abs = float(np.max(np.abs(restored_qpos - initial_qpos)))
            candidate_ids = tuple(
                candidate.candidate_id for candidate in proposal.pool.candidates
            )
            if tuple(future.candidate_id for future in futures) != candidate_ids:
                raise RuntimeError("X-WAM candidate/future identity changed during rollout")
            if tuple(label.candidate_id for label in labels) != candidate_ids:
                raise RuntimeError("X-WAM candidate/label identity changed during labeling")

            relative_actions = [sample.relative_actions for sample in proposal.pool.samples]
            pairwise_mean_abs = [
                float(np.mean(np.abs(relative_actions[left] - relative_actions[right])))
                for left in range(len(relative_actions))
                for right in range(left + 1, len(relative_actions))
            ]
            _write_json(
                state_root / "candidate_manifest.json",
                {
                    "schema_version": "0.3.1",
                    "collection_id": collection["collection_id"],
                    "pool_origin": "natural_xwam_v031",
                    "synthetic": False,
                    "proposal": proposal.manifest(),
                    "paired_manifest": paired_manifest,
                    "candidate_ids": list(candidate_ids),
                },
            )
            _write_json(
                state_root / "labels.json",
                [to_jsonable(label) for label in labels],
            )
            _write_json(
                state_root / "futures.json",
                [to_jsonable(future) for future in futures],
            )
            summary = {
                "schema_version": "0.3.1",
                "collection_id": collection["collection_id"],
                "source": "xwam",
                "task": args.task,
                "seed": args.seed,
                "dataset_split": assignment["dataset_split"],
                "decision_index": decision_index,
                "episode_id": observation.episode_id,
                "primitive_kind": primitive_kind,
                "control": control,
                "candidate_count": len(candidate_ids),
                "candidate_ids": list(candidate_ids),
                "generation_seeds": list(proposal.generation_seeds),
                "pool_digest_sha256": proposal.pool_digest,
                "cache_hit": proposal.cache_hit,
                "pairwise_relative_action_mean_abs": pairwise_mean_abs,
                "baseline_candidate_id": candidate_ids[0],
                "oracle_candidate_id": select_oracle_candidate(labels),
                "initial_progress": initial_progress,
                "expert_progress_before": boundary["expert_progress_before"],
                "expert_progress_after": boundary.get("expert_progress_after"),
                "expert_success_after": boundary.get("expert_success_after"),
                "restore_state_max_abs": restore_max_abs,
                "proposal_seconds": proposal_seconds,
                "generation_seconds": proposal.generation_seconds,
                "oracle_rollout_seconds": rollout_seconds,
                "candidate_execution_failure_count": sum(
                    bool(future.metadata.get("execution_failed"))
                    for future in futures
                ),
                "pool": _label_summary(labels),
                "ok": bool(
                    restore_max_abs <= float(protocol["runtime"]["state_tolerance"])
                    and len(labels) == int(proposer["sample_count"])
                    and pairwise_mean_abs
                    and min(pairwise_mean_abs) > 0.0
                ),
            }
            _write_json(state_root / "summary.json", summary)
            scans.append(summary)
            all_labels.extend(labels)
            print(
                f"xwam scan task={args.task} seed={args.seed} decision={decision_index} "
                f"valid={summary['pool']['jointly_valid_count']}/{len(labels)} "
                f"cache_hit={proposal.cache_hit}",
                flush=True,
            )
            return summary

        def finish_boundary(boundary: dict[str, Any]) -> None:
            boundary["expert_progress_after"] = adapter.get_task_progress()
            boundary["expert_success_after"] = adapter.get_success()

        def capture_then_execute(
            control_sequence: dict[str, Any], save_freq: int = -1
        ) -> Any:
            index = len(boundaries)
            boundary = record_boundary(
                index, "dense_control", _control_summary(control_sequence)
            )
            result = original_take_dense_action(control_sequence, save_freq=save_freq)
            finish_boundary(boundary)
            return result

        def capture_together_move(
            left_target_pose: Any,
            right_target_pose: Any,
            left_constraint_pose: Any = None,
            right_constraint_pose: Any = None,
            save_freq: int = -1,
        ) -> Any:
            index = len(boundaries)
            boundary = record_boundary(
                index,
                "together_move",
                {
                    "left_target_pose": _pose_payload(left_target_pose),
                    "right_target_pose": _pose_payload(right_target_pose),
                    "left_constraint_pose": _pose_payload(left_constraint_pose),
                    "right_constraint_pose": _pose_payload(right_constraint_pose),
                },
            )
            result = original_together_move_to_pose(
                left_target_pose,
                right_target_pose,
                left_constraint_pose=left_constraint_pose,
                right_constraint_pose=right_constraint_pose,
                save_freq=save_freq,
            )
            finish_boundary(boundary)
            return result

        task.take_dense_action = capture_then_execute
        task.together_move_to_pose = capture_together_move
        expert_info: Any = None
        expert_error: dict[str, str] | None = None
        try:
            expert_info = task.play_once()
        except Exception as error:  # Preserve failed expert assignments for audit.
            expert_error = {
                "type": type(error).__name__,
                "message": str(error),
            }
        finally:
            task.move = original_move

        phase_amendment = collection.get("expert_phase_observation_amendment", {})
        minimum_phase_sync_count = int(
            phase_amendment.get("minimum_post_move_observation_count", 0)
        )
        expert_phase_observation_sync = {
            "required": phase_sync_required,
            "applied": phase_sync_required,
            "amendment_id": (
                phase_amendment.get("amendment_id") if phase_sync_required else None
            ),
            "observation_count": phase_sync_count,
            "minimum_observation_count": minimum_phase_sync_count,
            "passed": not phase_sync_required
            or phase_sync_count >= minimum_phase_sync_count,
        }

        expert_planner_success = bool(getattr(task, "plan_success", False))
        expert_final_progress = adapter.get_task_progress()
        expert_final_success = bool(
            expert_error is None and expert_planner_success and adapter.get_success()
        )
        expert_final_snapshot = adapter.snapshot()

        scan_error: dict[str, str] | None = None
        if expert_final_success:
            try:
                for boundary, snapshot in deferred_scans:
                    scan_boundary(boundary, snapshot)
            except Exception as error:  # Keep partial scans and an actionable report.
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
            "experiment_id": "Learned-CoWAM-v031-XWAM-counterfactual-collection",
            "collection_id": collection["collection_id"],
            "collection_config": str(args.collection_config),
            "protocol_sha256": digest,
            "source": "xwam",
            "task": args.task,
            "seed": args.seed,
            "dataset_split": assignment["dataset_split"],
            "heldout_unlocked": args.unlock_heldout,
            "requested_decision_indices": sorted(requested_indices),
            "missing_decision_indices": missing_indices,
            "expert_decision_count": len(boundaries),
            "scanned_state_count": len(scans),
            "candidate_count": int(proposer["sample_count"]),
            "collection_mode": V031_XWAM_COLLECTION_MODE,
            "expert_initialization": expert_initialization,
            "expert_phase_observation_sync": expert_phase_observation_sync,
            "planner_success": expert_planner_success,
            "expert_success": expert_final_success,
            "expert_error": expert_error,
            "scan_error": scan_error,
            "expert_info": expert_info,
            "final_progress": expert_final_progress,
            "camera_pose_overrides": camera_overrides,
            "xwam_health": health,
            "xwam_endpoint": endpoint,
            "xwam_cache_namespace": namespace,
            "boundaries": boundaries,
            "pool_summary": _label_summary(tuple(all_labels)),
            "scan_summaries": scans,
        }
        report["data_acceptance"] = {
            "expert_trajectory_succeeded": expert_final_success,
            "all_registered_boundaries_present": not missing_indices,
            "all_scans_pass": bool(scans and all(item["ok"] for item in scans)),
            "deferred_scans_completed_without_error": scan_error is None,
            "heldout_separation_enforced": bool(
                not collection["fit_contract"]["heldout_used_for_fit"]
                and not collection["fit_contract"][
                    "heldout_used_for_threshold_selection"
                ]
            ),
            "paired_action_rgbd_proprio": all(
                item["candidate_count"] == int(proposer["sample_count"])
                for item in scans
            ),
            "expert_initial_snapshot_roundtrip": expert_initialization["passed"],
            "expert_phase_observation_sync": expert_phase_observation_sync["passed"],
        }
        report["ok"] = all(report["data_acceptance"].values())
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
