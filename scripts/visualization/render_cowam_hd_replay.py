#!/usr/bin/env python3
"""Replay frozen CoWAM candidates with native-HD RoboTwin cameras."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.camera_setup import apply_static_camera_pose_overrides  # noqa: E402
from cowam.coordination.v031 import (  # noqa: E402
    V031ProgressEvaluator,
    install_v031_object_aliases,
    load_v031_coordination_specs,
)
from cowam.environments import RoboTwinEEAdapter, load_robotwin_task  # noqa: E402
from cowam.media import (  # noqa: E402
    MediaSpec,
    MultiCameraRecorder,
    validate_hd_media_manifest,
)
from cowam.proposers.xwam import array_sha256  # noqa: E402
from cowam.schemas import ROBOTWIN_EE_16, JointActionCandidate  # noqa: E402

STATE_RECONSTRUCTION_ATOL = 1e-5


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _resolve_source_path(raw_path: str, *, source_report: Path) -> Path:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = (
        (REPOSITORY_ROOT / path).resolve(),
        (source_report.parent / path).resolve(),
    )
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def _candidate_catalog(
    full_evaluation: dict[str, Any],
    *,
    source_report: Path,
) -> tuple[dict[str, JointActionCandidate], Path, str]:
    manifest_path = _resolve_source_path(
        str(full_evaluation["fixed_pool_manifest"]["manifest_path"]),
        source_report=source_report,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    arrays_path = _resolve_source_path(
        str(manifest["arrays_path"]),
        source_report=source_report,
    )
    observed_digest = array_sha256(
        np.frombuffer(arrays_path.read_bytes(), dtype=np.uint8)
    )
    if observed_digest != manifest["arrays_sha256"]:
        raise ValueError("Frozen candidate pool digest changed before HD replay")
    with np.load(arrays_path, allow_pickle=False) as payload:
        candidate_ids = tuple(str(value) for value in payload["candidate_ids"])
        actions = np.asarray(payload["absolute_ee_actions"], dtype=np.float64)
        generation_seeds = np.asarray(payload["generation_seeds"], dtype=np.int64)
    if actions.shape[0] != len(candidate_ids):
        raise ValueError("Frozen candidate pool candidate axis is inconsistent")
    candidates = {
        candidate_id: JointActionCandidate.from_sequence(
            candidate_id=candidate_id,
            actions=actions[index],
            action_spec=ROBOTWIN_EE_16,
            generation_seed=int(generation_seeds[index]),
            metadata={
                "source": "frozen_absolute_ee_candidate_pool",
                "source_arrays_sha256": observed_digest,
            },
        )
        for index, candidate_id in enumerate(candidate_ids)
    }
    return candidates, arrays_path, observed_digest


def _semantic_roles(
    rows: list[dict[str, Any]],
    *,
    strata: tuple[str, ...],
    methods: tuple[str, ...],
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    aliases: dict[str, list[str]] = defaultdict(list)
    role_to_candidate: dict[str, str] = {}
    for stratum in strata:
        stratum_rows = [row for row in rows if row["stratum"] == stratum]
        if not stratum_rows:
            continue
        baseline_id = str(stratum_rows[0]["baseline_candidate_id"])
        baseline_role = (
            "positive_stress"
            if stratum == "opportunity_positive"
            else "negative_baseline"
        )
        aliases[baseline_id].append(baseline_role)
        role_to_candidate[baseline_role] = baseline_id
        for method in methods:
            matching = [row for row in stratum_rows if row["method"] == method]
            if not matching or matching[0].get("selected_candidate_id") is None:
                continue
            candidate_id = str(matching[0]["selected_candidate_id"])
            role = f"{stratum.removeprefix('opportunity_')}_{method}"
            aliases[candidate_id].append(role)
            role_to_candidate[role] = candidate_id
    return (
        {
            candidate_id: tuple(dict.fromkeys(candidate_aliases))
            for candidate_id, candidate_aliases in aliases.items()
        },
        role_to_candidate,
    )


def _representative_role(aliases: tuple[str, ...]) -> str:
    priority = (
        "positive_stress",
        "positive_event_cowam",
        "positive_rgb_depth",
        "positive_future_consensus",
        "positive_oc_cowam",
        "positive_policy_top1",
        "negative_baseline",
        "negative_future_consensus",
        "negative_event_cowam",
    )
    return next((role for role in priority if role in aliases), aliases[0])


def _even_indices(frame_count: int, count: int) -> tuple[int, ...]:
    if frame_count <= 0 or count <= 0:
        raise ValueError("Frame and keyframe counts must be positive")
    return tuple(
        int(value)
        for value in np.linspace(0, frame_count - 1, min(count, frame_count)).round()
    )


def _write_paper_sources(
    recorder: MultiCameraRecorder,
    output_dir: Path,
    *,
    prefix: str,
    camera_name: str,
    count: int,
) -> dict[str, Any]:
    frames = recorder.frames[camera_name]
    indices = _even_indices(len(frames), count)
    raw_paths = []
    for slot, frame_index in enumerate(indices):
        path = output_dir / (
            f"{prefix}__paper-source-{slot:02d}__frame-{frame_index:04d}"
            f"__{camera_name}.png"
        )
        imageio.imwrite(path, frames[frame_index])
        raw_paths.append(str(path))

    process_indices = _even_indices(len(frames), 6)
    cells = [np.asarray(frames[index])[::2, ::2] for index in process_indices]
    while len(cells) < 6:
        cells.append(cells[-1].copy())
    process = np.concatenate(
        (
            np.concatenate(cells[:3], axis=1),
            np.concatenate(cells[3:6], axis=1),
        ),
        axis=0,
    )
    process_path = output_dir / f"{prefix}__paper-process-3x2.png"
    imageio.imwrite(process_path, process)
    return {
        "camera_name": camera_name,
        "indices": list(indices),
        "raw_paths": raw_paths,
        "process_grid_path": str(process_path),
    }


def _write_comparison_grid(
    output_dir: Path,
    *,
    case_prefix: str,
    left_role: str,
    right_role: str,
    branch_sources: dict[str, dict[str, Any]],
) -> str | None:
    if left_role not in branch_sources or right_role not in branch_sources:
        return None
    left = [
        imageio.imread(path)[::2, ::2]
        for path in branch_sources[left_role]["raw_paths"]
    ]
    right = [
        imageio.imread(path)[::2, ::2]
        for path in branch_sources[right_role]["raw_paths"]
    ]
    count = min(len(left), len(right), 8)
    if count == 0:
        return None
    while len(left) < 8:
        left.append(left[-1].copy())
    while len(right) < 8:
        right.append(right[-1].copy())
    grid = np.concatenate(
        (
            np.concatenate(left[:8], axis=1),
            np.concatenate(right[:8], axis=1),
        ),
        axis=0,
    )
    path = output_dir / (
        f"{case_prefix}__compare-{left_role}-vs-{right_role}__8x2.png"
    )
    imageio.imwrite(path, grid)
    return str(path)


def _camera_metadata(task: Any, camera_type: str) -> dict[str, Any]:
    cameras = task.cameras
    camera_by_name = {
        name: camera
        for name, camera in zip(
            cameras.static_camera_name,
            cameras.static_camera_list,
            strict=True,
        )
    }
    camera_by_name.update(
        left_camera=cameras.left_camera,
        right_camera=cameras.right_camera,
    )
    payload: dict[str, Any] = {}
    for name, camera in camera_by_name.items():
        row: dict[str, Any] = {"camera_type": camera_type}
        for key, method_name in (
            ("intrinsic_matrix", "get_intrinsic_matrix"),
            ("extrinsic_matrix", "get_extrinsic_matrix"),
        ):
            method = getattr(camera, method_name, None)
            if callable(method):
                row[key] = np.asarray(method(), dtype=np.float64).tolist()
        pose = getattr(getattr(camera, "entity", None), "pose", None)
        matrix_method = getattr(pose, "to_transformation_matrix", None)
        if callable(matrix_method):
            row["pose_matrix"] = np.asarray(matrix_method(), dtype=np.float64).tolist()
        payload[name] = row
    return payload


def _capture_boundary(
    *,
    task: Any,
    adapter: RoboTwinEEAdapter,
    decision_index: int,
) -> tuple[Any, dict[str, Any]]:
    original_dense = task.take_dense_action
    original_together = task.together_move_to_pose
    boundary_snapshot = None
    boundary_count = 0

    def record() -> None:
        nonlocal boundary_count, boundary_snapshot
        if boundary_count == decision_index:
            boundary_snapshot = adapter.snapshot()
        boundary_count += 1

    def dense(control_sequence: dict[str, Any], save_freq: int = -1) -> Any:
        record()
        return original_dense(control_sequence, save_freq=save_freq)

    def together(
        left_target_pose: Any,
        right_target_pose: Any,
        left_constraint_pose: Any = None,
        right_constraint_pose: Any = None,
        save_freq: int = -1,
    ) -> Any:
        record()
        return original_together(
            left_target_pose,
            right_target_pose,
            left_constraint_pose=left_constraint_pose,
            right_constraint_pose=right_constraint_pose,
            save_freq=save_freq,
        )

    task.take_dense_action = dense
    task.together_move_to_pose = together
    expert_error = None
    try:
        task.play_once()
    except Exception as error:
        expert_error = {
            "type": type(error).__name__,
            "message": str(error)[:2000],
        }
    finally:
        task.take_dense_action = original_dense
        task.together_move_to_pose = original_together
    if boundary_snapshot is None:
        raise RuntimeError(
            f"HD replay did not reach boundary {decision_index}; "
            f"observed {boundary_count} boundaries; expert_error={expert_error}"
        )
    return boundary_snapshot, {
        "decision_count": boundary_count,
        "expert_error": expert_error,
        "planner_success": bool(getattr(task, "plan_success", False)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--evidence-status", required=True)
    parser.add_argument("--claim-group", required=True)
    parser.add_argument("--execution-steps", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "config",
        "source_report",
        "coordination_config",
        "robotwin_root",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    config = json.loads(args.config.read_text(encoding="utf-8"))
    source = json.loads(args.source_report.read_text(encoding="utf-8"))
    full = source.get("full_evaluation")
    if not isinstance(full, dict) or not full.get("ok"):
        raise ValueError("Source report lacks a complete successful full_evaluation")
    task_name = str(source["task"])
    seed = int(source["seed"])
    decision_index = int(source["decision_index"])
    protocol_path = _resolve_source_path(
        str(full["protocol_config"]),
        source_report=args.source_report,
    )
    experiment_path = _resolve_source_path(
        str(full["e11_config"]),
        source_report=args.source_report,
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    candidates, arrays_path, pool_digest = _candidate_catalog(
        full,
        source_report=args.source_report,
    )
    selection = config["selection"]
    aliases_by_candidate, role_to_candidate = _semantic_roles(
        full["rows"],
        strata=tuple(selection["strata"]),
        methods=tuple(selection["methods"]),
    )
    unknown = sorted(set(aliases_by_candidate) - set(candidates))
    if unknown:
        raise ValueError(f"Source rows reference candidates absent from pool: {unknown}")

    specs = load_v031_coordination_specs(args.coordination_config)
    spec = specs[task_name]
    media_spec = MediaSpec.from_mapping(config["media"])
    camera_type = str(config["camera_type"])
    task = load_robotwin_task(
        args.robotwin_root,
        task_name,
        task_config="demo_clean",
        seed=seed,
        planner=str(experiment["planner"]),
        instruction=protocol["instructions"][task_name],
        camera_type=camera_type,
    )
    started = time.perf_counter()
    try:
        camera_overrides = apply_static_camera_pose_overrides(
            task,
            protocol["runtime"]["media"].get("global_camera_pose_overrides", {}),
        )
        install_v031_object_aliases(task_name, task)
        adapter = RoboTwinEEAdapter(
            task,
            episode_id=f"{task_name}-seed-{seed}-paper-hd-replay",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=V031ProgressEvaluator.from_task(task_name, task),
        )
        snapshot, expert = _capture_boundary(
            task=task,
            adapter=adapter,
            decision_index=decision_index,
        )
        adapter.restore(snapshot)
        boundary_state = np.asarray(adapter.observe().state, dtype=np.float64)
        source_observation = arrays_path.parent.parent / "observation.npz"
        with np.load(source_observation, allow_pickle=False) as payload:
            source_state = np.asarray(payload["state"], dtype=np.float64)
        boundary_state_raw_max_abs = float(
            np.max(np.abs(boundary_state - source_state))
        )
        wrapped_state_delta = (
            boundary_state - source_state + np.pi
        ) % (2.0 * np.pi) - np.pi
        boundary_state_wrapped_max_abs = float(
            np.max(np.abs(wrapped_state_delta))
        )
        if boundary_state_wrapped_max_abs > STATE_RECONSTRUCTION_ATOL:
            raise RuntimeError(
                "HD render-only boundary differs from frozen source state: "
                f"raw={boundary_state_raw_max_abs}, "
                f"wrapped={boundary_state_wrapped_max_abs}"
            )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        case_prefix = (
            f"hd_{args.claim_group}_{task_name}_s{seed}_d{decision_index:02d}"
        )
        camera_metadata = _camera_metadata(task, camera_type)
        branch_reports: dict[str, Any] = {}
        branch_sources: dict[str, dict[str, Any]] = {}
        for candidate_id, aliases in aliases_by_candidate.items():
            role = _representative_role(aliases)
            candidate = candidates[candidate_id]
            adapter.restore(snapshot)
            recorder = MultiCameraRecorder(media_spec)
            recorder.append(adapter.observe(), events=("boundary",))
            execution_error = None
            executed_steps = 0
            try:
                for action in candidate.actions[: args.execution_steps]:
                    recorder.append(adapter.step(action))
                    executed_steps += 1
            except (RuntimeError, ValueError, AssertionError, IndexError) as error:
                execution_error = {
                    "type": type(error).__name__,
                    "message": str(error)[:2000],
                }
            recorder.mark_event("terminal")
            prefix = f"{case_prefix}_{role}"
            manifest = recorder.export(
                args.output_dir,
                prefix=prefix,
                metadata={
                    "capture_mode": "native_simulator",
                    "posthoc_upscale": False,
                    "qualitative_only": True,
                    "source_report": str(args.source_report),
                    "source_report_sha256": _sha256(args.source_report),
                    "source_candidate_pool": str(arrays_path),
                    "source_candidate_pool_sha256": pool_digest,
                    "candidate_id": candidate_id,
                    "role_aliases": list(aliases),
                    "claim_group": args.claim_group,
                    "evidence_status": args.evidence_status,
                    "task": task_name,
                    "seed": seed,
                    "decision_index": decision_index,
                    "camera_type": camera_type,
                    "camera_metadata": camera_metadata,
                },
            )
            qa = validate_hd_media_manifest(
                manifest,
                **{
                    key: config["quality_gate"][key]
                    for key in (
                        "minimum_source_width",
                        "minimum_source_height",
                        "minimum_variance",
                        "minimum_edge_energy",
                    )
                },
            )
            qa_path = args.output_dir / f"{prefix}__hd_media_qa.json"
            _write_json(qa_path, qa)
            paper_sources = _write_paper_sources(
                recorder,
                args.output_dir,
                prefix=prefix,
                camera_name=config["paper_sources"]["raw_keyframe_camera"],
                count=int(config["paper_sources"]["keyframes_per_branch"]),
            )
            for alias in aliases:
                branch_sources[alias] = paper_sources
            branch_reports[role] = {
                "candidate_id": candidate_id,
                "role_aliases": list(aliases),
                "executed_steps": executed_steps,
                "execution_error": execution_error,
                "media_manifest": manifest,
                "hd_media_qa": qa,
                "hd_media_qa_path": str(qa_path),
                "paper_sources": paper_sources,
                "eligible_for_paper_selection": bool(
                    qa["passed"] and execution_error is None
                ),
            }

        comparisons = []
        for left_role, right_role in (
            ("positive_stress", "positive_event_cowam"),
            ("positive_stress", "positive_rgb_depth"),
            ("positive_stress", "positive_future_consensus"),
            ("negative_baseline", "negative_future_consensus"),
        ):
            path = _write_comparison_grid(
                args.output_dir,
                case_prefix=case_prefix,
                left_role=left_role,
                right_role=right_role,
                branch_sources=branch_sources,
            )
            if path is not None:
                comparisons.append(
                    {
                        "left_role": left_role,
                        "right_role": right_role,
                        "path": path,
                    }
                )

        report = {
            "schema_version": "0.1.0",
            "experiment_id": config["experiment_id"],
            "purpose": config["purpose"],
            "task": task_name,
            "seed": seed,
            "decision_index": decision_index,
            "claim_group": args.claim_group,
            "evidence_status": args.evidence_status,
            "source_report": str(args.source_report),
            "source_report_sha256": _sha256(args.source_report),
            "source_protocol": str(protocol_path),
            "source_protocol_sha256": _sha256(protocol_path),
            "source_experiment": str(experiment_path),
            "source_experiment_sha256": _sha256(experiment_path),
            "source_candidate_pool": str(arrays_path),
            "source_candidate_pool_sha256": pool_digest,
            "camera_type": camera_type,
            "media_spec": config["media"],
            "camera_pose_overrides": camera_overrides,
            "camera_metadata": camera_metadata,
            "expert_replay": expert,
            "boundary_state_raw_max_abs": boundary_state_raw_max_abs,
            "boundary_state_wrapped_max_abs": boundary_state_wrapped_max_abs,
            "boundary_state_tolerance": STATE_RECONSTRUCTION_ATOL,
            "role_to_candidate": role_to_candidate,
            "branches": branch_reports,
            "comparisons": comparisons,
            "wall_seconds": time.perf_counter() - started,
            "scientific_result_changed": False,
        }
        report["ok"] = bool(
            boundary_state_wrapped_max_abs <= STATE_RECONSTRUCTION_ATOL
            and branch_reports
            and all(
                branch["hd_media_qa"]["passed"]
                for branch in branch_reports.values()
            )
        )
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
