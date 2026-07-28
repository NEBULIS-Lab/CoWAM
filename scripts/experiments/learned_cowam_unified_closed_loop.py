#!/usr/bin/env python3
"""Run the versioned multi-proposer Learned-CoWAM closed loop."""

from __future__ import annotations

import argparse
import copy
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

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.experiments.learned_cowam_closed_loop import (  # noqa: E402
    PILOT_INSTRUCTIONS,
    _candidate_digest,
    _head_frame,
    _json_text,
    _mean_present,
    _model_args,
    _post_selection_audit,
    _save_candidates,
    _save_observation,
    _write_json,
    _write_npz,
    _write_video,
)

FRAMEWORK_REPORT_VERSION = "0.3.1"
FASTWAM_BRANCHES = (
    "fastwam_top1",
    "static_collision",
    "current_only",
    "learned_future",
    "oracle",
)
XWAM_BRANCHES = (
    "xwam_top1",
    "xwam_static_collision",
    "xwam_current_action",
    "xwam_cowam",
    "xwam_oracle",
)
FUTURE_CONSENSUS_BRANCHES = ("future_consensus", "xwam_future_consensus")
OPPORTUNITY_CONSTRAINED_BRANCHES = ("xwam_oc_cowam",)
FASTWAM_SUPPORTED_BRANCHES = (*FASTWAM_BRANCHES, "future_consensus")
XWAM_SUPPORTED_BRANCHES = (
    *XWAM_BRANCHES,
    "xwam_future_consensus",
    *OPPORTUNITY_CONSTRAINED_BRANCHES,
)
SUPPORTED_BRANCHES = (*FASTWAM_SUPPORTED_BRANCHES, *XWAM_SUPPORTED_BRANCHES)
ORACLE_BRANCHES = {"oracle", "xwam_oracle"}
NON_ORACLE_BRANCHES = set(SUPPORTED_BRANCHES) - ORACLE_BRANCHES


def _is_v03(protocol: dict[str, Any]) -> bool:
    return protocol.get("schema_version") == "0.3.0"


def _is_v031(protocol: dict[str, Any]) -> bool:
    return (
        _is_v03(protocol)
        and protocol.get("proposers", {}).get("fastwam", {}).get("protocol_version")
        == "0.3.1"
    )


def _source_for_branch(branch_name: str) -> str:
    if branch_name in FASTWAM_SUPPORTED_BRANCHES:
        return "structured"
    if branch_name in XWAM_SUPPORTED_BRANCHES:
        return "xwam"
    raise ValueError(f"Unknown branch: {branch_name}")


def _fastwam_proposal(protocol: dict[str, Any]) -> dict[str, Any]:
    return protocol["proposers"]["fastwam"] if _is_v03(protocol) else protocol["proposal"]


def _load_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if _is_v03(protocol):
        from cowam.protocol import validate_protocol

        protocol = validate_protocol(protocol)
    elif protocol.get("schema_version") != "0.2.0":
        raise ValueError("Unified framework requires protocol schema 0.2.0 or 0.3.0")
    branches = tuple(protocol.get("branches", ()))
    if not branches or len(branches) != len(set(branches)):
        raise ValueError("Protocol branches must be a non-empty unique list")
    unknown = set(branches) - set(SUPPORTED_BRANCHES)
    if unknown:
        raise ValueError(f"Unsupported protocol branches: {sorted(unknown)}")
    return protocol


def _allowed_seeds(protocol: dict[str, Any], *, split_role: str, task: str) -> range | set[int]:
    if task not in protocol["tasks"]:
        raise ValueError(f"Task {task!r} is not frozen in the protocol")
    if _is_v03(protocol):
        from cowam.protocol import assignments

        return {
            item.seed
            for item in assignments(protocol, split_role)
            if item.task == task
        }
    seed_protocol = protocol["seed_protocol"]
    if split_role == "smoke":
        return {int(value) for value in seed_protocol["smoke"]["seeds_by_task"][task]}
    if split_role not in {"discovery", "evaluation"}:
        raise ValueError(f"Unknown split role: {split_role}")
    split = seed_protocol[split_role]
    start = int(split["seed_start_by_task"][task])
    return range(start, start + int(split["count_per_task"]))


def _validate_assignment(
    protocol: dict[str, Any],
    *,
    split_role: str,
    task: str,
    seed: int,
) -> None:
    if _is_v03(protocol):
        from cowam.protocol import validate_assignment

        validate_assignment(
            protocol,
            split_role=split_role,
            task=task,
            seed=seed,
        )
        return
    if seed not in _allowed_seeds(protocol, split_role=split_role, task=task):
        raise ValueError(
            f"Seed {seed} is not assigned to {split_role}/{task} by the frozen protocol"
        )
    memberships = []
    for role in ("smoke", "discovery", "evaluation"):
        if seed in _allowed_seeds(protocol, split_role=role, task=task):
            memberships.append(role)
    if memberships != [split_role]:
        raise ValueError(
            f"Seed assignment is not disjoint for {task}/{seed}: {memberships}"
        )


def _origin(candidate: Any) -> str:
    return str(candidate.metadata.get("candidate_origin", "natural_fastwam"))


def _action_sequence_digest(actions: Any) -> str:
    array = np.ascontiguousarray(np.asarray(tuple(actions), dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _proposal_bundle(
    *,
    args: argparse.Namespace,
    policy: Any,
    observation: Any,
    replan_index: int,
    output_dir: Path,
) -> tuple[tuple[Any, ...], dict[str, Any], float]:
    from cowam.proposers import FastWAMProposer, compose_event_diverse_pool

    started = time.perf_counter()
    proposal = _fastwam_proposal(args.protocol)
    candidate_seed = int(proposal["base_candidate_seed"]) + replan_index * int(
        proposal["natural_draw_count"]
    )
    natural_draws = FastWAMProposer(policy, base_seed=candidate_seed).propose(
        observation,
        count=int(proposal["natural_draw_count"]),
    )
    pool = compose_event_diverse_pool(
        natural_draws,
        initial_state=observation.state,
        count=int(proposal["selected_candidate_count"]),
        natural_quota=int(proposal["natural_quota"]),
        event_offsets=tuple(int(value) for value in proposal["event_offsets"]),
        phase_offsets=tuple(int(value) for value in proposal["phase_offsets"]),
        event_weight=float(proposal["event_weight"]),
        gripper_open_threshold=float(proposal["gripper_open_threshold"]),
    )
    manifest = pool.manifest()
    manifest["candidate_seed_start"] = candidate_seed
    _save_candidates(output_dir / "natural_draws.npz", pool.natural_draws)
    _save_candidates(output_dir / "candidate_catalog.npz", pool.catalog_candidates)
    _save_candidates(output_dir / "candidates.npz", pool.selected_candidates)
    _write_json(output_dir / "proposal_manifest.json", manifest)
    return pool.selected_candidates, manifest, time.perf_counter() - started


def _xwam_proposal_bundle(
    *,
    args: argparse.Namespace,
    provider: Any,
    task: Any,
    replan_index: int,
    output_dir: Path,
) -> tuple[tuple[Any, ...], Any, dict[str, Any], float]:
    from cowam.xwam_runtime import save_candidate_pool

    started = time.perf_counter()
    proposal = args.protocol["proposers"]["xwam"]
    result = provider.propose(
        task.get_obs(),
        prompt=args.protocol["instructions"][args.task],
        task_index=list(args.protocol["tasks"]).index(args.task),
        episode_seed=args.seed,
        replan_index=replan_index,
        count=int(proposal["sample_count"]),
    )
    persisted = save_candidate_pool(output_dir / "xwam_pool", result.pool)
    manifest = result.manifest()
    manifest["paired_artifact_manifest"] = persisted["manifest_path"]
    _write_json(output_dir / "proposal_manifest.json", manifest)
    return (
        result.pool.candidates,
        result,
        manifest,
        time.perf_counter() - started,
    )


def _guided_xwam_proposal_bundle(
    *,
    args: argparse.Namespace,
    provider: Any,
    task: Any,
    replan_index: int,
    output_dir: Path,
) -> tuple[tuple[Any, ...], Any, dict[str, Any], float]:
    from cowam.guided_xwam import (
        nested_guided_generation_seeds,
        propose_with_cfg_schedule,
        validate_cfg_schedule,
    )
    from cowam.xwam_runtime import save_candidate_pool

    started = time.perf_counter()
    guided = args.protocol["guided_headroom"]
    initial_count = int(guided["initial_candidate_count"])
    expanded_count = int(guided["expanded_candidate_count"])
    cfg_schedule = validate_cfg_schedule(
        guided["cfg_schedule"],
        initial_count=initial_count,
        expanded_count=expanded_count,
    )
    task_index = list(args.protocol["tasks"]).index(args.task)
    seeds = nested_guided_generation_seeds(
        task_index=task_index,
        episode_seed=args.seed,
        replan_index=replan_index,
        initial_count=initial_count,
        expanded_count=expanded_count,
        extra_seed_namespace_start=int(guided["extra_seed_namespace_start"]),
    )
    result = propose_with_cfg_schedule(
        provider,
        task.get_obs(),
        prompt=args.protocol["instructions"][args.task],
        seeds=seeds,
        cfg_schedule=cfg_schedule,
    )
    persisted = save_candidate_pool(output_dir / "xwam_pool", result.pool)
    manifest = result.manifest()
    manifest["paired_artifact_manifest"] = persisted["manifest_path"]
    _write_json(output_dir / "proposal_manifest.json", manifest)
    return (
        result.pool.candidates,
        result,
        manifest,
        time.perf_counter() - started,
    )


def _selection_payload(
    *,
    branch_name: str,
    candidates: tuple[Any, ...],
    scores: dict[str, Any],
    selector: Any,
    current_state: tuple[float, ...],
    static_collision_results: tuple[Any, ...] = (),
    opportunity_selector: Any | None = None,
    score_diagnostics: dict[str, Any] | None = None,
) -> tuple[str | None, tuple[tuple[float, ...], ...], dict[str, Any]]:
    baseline_id = candidates[0].candidate_id
    if branch_name in {"fastwam_top1", "xwam_top1"}:
        return baseline_id, (), {
            "selected_candidate_id": baseline_id,
            "fallback_used": False,
            "reason": branch_name,
            "ranking": [candidate.candidate_id for candidate in candidates],
        }
    if branch_name in {"static_collision", "xwam_static_collision"}:
        from cowam.baselines import select_first_collision_free

        selected_id, payload = select_first_collision_free(
            tuple(candidate.candidate_id for candidate in candidates),
            static_collision_results,
        )
        fallback = ()
        if selected_id is None:
            fallback_action = tuple(float(value) for value in current_state)
            fallback = (fallback_action,) * selector.config.fallback_wait_steps
        return selected_id, fallback, payload
    if branch_name in FUTURE_CONSENSUS_BRANCHES:
        values = np.asarray(
            [float(scores[candidate.candidate_id]) for candidate in candidates],
            dtype=np.float64,
        )
        from cowam.evaluation.future_consensus import select_consensus_candidate

        selected_index = select_consensus_candidate(values)
        selected_id = candidates[selected_index].candidate_id
        ranking = sorted(
            range(len(candidates)),
            key=lambda index: (-values[index], index),
        )
        return selected_id, (), {
            "selected_candidate_id": selected_id,
            "fallback_used": False,
            "reason": branch_name,
            "ranking": [candidates[index].candidate_id for index in ranking],
            "candidate_scores": {
                candidate.candidate_id: float(values[index])
                for index, candidate in enumerate(candidates)
            },
        }
    if branch_name == "xwam_oc_cowam":
        if opportunity_selector is None or score_diagnostics is None:
            raise ValueError("xwam_oc_cowam requires its frozen selector and diagnostics")
        opportunity = score_diagnostics.get("opportunity_constrained")
        if not isinstance(opportunity, dict):
            raise ValueError("xwam_oc_cowam diagnostics are unavailable")
        selected_id, payload = opportunity_selector.select(
            tuple(candidate.candidate_id for candidate in candidates),
            scores,
            opportunity["candidate_scores"],
        )
        return selected_id, (), payload
    if branch_name not in {
        "current_only",
        "learned_future",
        "xwam_current_action",
        "xwam_cowam",
    }:
        raise ValueError(f"Selection payload is unavailable for {branch_name}")
    decision = selector.select(candidates, scores, current_state=current_state)
    return (
        None if decision.fallback_used else decision.selected_candidate_id,
        decision.fallback_actions,
        decision.to_dict(),
    )


def _pool_integrity_by_block(
    digests: dict[str, str],
    protocol: dict[str, Any],
) -> dict[str, bool]:
    integrity = {}
    for block, branches in protocol.get("branch_blocks", {}).items():
        values = [digests[branch] for branch in branches if branch in digests]
        if values:
            integrity[str(block)] = len(set(values)) == 1
    return integrity


def _validate_selection_screen_request(
    *,
    protocol: dict[str, Any],
    split_role: str,
    task: str,
    requested_branches: tuple[str, ...],
) -> None:
    screen = protocol.get("paper_first_screen")
    if not isinstance(screen, dict):
        raise ValueError("Selection-only screen requires paper_first_screen authority")
    if split_role != "discovery":
        raise ValueError("Selection-only screen is restricted to discovery")
    if requested_branches != ("xwam_oc_cowam",):
        raise ValueError("Selection-only screen requires only xwam_oc_cowam")
    if task not in screen["development_tasks"]:
        raise ValueError("Selection-only screen cannot access verifier-heldout tasks")
    contract = screen["screen"]
    if (
        contract.get("oracle_accessed") is not False
        or int(contract.get("simulator_actions_executed", -1)) != 0
    ):
        raise ValueError("Selection-only screen authority permits no Oracle or actions")


def _validate_pool_confirmation_request(
    *,
    protocol: dict[str, Any],
    split_role: str,
    task: str,
    seed: int,
    requested_branches: tuple[str, ...],
    screen_report: Path | None,
    fixed_control: bool,
) -> dict[str, Any]:
    screen = protocol.get("paper_first_screen")
    if not isinstance(screen, dict):
        raise ValueError("Pool confirmation requires paper_first_screen authority")
    if split_role != "discovery":
        raise ValueError("Pool confirmation is restricted to discovery")
    if requested_branches != ("xwam_oc_cowam",):
        raise ValueError("Pool confirmation requires only xwam_oc_cowam")
    if task not in screen["development_tasks"]:
        raise ValueError("Pool confirmation cannot access verifier-heldout tasks")
    if screen_report is None or not screen_report.is_file():
        raise ValueError("Pool confirmation requires an existing --screen-report")
    report = json.loads(screen_report.read_text(encoding="utf-8"))
    if not report.get("ok"):
        raise ValueError("Pool confirmation requires a passing screen report")
    if (str(report.get("task")), int(report.get("seed", -1))) != (task, seed):
        raise ValueError("Screen report assignment does not match this confirmation")
    if report.get("oracle_accessed") is not False:
        raise ValueError("Screen report must precede all Oracle access")
    if report.get("selection_finalized_before_oracle") is not True:
        raise ValueError("Screen selection was not frozen before confirmation")
    if not report.get("intervention") and not fixed_control:
        raise ValueError("Non-trigger confirmation requires --confirmation-control")
    return report


def _validate_opportunity_scaling_request(
    *,
    protocol: dict[str, Any],
    split_role: str,
    task: str,
    requested_branches: tuple[str, ...],
) -> dict[str, Any]:
    scaling = protocol.get("opportunity_scaling")
    if not isinstance(scaling, dict):
        raise ValueError("Opportunity scaling requires frozen protocol authority")
    if split_role not in {"smoke", "discovery"}:
        raise ValueError("Opportunity scaling is restricted to smoke/discovery")
    if requested_branches != ("xwam_oc_cowam",):
        raise ValueError("Opportunity scaling requires only xwam_oc_cowam")
    if task not in scaling["confirmation_tasks"]:
        raise ValueError("Task is outside the opportunity-scaling confirmation set")
    candidate_counts = tuple(int(value) for value in scaling["candidate_counts"])
    if candidate_counts != (4, 8, 16):
        raise ValueError("Opportunity scaling requires exact K=4/8/16 prefixes")
    if int(protocol["proposers"]["xwam"]["sample_count"]) != candidate_counts[-1]:
        raise ValueError("X-WAM sample count must match the maximum scaling prefix")
    if scaling.get("heldout_accessed") is not False:
        raise ValueError("Opportunity-scaling authority must keep heldout sealed")
    return scaling


def _validate_phase_map_request(
    *,
    protocol: dict[str, Any],
    split_role: str,
    task: str,
    requested_branches: tuple[str, ...],
) -> dict[str, Any]:
    phase_map = protocol.get("phase_map")
    if not isinstance(phase_map, dict):
        raise ValueError("Phase map requires frozen protocol authority")
    if split_role not in {"smoke", "discovery"}:
        raise ValueError("Phase map is restricted to smoke/discovery")
    if requested_branches != ("xwam_oc_cowam",):
        raise ValueError("Phase map requires only xwam_oc_cowam")
    if task not in phase_map["development_tasks"]:
        raise ValueError("Phase map cannot access verifier-heldout tasks")
    if int(phase_map["candidate_count"]) != 4:
        raise ValueError("Phase map requires exactly K=4 candidates")
    if int(phase_map["maximum_replans"]) != 4:
        raise ValueError("Phase map requires exactly four possible replans")
    if phase_map["carrier_branch"] != "xwam_top1":
        raise ValueError("Phase map requires the Policy Top-1 carrier")
    if phase_map.get("selector_choices_control_carrier") is not False:
        raise ValueError("Phase-map selector choices may not control the carrier")
    if int(protocol["proposers"]["xwam"]["sample_count"]) != 4:
        raise ValueError("Phase-map X-WAM sample count must be four")
    if phase_map.get("heldout_accessed") is not False:
        raise ValueError("Phase-map authority must keep heldout sealed")
    return phase_map


def _validate_guided_headroom_request(
    *,
    protocol: dict[str, Any],
    split_role: str,
    task: str,
    requested_branches: tuple[str, ...],
) -> dict[str, Any]:
    from cowam.guided_xwam import validate_cfg_schedule

    guided = protocol.get("guided_headroom")
    if not isinstance(guided, dict):
        raise ValueError("Guided headroom requires frozen protocol authority")
    if split_role not in {"smoke", "discovery"}:
        raise ValueError("Guided headroom is restricted to smoke/discovery")
    if requested_branches != ("xwam_oc_cowam",):
        raise ValueError("Guided headroom requires only xwam_oc_cowam")
    if task not in guided["development_tasks"]:
        raise ValueError("Guided headroom cannot access verifier-heldout tasks")
    candidate_counts = tuple(int(value) for value in guided["candidate_counts"])
    if candidate_counts != (4, 8):
        raise ValueError("Guided headroom requires exact K4/K8 prefixes")
    initial_count = int(guided["initial_candidate_count"])
    expanded_count = int(guided["expanded_candidate_count"])
    if (initial_count, expanded_count) != candidate_counts:
        raise ValueError("Guided headroom candidate counts are inconsistent")
    validate_cfg_schedule(
        guided["cfg_schedule"],
        initial_count=initial_count,
        expanded_count=expanded_count,
    )
    if int(guided["maximum_replans"]) != 4:
        raise ValueError("Guided headroom requires four possible replans")
    if guided["carrier_branch"] != "xwam_top1":
        raise ValueError("Guided headroom requires the Policy Top-1 carrier")
    if guided.get("selector_choices_control_carrier") is not False:
        raise ValueError("Guided selectors may not control the carrier")
    if int(protocol["proposers"]["xwam"]["sample_count"]) != expanded_count:
        raise ValueError("Guided X-WAM sample count must match expanded K")
    if guided.get("heldout_accessed") is not False:
        raise ValueError("Guided-headroom authority must keep heldout sealed")
    return guided


def _run_oc_selection_screen(
    *,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    ensemble: Any,
    opportunity_selector: Any,
    xwam_provider: Any,
) -> dict[str, Any]:
    from cowam.learned.dual_source_runtime import validate_score_mapping
    from cowam.media import (
        MediaSpec,
        capture_rgb_views,
        compose_camera_grid,
    )
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import xwam_hold_action

    started = time.perf_counter()
    initial_step = int(task.take_action_cnt)
    observation = adapter.observe()
    initial_state = np.asarray(observation.state, dtype=np.float64)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _save_observation(args.output_dir / "observation.npz", observation)

    media_spec = MediaSpec.from_mapping(args.protocol["runtime"]["media"])
    views = capture_rgb_views(observation, media_spec)
    media_dir = args.output_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    media_files = {}
    for camera_name, frame in views.items():
        path = media_dir / f"{camera_name}_initial.png"
        imageio.imwrite(path, frame)
        media_files[camera_name] = str(path)
    composite = compose_camera_grid(views, media_spec.camera_names)
    composite_path = media_dir / "composite_initial.png"
    imageio.imwrite(composite_path, composite)
    media_files["composite"] = str(composite_path)

    replan_root = args.output_dir / "replan-000"
    candidates, xwam_result, proposal_manifest, proposal_seconds = (
        _xwam_proposal_bundle(
            args=args,
            provider=xwam_provider,
            task=task,
            replan_index=0,
            output_dir=replan_root,
        )
    )
    scores, score_diagnostics = ensemble.score_xwam_variant(
        observation,
        xwam_result.pool,
        verifier="learned_future",
        opportunity_config=opportunity_selector.config,
    )
    validate_score_mapping(scores)
    selected_id, _, selection = _selection_payload(
        branch_name="xwam_oc_cowam",
        candidates=candidates,
        scores=scores,
        selector=None,
        current_state=xwam_hold_action(xwam_result.observation),
        opportunity_selector=opportunity_selector,
        score_diagnostics=score_diagnostics,
    )
    baseline_id = candidates[0].candidate_id
    score_path = replan_root / "selector_scores.json"
    _write_json(
        score_path,
        {
            "branch": "xwam_oc_cowam",
            "score_variant": "learned_future",
            "scores": to_jsonable(scores),
            "diagnostics": to_jsonable(score_diagnostics),
            "selection": selection,
        },
    )
    restored = np.asarray(adapter.observe().state, dtype=np.float64)
    state_error = float(np.max(np.abs(restored - initial_state)))
    simulator_actions = int(task.take_action_cnt) - initial_step
    checks = {
        "candidate_count_matches": len(candidates)
        == int(args.protocol["proposers"]["xwam"]["sample_count"]),
        "selected_candidate_known": selected_id
        in {candidate.candidate_id for candidate in candidates},
        "candidate_pool_persisted": Path(
            proposal_manifest["paired_artifact_manifest"]
        ).is_file(),
        "learned_scores_persisted": score_path.is_file(),
        "all_initial_camera_pngs_present": all(
            Path(path).is_file() for path in media_files.values()
        ),
        "simulator_actions_zero": simulator_actions == 0,
        "oracle_not_accessed": True,
        "state_unchanged": state_error <= args.state_tolerance,
    }
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-paper-first-intervention-screen-case-v0.1",
        "framework_id": args.protocol["framework_id"],
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": hashlib.sha256(
            args.protocol_config.read_bytes()
        ).hexdigest(),
        "split_role": args.split_role,
        "task": args.task,
        "seed": args.seed,
        "replan_index": 0,
        "candidate_count": len(candidates),
        "candidate_ids": [candidate.candidate_id for candidate in candidates],
        "candidate_digest": _candidate_digest(candidates),
        "pool_digest_sha256": xwam_result.pool_digest,
        "proposal_manifest": proposal_manifest,
        "proposal_seconds": proposal_seconds,
        "score_latency_ms": score_diagnostics["latency_ms"],
        "score_path": str(score_path),
        "baseline_candidate_id": baseline_id,
        "selected_candidate_id": selected_id,
        "intervention": selected_id != baseline_id,
        "selection": selection,
        "simulator_actions_executed": simulator_actions,
        "oracle_accessed": False,
        "selection_finalized_before_oracle": True,
        "initial_state_restore_max_abs": state_error,
        "media": {
            "source_resolution": [media_spec.width, media_spec.height],
            "composite_resolution": [
                media_spec.composite_width,
                media_spec.composite_height,
            ],
            "files": media_files,
        },
        "checks": checks,
        "wall_seconds": time.perf_counter() - started,
        "development_only": True,
        "heldout_accessed": False,
        "ok": all(checks.values()),
    }


def _run_oc_pool_confirmation(
    *,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    ensemble: Any,
    selector: Any,
    opportunity_selector: Any,
    spec: Any,
    xwam_provider: Any,
    collision_checker: Any,
    xwam_geometry_converter: Any,
    screen_report: dict[str, Any],
) -> dict[str, Any]:
    from cowam.coordination.v031 import V031OracleCoordinationLabeler
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.learned.dual_source_runtime import validate_score_mapping
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import (
        evaluate_xwam_static_geometry,
        xwam_hold_action,
    )

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observation = adapter.observe()
    initial_state = np.asarray(observation.state, dtype=np.float64)
    initial_step = int(task.take_action_cnt)
    initial_progress = adapter.get_task_progress()
    _save_observation(args.output_dir / "observation.npz", observation)

    replan_root = args.output_dir / "replan-000"
    candidates, xwam_result, proposal_manifest, proposal_seconds = (
        _xwam_proposal_bundle(
            args=args,
            provider=xwam_provider,
            task=task,
            replan_index=0,
            output_dir=replan_root,
        )
    )
    candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
    candidate_digest = _candidate_digest(candidates)
    if xwam_result.pool_digest != screen_report["pool_digest_sha256"]:
        raise ValueError("Confirmation pool digest differs from the frozen screen pool")
    if list(candidate_ids) != screen_report["candidate_ids"]:
        raise ValueError("Confirmation candidate order differs from the frozen screen")
    if candidate_digest != screen_report["candidate_digest"]:
        raise ValueError("Confirmation execution candidates differ from the frozen screen")
    if not xwam_result.cache_hit:
        raise ValueError("Confirmation must integrity-load the persisted screen pool")

    current_scores, current_diagnostics = ensemble.score_xwam_variant(
        observation,
        xwam_result.pool,
        verifier="current_only",
    )
    future_scores, future_diagnostics = ensemble.score_xwam_variant(
        observation,
        xwam_result.pool,
        verifier="learned_future",
        opportunity_config=opportunity_selector.config,
    )
    consensus_scores, consensus_diagnostics = (
        ensemble.score_xwam_future_consensus(xwam_result.pool)
    )
    validate_score_mapping(current_scores)
    validate_score_mapping(future_scores)

    geometry = evaluate_xwam_static_geometry(
        xwam_result.pool,
        converter=xwam_geometry_converter,
        collision_checker=collision_checker,
        current_qpos=initial_state,
    )
    hold_action = xwam_hold_action(xwam_result.observation)
    decision_specs = (
        ("xwam_top1", future_scores, (), None, None),
        (
            "xwam_static_collision",
            future_scores,
            geometry.collision_results,
            None,
            None,
        ),
        ("xwam_current_action", current_scores, (), None, None),
        ("xwam_future_consensus", consensus_scores, (), None, None),
        ("xwam_cowam", future_scores, (), None, None),
        (
            "xwam_oc_cowam",
            future_scores,
            (),
            opportunity_selector,
            future_diagnostics,
        ),
    )
    decisions: dict[str, dict[str, Any]] = {}
    for branch_name, scores, static_results, oc_selector, diagnostics in decision_specs:
        selected_id, _, payload = _selection_payload(
            branch_name=branch_name,
            candidates=candidates,
            scores=scores,
            selector=selector,
            current_state=hold_action,
            static_collision_results=static_results,
            opportunity_selector=oc_selector,
            score_diagnostics=diagnostics,
        )
        decisions[branch_name] = {
            "selected_candidate_id": selected_id,
            "selection": payload,
        }
    frozen_decisions_at = time.perf_counter()
    if (
        decisions["xwam_oc_cowam"]["selected_candidate_id"]
        != screen_report["selected_candidate_id"]
    ):
        raise ValueError("OC-CoWAM confirmation decision differs from frozen screen")

    labeler = V031OracleCoordinationLabeler(
        spec,
        initial_contacts=adapter.get_contacts(),
        initial_object_states=adapter.get_object_states(),
        initial_progress=initial_progress,
        initial_agent_states=adapter.get_agent_states(),
    )
    oracle_started_at = time.perf_counter()
    futures = OraclePredictor(adapter).predict_batch_resilient(
        observation,
        candidates,
        execution_exceptions=(RuntimeError, ValueError, AssertionError, IndexError),
    )
    labels = tuple(labeler.label(future) for future in futures)
    oracle_seconds = time.perf_counter() - oracle_started_at
    oracle_candidate_id = select_oracle_candidate(labels)
    decisions["xwam_oracle"] = {
        "selected_candidate_id": oracle_candidate_id,
        "selection": {
            "selected_candidate_id": oracle_candidate_id,
            "fallback_used": False,
            "reason": "oracle_upper_bound",
            "ranking": [oracle_candidate_id],
        },
    }

    baseline_id = candidate_ids[0]
    label_by_id = {label.candidate_id: label for label in labels}
    baseline_label = label_by_id[baseline_id]
    rows = []
    for branch_name, decision in decisions.items():
        selected_id = decision["selected_candidate_id"]
        selected_label = label_by_id.get(selected_id)
        audit = _post_selection_audit(
            labels,
            future_scores,
            baseline_candidate_id=baseline_id,
            selected_candidate_id=selected_id,
        )
        rows.append(
            {
                "branch": branch_name,
                "baseline_candidate_id": baseline_id,
                "selected_candidate_id": selected_id,
                "intervention": selected_id not in {None, baseline_id},
                "fallback_used": selected_id is None,
                "selection": decision["selection"],
                "coordination_valid": (
                    bool(selected_label.coordination_valid)
                    if selected_label is not None
                    else None
                ),
                "task_success_in_horizon": (
                    bool(selected_label.task_success)
                    if selected_label is not None
                    else None
                ),
                "progress_delta": (
                    float(selected_label.progress_delta)
                    if selected_label is not None
                    else None
                ),
                "coordination_harm": bool(
                    selected_label is not None
                    and baseline_label.coordination_valid
                    and not selected_label.coordination_valid
                ),
                "task_success_harm": bool(
                    selected_label is not None
                    and baseline_label.task_success
                    and not selected_label.task_success
                ),
                "post_selection_oracle_audit": audit,
            }
        )

    restored = np.asarray(adapter.observe().state, dtype=np.float64)
    restore_error = float(np.max(np.abs(restored - initial_state)))
    net_simulator_actions = int(task.take_action_cnt) - initial_step
    oracle_action_steps = sum(
        int(future.metadata.get("executed_horizon", 0)) for future in futures
    )
    failure_count = sum(
        bool(future.metadata.get("execution_failed")) for future in futures
    )
    score_path = replan_root / "same_pool_selector_scores.json"
    labels_path = replan_root / "oracle_labels.json"
    _write_json(
        score_path,
        {
            "current_action": {
                "scores": to_jsonable(current_scores),
                "diagnostics": to_jsonable(current_diagnostics),
            },
            "learned_future": {
                "scores": to_jsonable(future_scores),
                "diagnostics": to_jsonable(future_diagnostics),
            },
            "future_consensus": {
                "scores": to_jsonable(consensus_scores),
                "diagnostics": to_jsonable(consensus_diagnostics),
            },
            "static_geometry": {
                "results": [
                    result.to_dict() for result in geometry.collision_results
                ],
                "conversions": [
                    conversion.to_dict() for conversion in geometry.conversions
                ],
            },
            "decisions": decisions,
        },
    )
    _write_json(labels_path, [to_jsonable(label) for label in labels])
    checks = {
        "screen_report_ok": bool(screen_report["ok"]),
        "screen_assignment_matches": (
            str(screen_report["task"]),
            int(screen_report["seed"]),
        )
        == (args.task, args.seed),
        "screen_selection_frozen_before_oracle": bool(
            screen_report["selection_finalized_before_oracle"]
        ),
        "pool_cache_hit": bool(xwam_result.cache_hit),
        "pool_digest_matches_screen": (
            xwam_result.pool_digest == screen_report["pool_digest_sha256"]
        ),
        "candidate_order_matches_screen": (
            list(candidate_ids) == screen_report["candidate_ids"]
        ),
        "oc_decision_matches_screen": (
            decisions["xwam_oc_cowam"]["selected_candidate_id"]
            == screen_report["selected_candidate_id"]
        ),
        "six_non_oracle_decisions_frozen_before_oracle": (
            frozen_decisions_at <= oracle_started_at
        ),
        "seven_selectors_present": len(rows) == 7,
        "one_oracle_batch": len(futures) == len(candidates),
        "oracle_labels_cover_pool": set(label_by_id) == set(candidate_ids),
        "no_selected_action_executed": net_simulator_actions == 0,
        "state_restored": restore_error <= args.state_tolerance,
        "scores_persisted": score_path.is_file(),
        "labels_persisted": labels_path.is_file(),
    }
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-paper-first-same-pool-confirmation-case-v0.2",
        "framework_id": args.protocol["framework_id"],
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": hashlib.sha256(
            args.protocol_config.read_bytes()
        ).hexdigest(),
        "screen_report": str(args.screen_report),
        "screen_report_sha256": hashlib.sha256(
            args.screen_report.read_bytes()
        ).hexdigest(),
        "split_role": args.split_role,
        "task": args.task,
        "seed": args.seed,
        "fixed_control": bool(args.confirmation_control),
        "candidate_count": len(candidates),
        "candidate_ids": list(candidate_ids),
        "candidate_digest": candidate_digest,
        "pool_digest_sha256": xwam_result.pool_digest,
        "proposal_manifest": proposal_manifest,
        "proposal_seconds": proposal_seconds,
        "score_path": str(score_path),
        "oracle_labels_path": str(labels_path),
        "oracle_accessed": True,
        "oracle_batch_count": 1,
        "oracle_candidate_rollout_count": len(futures),
        "oracle_simulator_action_steps_evaluated": oracle_action_steps,
        "oracle_candidate_execution_failure_count": failure_count,
        "oracle_seconds": oracle_seconds,
        "selection_finalized_before_oracle": True,
        "simulator_actions_executed_after_selection": 0,
        "net_simulator_actions_after_restore": net_simulator_actions,
        "initial_state_restore_max_abs": restore_error,
        "rows": rows,
        "checks": checks,
        "wall_seconds": time.perf_counter() - started,
        "development_only": True,
        "heldout_accessed": False,
        "ok": all(checks.values()),
    }


def _run_oc_opportunity_scaling(
    *,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    ensemble: Any,
    selector: Any,
    opportunity_selector: Any,
    spec: Any,
    xwam_provider: Any,
    collision_checker: Any,
    xwam_geometry_converter: Any,
) -> dict[str, Any]:
    from cowam.coordination.v031 import V031OracleCoordinationLabeler
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.learned.dual_source_runtime import validate_score_mapping
    from cowam.media import MediaSpec, capture_rgb_views, compose_camera_grid
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import (
        evaluate_xwam_static_geometry,
        xwam_hold_action,
        xwam_pool_digest,
    )
    from cowam.xwam_runtime import XWAMCandidatePool

    started = time.perf_counter()
    scaling = args.protocol["opportunity_scaling"]
    candidate_counts = tuple(int(value) for value in scaling["candidate_counts"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observation = adapter.observe()
    initial_state = np.asarray(observation.state, dtype=np.float64)
    initial_step = int(task.take_action_cnt)
    initial_progress = adapter.get_task_progress()
    _save_observation(args.output_dir / "observation.npz", observation)

    media_spec = MediaSpec.from_mapping(args.protocol["runtime"]["media"])
    views = capture_rgb_views(observation, media_spec)
    media_dir = args.output_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    media_files = {}
    for camera_name, frame in views.items():
        path = media_dir / f"{camera_name}_initial.png"
        imageio.imwrite(path, frame)
        media_files[camera_name] = str(path)
    composite = compose_camera_grid(views, media_spec.camera_names)
    composite_path = media_dir / "composite_initial.png"
    imageio.imwrite(composite_path, composite)
    media_files["composite"] = str(composite_path)

    replan_root = args.output_dir / "replan-000"
    candidates, xwam_result, proposal_manifest, proposal_seconds = (
        _xwam_proposal_bundle(
            args=args,
            provider=xwam_provider,
            task=task,
            replan_index=0,
            output_dir=replan_root,
        )
    )
    max_count = candidate_counts[-1]
    if len(candidates) != max_count:
        raise ValueError("Opportunity-scaling request returned the wrong pool size")
    candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
    geometry = evaluate_xwam_static_geometry(
        xwam_result.pool,
        converter=xwam_geometry_converter,
        collision_checker=collision_checker,
        current_qpos=initial_state,
    )
    hold_action = xwam_hold_action(xwam_result.observation)

    frozen_by_k: dict[str, dict[str, Any]] = {}
    prefix_pools: dict[int, Any] = {}
    future_scores_by_k: dict[int, dict[str, Any]] = {}
    for count in candidate_counts:
        prefix_pool = XWAMCandidatePool(
            sources=xwam_result.pool.sources[:count],
            samples=xwam_result.pool.samples[:count],
        )
        prefix_pools[count] = prefix_pool
        prefix_candidates = prefix_pool.candidates
        current_scores, current_diagnostics = ensemble.score_xwam_variant(
            observation,
            prefix_pool,
            verifier="current_only",
        )
        future_scores, future_diagnostics = ensemble.score_xwam_variant(
            observation,
            prefix_pool,
            verifier="learned_future",
            opportunity_config=opportunity_selector.config,
        )
        consensus_scores, consensus_diagnostics = (
            ensemble.score_xwam_future_consensus(prefix_pool)
        )
        validate_score_mapping(current_scores)
        validate_score_mapping(future_scores)
        future_scores_by_k[count] = future_scores
        decision_specs = (
            ("xwam_top1", future_scores, (), None, None),
            (
                "xwam_static_collision",
                future_scores,
                geometry.collision_results[:count],
                None,
                None,
            ),
            ("xwam_current_action", current_scores, (), None, None),
            ("xwam_future_consensus", consensus_scores, (), None, None),
            ("xwam_cowam", future_scores, (), None, None),
            (
                "xwam_oc_cowam",
                future_scores,
                (),
                opportunity_selector,
                future_diagnostics,
            ),
        )
        decisions = {}
        for branch_name, scores, static_results, oc_selector, diagnostics in decision_specs:
            selected_id, _, payload = _selection_payload(
                branch_name=branch_name,
                candidates=prefix_candidates,
                scores=scores,
                selector=selector,
                current_state=hold_action,
                static_collision_results=static_results,
                opportunity_selector=oc_selector,
                score_diagnostics=diagnostics,
            )
            decisions[branch_name] = {
                "selected_candidate_id": selected_id,
                "selection": payload,
            }
        frozen_by_k[str(count)] = {
            "candidate_ids": [
                candidate.candidate_id for candidate in prefix_candidates
            ],
            "candidate_digest": _candidate_digest(prefix_candidates),
            "pool_digest_sha256": xwam_pool_digest(prefix_pool),
            "scores": {
                "current_action": {
                    "scores": to_jsonable(current_scores),
                    "diagnostics": to_jsonable(current_diagnostics),
                },
                "learned_future": {
                    "scores": to_jsonable(future_scores),
                    "diagnostics": to_jsonable(future_diagnostics),
                },
                "future_consensus": {
                    "scores": to_jsonable(consensus_scores),
                    "diagnostics": to_jsonable(consensus_diagnostics),
                },
                "static_geometry": {
                    "results": [
                        result.to_dict()
                        for result in geometry.collision_results[:count]
                    ],
                    "conversions": [
                        conversion.to_dict()
                        for conversion in geometry.conversions[:count]
                    ],
                },
            },
            "decisions": decisions,
        }
    pre_oracle_path = replan_root / "prefix_decisions_pre_oracle.json"
    _write_json(
        pre_oracle_path,
        {
            "candidate_counts": list(candidate_counts),
            "max_pool_digest_sha256": xwam_result.pool_digest,
            "frozen_by_k": frozen_by_k,
        },
    )
    pre_oracle_sha256 = hashlib.sha256(pre_oracle_path.read_bytes()).hexdigest()
    frozen_decisions_at = time.perf_counter()

    labeler = V031OracleCoordinationLabeler(
        spec,
        initial_contacts=adapter.get_contacts(),
        initial_object_states=adapter.get_object_states(),
        initial_progress=initial_progress,
        initial_agent_states=adapter.get_agent_states(),
    )
    oracle_started_at = time.perf_counter()
    futures = OraclePredictor(adapter).predict_batch_resilient(
        observation,
        candidates,
        execution_exceptions=(RuntimeError, ValueError, AssertionError, IndexError),
    )
    labels = tuple(labeler.label(future) for future in futures)
    oracle_seconds = time.perf_counter() - oracle_started_at
    labels_path = replan_root / "oracle_labels_max_pool.json"
    _write_json(labels_path, [to_jsonable(label) for label in labels])

    rows_by_k: dict[str, list[dict[str, Any]]] = {}
    opportunity_by_k: dict[str, dict[str, Any]] = {}
    for count in candidate_counts:
        prefix_labels = labels[:count]
        prefix_candidates = prefix_pools[count].candidates
        prefix_ids = tuple(candidate.candidate_id for candidate in prefix_candidates)
        baseline_id = prefix_ids[0]
        label_by_id = {label.candidate_id: label for label in prefix_labels}
        baseline_label = label_by_id[baseline_id]
        decisions = copy.deepcopy(frozen_by_k[str(count)]["decisions"])
        oracle_candidate_id = select_oracle_candidate(prefix_labels)
        decisions["xwam_oracle"] = {
            "selected_candidate_id": oracle_candidate_id,
            "selection": {
                "selected_candidate_id": oracle_candidate_id,
                "fallback_used": False,
                "reason": "oracle_upper_bound",
                "ranking": [oracle_candidate_id],
            },
        }
        rows = []
        for branch_name, decision in decisions.items():
            selected_id = decision["selected_candidate_id"]
            selected_label = label_by_id.get(selected_id)
            audit = _post_selection_audit(
                prefix_labels,
                future_scores_by_k[count],
                baseline_candidate_id=baseline_id,
                selected_candidate_id=selected_id,
            )
            rows.append(
                {
                    "branch": branch_name,
                    "baseline_candidate_id": baseline_id,
                    "selected_candidate_id": selected_id,
                    "intervention": selected_id not in {None, baseline_id},
                    "fallback_used": selected_id is None,
                    "selection": decision["selection"],
                    "coordination_valid": (
                        bool(selected_label.coordination_valid)
                        if selected_label is not None
                        else None
                    ),
                    "task_success_in_horizon": (
                        bool(selected_label.task_success)
                        if selected_label is not None
                        else None
                    ),
                    "progress_delta": (
                        float(selected_label.progress_delta)
                        if selected_label is not None
                        else None
                    ),
                    "coordination_harm": bool(
                        selected_label is not None
                        and baseline_label.coordination_valid
                        and not selected_label.coordination_valid
                    ),
                    "task_success_harm": bool(
                        selected_label is not None
                        and baseline_label.task_success
                        and not selected_label.task_success
                    ),
                    "post_selection_oracle_audit": audit,
                }
            )
        rows_by_k[str(count)] = rows
        top1 = next(row for row in rows if row["branch"] == "xwam_top1")
        audit = top1["post_selection_oracle_audit"]
        opportunity_by_k[str(count)] = {
            "coordination": bool(audit["coordination_rescue_opportunity"]),
            "task_success": bool(audit["task_success_rescue_opportunity"]),
            "union": bool(
                audit["coordination_rescue_opportunity"]
                or audit["task_success_rescue_opportunity"]
            ),
            "coordination_valid_candidate_count": int(
                audit["coordination_valid_candidate_count"]
            ),
            "task_success_candidate_count": int(
                audit["task_success_candidate_count"]
            ),
        }

    restored = np.asarray(adapter.observe().state, dtype=np.float64)
    restore_error = float(np.max(np.abs(restored - initial_state)))
    net_simulator_actions = int(task.take_action_cnt) - initial_step
    oracle_action_steps = sum(
        int(future.metadata.get("executed_horizon", 0)) for future in futures
    )
    failure_count = sum(
        bool(future.metadata.get("execution_failed")) for future in futures
    )
    checks = {
        "max_candidate_count_matches": len(candidates) == max_count,
        "candidate_ids_unique": len(set(candidate_ids)) == max_count,
        "nested_prefixes_exact": all(
            frozen_by_k[str(count)]["candidate_ids"] == list(candidate_ids[:count])
            for count in candidate_counts
        ),
        "six_non_oracle_decisions_per_prefix": all(
            len(frozen_by_k[str(count)]["decisions"]) == 6
            for count in candidate_counts
        ),
        "all_non_oracle_decisions_frozen_before_oracle": (
            frozen_decisions_at <= oracle_started_at
        ),
        "pre_oracle_artifact_immutable": (
            hashlib.sha256(pre_oracle_path.read_bytes()).hexdigest()
            == pre_oracle_sha256
        ),
        "one_oracle_batch_for_max_pool": len(futures) == max_count,
        "oracle_labels_cover_max_pool": {
            label.candidate_id for label in labels
        }
        == set(candidate_ids),
        "seven_selectors_per_prefix": all(
            len(rows_by_k[str(count)]) == 7 for count in candidate_counts
        ),
        "no_selected_action_executed": net_simulator_actions == 0,
        "state_restored": restore_error <= args.state_tolerance,
        "all_initial_camera_pngs_present": all(
            Path(path).is_file() for path in media_files.values()
        ),
        "heldout_not_accessed": True,
    }
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-opportunity-scaling-case-v0.1",
        "framework_id": args.protocol["framework_id"],
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": hashlib.sha256(
            args.protocol_config.read_bytes()
        ).hexdigest(),
        "split_role": args.split_role,
        "task": args.task,
        "seed": args.seed,
        "candidate_counts": list(candidate_counts),
        "primary_candidate_count": max_count,
        "candidate_ids": list(candidate_ids),
        "generation_seeds": list(xwam_result.generation_seeds),
        "candidate_digest": _candidate_digest(candidates),
        "pool_digest_sha256": xwam_result.pool_digest,
        "proposal_manifest": proposal_manifest,
        "proposal_seconds": proposal_seconds,
        "pre_oracle_decisions_path": str(pre_oracle_path),
        "pre_oracle_decisions_sha256": pre_oracle_sha256,
        "oracle_labels_path": str(labels_path),
        "oracle_accessed": True,
        "oracle_batch_count": 1,
        "oracle_candidate_rollout_count": len(futures),
        "oracle_simulator_action_steps_evaluated": oracle_action_steps,
        "oracle_candidate_execution_failure_count": failure_count,
        "oracle_seconds": oracle_seconds,
        "selection_finalized_before_oracle": True,
        "simulator_actions_executed_after_selection": 0,
        "net_simulator_actions_after_restore": net_simulator_actions,
        "initial_state_restore_max_abs": restore_error,
        "frozen_by_k": frozen_by_k,
        "rows_by_k": rows_by_k,
        "opportunity_by_k": opportunity_by_k,
        "media": {
            "source_resolution": [media_spec.width, media_spec.height],
            "composite_resolution": [
                media_spec.composite_width,
                media_spec.composite_height,
            ],
            "files": media_files,
        },
        "checks": checks,
        "wall_seconds": time.perf_counter() - started,
        "development_only": True,
        "claim_eligible": args.split_role == "discovery",
        "heldout_accessed": False,
        "ok": all(checks.values()),
    }


def _run_oc_phase_map(
    *,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    ensemble: Any,
    selector: Any,
    opportunity_selector: Any,
    spec: Any,
    xwam_provider: Any,
    collision_checker: Any,
    xwam_geometry_converter: Any,
) -> dict[str, Any]:
    from cowam.coordination.v031 import V031OracleCoordinationLabeler
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.learned.dual_source_runtime import validate_score_mapping
    from cowam.media import MediaSpec, MultiCameraRecorder, validate_media_manifest
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import (
        evaluate_xwam_static_geometry,
        xwam_hold_action,
    )

    started = time.perf_counter()
    phase_map = args.protocol["phase_map"]
    candidate_count = int(phase_map["candidate_count"])
    maximum_replans = int(phase_map["maximum_replans"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    branch_start_step = int(task.take_action_cnt)
    effective_limit = min(
        int(task.step_lim),
        branch_start_step + int(args.max_branch_steps),
    )
    media_spec = MediaSpec.from_mapping(args.protocol["runtime"]["media"])
    recorder = MultiCameraRecorder(media_spec)
    recorder.append(adapter.observe(), events=("initial",))

    replans: list[dict[str, Any]] = []
    total_oracle_rollouts = 0
    total_oracle_failures = 0
    total_oracle_action_steps = 0
    restore_errors: list[float] = []
    stop_reason = "maximum_replans"

    while (
        len(replans) < maximum_replans
        and task.take_action_cnt < effective_limit
        and not adapter.get_success()
    ):
        replan_index = len(replans)
        replan_root = args.output_dir / "replans" / f"replan-{replan_index:03d}"
        replan_root.mkdir(parents=True, exist_ok=True)
        observation = adapter.observe()
        recorder.append(observation, events=(f"decision_{replan_index}",))
        initial_state = np.asarray(observation.state, dtype=np.float64)
        initial_step = int(task.take_action_cnt)
        initial_progress = adapter.get_task_progress()
        _save_observation(replan_root / "observation.npz", observation)

        candidates, xwam_result, proposal_manifest, proposal_seconds = (
            _xwam_proposal_bundle(
                args=args,
                provider=xwam_provider,
                task=task,
                replan_index=replan_index,
                output_dir=replan_root,
            )
        )
        if len(candidates) != candidate_count:
            raise ValueError("Phase-map request returned the wrong pool size")
        candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
        if len(set(candidate_ids)) != candidate_count:
            raise ValueError("Phase-map candidate identities are not unique")
        geometry = evaluate_xwam_static_geometry(
            xwam_result.pool,
            converter=xwam_geometry_converter,
            collision_checker=collision_checker,
            current_qpos=initial_state,
        )
        hold_action = xwam_hold_action(xwam_result.observation)
        current_scores, current_diagnostics = ensemble.score_xwam_variant(
            observation,
            xwam_result.pool,
            verifier="current_only",
        )
        future_scores, future_diagnostics = ensemble.score_xwam_variant(
            observation,
            xwam_result.pool,
            verifier="learned_future",
            opportunity_config=opportunity_selector.config,
        )
        consensus_scores, consensus_diagnostics = (
            ensemble.score_xwam_future_consensus(xwam_result.pool)
        )
        validate_score_mapping(current_scores)
        validate_score_mapping(future_scores)
        decision_specs = (
            ("xwam_top1", future_scores, (), None, None),
            (
                "xwam_static_collision",
                future_scores,
                geometry.collision_results,
                None,
                None,
            ),
            ("xwam_current_action", current_scores, (), None, None),
            ("xwam_future_consensus", consensus_scores, (), None, None),
            ("xwam_cowam", future_scores, (), None, None),
            (
                "xwam_oc_cowam",
                future_scores,
                (),
                opportunity_selector,
                future_diagnostics,
            ),
        )
        decisions: dict[str, dict[str, Any]] = {}
        for branch_name, scores, static_results, oc_selector, diagnostics in decision_specs:
            selected_id, _, payload = _selection_payload(
                branch_name=branch_name,
                candidates=candidates,
                scores=scores,
                selector=selector,
                current_state=hold_action,
                static_collision_results=static_results,
                opportunity_selector=oc_selector,
                score_diagnostics=diagnostics,
            )
            decisions[branch_name] = {
                "selected_candidate_id": selected_id,
                "selection": payload,
            }
        pre_oracle_path = replan_root / "decisions_pre_oracle.json"
        _write_json(
            pre_oracle_path,
            {
                "candidate_ids": list(candidate_ids),
                "candidate_digest": _candidate_digest(candidates),
                "pool_digest_sha256": xwam_result.pool_digest,
                "scores": {
                    "current_action": {
                        "scores": to_jsonable(current_scores),
                        "diagnostics": to_jsonable(current_diagnostics),
                    },
                    "learned_future": {
                        "scores": to_jsonable(future_scores),
                        "diagnostics": to_jsonable(future_diagnostics),
                    },
                    "future_consensus": {
                        "scores": to_jsonable(consensus_scores),
                        "diagnostics": to_jsonable(consensus_diagnostics),
                    },
                    "static_geometry": {
                        "results": [
                            result.to_dict() for result in geometry.collision_results
                        ],
                        "conversions": [
                            conversion.to_dict() for conversion in geometry.conversions
                        ],
                    },
                },
                "decisions": decisions,
            },
        )
        pre_oracle_sha256 = hashlib.sha256(pre_oracle_path.read_bytes()).hexdigest()
        frozen_decisions_at = time.perf_counter()

        labeler = V031OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=initial_progress,
            initial_agent_states=adapter.get_agent_states(),
        )
        oracle_started_at = time.perf_counter()
        futures = OraclePredictor(adapter).predict_batch_resilient(
            observation,
            candidates,
            execution_exceptions=(RuntimeError, ValueError, AssertionError, IndexError),
        )
        labels = tuple(labeler.label(future) for future in futures)
        oracle_seconds = time.perf_counter() - oracle_started_at
        total_oracle_rollouts += len(futures)
        total_oracle_failures += sum(
            bool(future.metadata.get("execution_failed")) for future in futures
        )
        total_oracle_action_steps += sum(
            int(future.metadata.get("executed_horizon", 0)) for future in futures
        )
        labels_path = replan_root / "oracle_labels.json"
        _write_json(labels_path, [to_jsonable(label) for label in labels])

        label_by_id = {label.candidate_id: label for label in labels}
        baseline_id = candidate_ids[0]
        baseline_label = label_by_id[baseline_id]
        oracle_candidate_id = select_oracle_candidate(labels)
        all_decisions = copy.deepcopy(decisions)
        all_decisions["xwam_oracle"] = {
            "selected_candidate_id": oracle_candidate_id,
            "selection": {
                "selected_candidate_id": oracle_candidate_id,
                "fallback_used": False,
                "reason": "oracle_upper_bound",
                "ranking": [oracle_candidate_id],
            },
        }
        rows = []
        for branch_name, decision in all_decisions.items():
            selected_id = decision["selected_candidate_id"]
            selected_label = label_by_id.get(selected_id)
            audit = _post_selection_audit(
                labels,
                future_scores,
                baseline_candidate_id=baseline_id,
                selected_candidate_id=selected_id,
            )
            rows.append(
                {
                    "branch": branch_name,
                    "baseline_candidate_id": baseline_id,
                    "selected_candidate_id": selected_id,
                    "intervention": selected_id not in {None, baseline_id},
                    "fallback_used": selected_id is None,
                    "selection": decision["selection"],
                    "coordination_valid": (
                        bool(selected_label.coordination_valid)
                        if selected_label is not None
                        else None
                    ),
                    "task_success_in_horizon": (
                        bool(selected_label.task_success)
                        if selected_label is not None
                        else None
                    ),
                    "progress_delta": (
                        float(selected_label.progress_delta)
                        if selected_label is not None
                        else None
                    ),
                    "coordination_harm": bool(
                        selected_label is not None
                        and baseline_label.coordination_valid
                        and not selected_label.coordination_valid
                    ),
                    "task_success_harm": bool(
                        selected_label is not None
                        and baseline_label.task_success
                        and not selected_label.task_success
                    ),
                    "post_selection_oracle_audit": audit,
                }
            )
        top1_row = next(row for row in rows if row["branch"] == "xwam_top1")
        top1_audit = top1_row["post_selection_oracle_audit"]
        opportunity = {
            "coordination": bool(top1_audit["coordination_rescue_opportunity"]),
            "task_success": bool(top1_audit["task_success_rescue_opportunity"]),
            "union": bool(
                top1_audit["coordination_rescue_opportunity"]
                or top1_audit["task_success_rescue_opportunity"]
            ),
            "coordination_valid_candidate_count": int(
                top1_audit["coordination_valid_candidate_count"]
            ),
            "task_success_candidate_count": int(
                top1_audit["task_success_candidate_count"]
            ),
        }
        if opportunity["union"]:
            recorder.mark_event(f"oracle_opportunity_decision_{replan_index}")

        restored = np.asarray(adapter.observe().state, dtype=np.float64)
        restore_error = float(np.max(np.abs(restored - initial_state)))
        restore_errors.append(restore_error)
        restored_step = int(task.take_action_cnt)
        pre_execution_ok = (
            restore_error <= args.state_tolerance and restored_step == initial_step
        )

        carrier = candidates[0]
        executed_actions: list[tuple[float, ...]] = []
        execution = []
        for action_index, action in enumerate(carrier.actions[: args.replan_steps]):
            action_values = tuple(float(value) for value in action)
            executed_actions.append(action_values)
            next_observation = adapter.step(action)
            recorder.append(
                next_observation,
                events=("task_success",) if adapter.get_success() else (),
            )
            execution.append(
                {
                    "action_index": action_index,
                    "policy_step": int(next_observation.step),
                    "progress": adapter.get_task_progress(),
                    "task_success": adapter.get_success(),
                }
            )
            if adapter.get_success() or task.take_action_cnt >= effective_limit:
                break
        expected_prefix = tuple(
            tuple(float(value) for value in action)
            for action in carrier.actions[: len(executed_actions)]
        )
        carrier_execution_identity = tuple(executed_actions) == expected_prefix
        checks = {
            "candidate_count_matches": len(candidates) == candidate_count,
            "candidate_ids_unique": len(set(candidate_ids)) == candidate_count,
            "six_non_oracle_decisions": len(decisions) == 6,
            "all_non_oracle_decisions_frozen_before_oracle": (
                frozen_decisions_at <= oracle_started_at
            ),
            "pre_oracle_artifact_immutable": (
                hashlib.sha256(pre_oracle_path.read_bytes()).hexdigest()
                == pre_oracle_sha256
            ),
            "one_oracle_batch": len(futures) == candidate_count,
            "oracle_labels_cover_pool": set(label_by_id) == set(candidate_ids),
            "seven_selectors": len(rows) == 7,
            "state_and_step_restored_before_carrier": pre_execution_ok,
            "carrier_is_policy_top1": carrier.candidate_id == baseline_id,
            "carrier_execution_identity": carrier_execution_identity,
            "selector_choices_do_not_control_carrier": True,
            "heldout_not_accessed": True,
        }
        summary = {
            "schema_version": "0.1.0",
            "replan_index": replan_index,
            "decision_stage": replan_index,
            "policy_step_before": initial_step,
            "policy_step_after": int(task.take_action_cnt),
            "initial_progress": initial_progress,
            "progress_after": adapter.get_task_progress(),
            "task_success_after": adapter.get_success(),
            "candidate_ids": list(candidate_ids),
            "candidate_digest": _candidate_digest(candidates),
            "pool_digest_sha256": xwam_result.pool_digest,
            "generation_seeds": list(xwam_result.generation_seeds),
            "proposal_manifest": proposal_manifest,
            "proposal_seconds": proposal_seconds,
            "pre_oracle_decisions_path": str(pre_oracle_path),
            "pre_oracle_decisions_sha256": pre_oracle_sha256,
            "oracle_labels_path": str(labels_path),
            "oracle_seconds": oracle_seconds,
            "oracle_candidate_execution_failure_count": sum(
                bool(future.metadata.get("execution_failed")) for future in futures
            ),
            "oracle_simulator_action_steps_evaluated": sum(
                int(future.metadata.get("executed_horizon", 0))
                for future in futures
            ),
            "oracle_restore_state_max_abs": restore_error,
            "rows": rows,
            "opportunity": opportunity,
            "carrier_candidate_id": carrier.candidate_id,
            "carrier_executed_action_count": len(executed_actions),
            "carrier_executed_action_sha256": _action_sequence_digest(
                executed_actions
            ),
            "execution": execution,
            "checks": checks,
            "ok": all(checks.values()),
        }
        _write_json(replan_root / "summary.json", summary)
        replans.append(summary)
        print(
            f"phase_map task={args.task} seed={args.seed} "
            f"decision={replan_index} step={task.take_action_cnt} "
            f"opportunity={opportunity['union']} success={adapter.get_success()}",
            flush=True,
        )

    if adapter.get_success():
        stop_reason = "task_success"
    elif task.take_action_cnt >= effective_limit:
        stop_reason = "step_limit"
    recorder.mark_event(
        "task_success" if adapter.get_success() else f"terminal_{stop_reason}"
    )
    prefix = f"cowam_e9a_{args.task}_s{args.seed}_common_top1_carrier"
    media_manifest = recorder.export(args.output_dir / "media", prefix=prefix)
    media_qa = validate_media_manifest(media_manifest)
    _write_json(
        args.output_dir / "media" / f"{prefix}__media_qa.json",
        media_qa,
    )
    checks = {
        "at_least_one_replan": bool(replans),
        "maximum_replans_respected": len(replans) <= maximum_replans,
        "all_replans_ok": bool(replans) and all(item["ok"] for item in replans),
        "oracle_batch_count_matches_replans": (
            total_oracle_rollouts == candidate_count * len(replans)
        ),
        "carrier_only_policy_top1": all(
            item["carrier_candidate_id"] == item["candidate_ids"][0]
            for item in replans
        ),
        "maximum_oracle_restore_error": (
            max(restore_errors, default=0.0) <= args.state_tolerance
        ),
        "media_qa": bool(media_qa["passed"]),
        "heldout_not_accessed": True,
    }
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-phase-map-case-v0.1",
        "framework_id": args.protocol["framework_id"],
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": hashlib.sha256(
            args.protocol_config.read_bytes()
        ).hexdigest(),
        "split_role": args.split_role,
        "task": args.task,
        "seed": args.seed,
        "candidate_count": candidate_count,
        "maximum_replans": maximum_replans,
        "carrier_branch": "xwam_top1",
        "selector_choices_control_carrier": False,
        "replan_count": len(replans),
        "stop_reason": stop_reason,
        "task_success": adapter.get_success(),
        "final_step": int(task.take_action_cnt),
        "final_progress": adapter.get_task_progress(),
        "oracle_accessed": True,
        "oracle_batch_count": len(replans),
        "oracle_candidate_rollout_count": total_oracle_rollouts,
        "oracle_candidate_execution_failure_count": total_oracle_failures,
        "oracle_simulator_action_steps_evaluated": total_oracle_action_steps,
        "selection_finalized_before_oracle": True,
        "simulator_actions_executed_after_selection": (
            int(task.take_action_cnt) - branch_start_step
        ),
        "maximum_oracle_restore_state_abs": max(restore_errors, default=0.0),
        "replans": replans,
        "media_manifest": media_manifest,
        "media_qa": media_qa,
        "checks": checks,
        "wall_seconds": time.perf_counter() - started,
        "development_only": True,
        "claim_eligible": args.split_role == "discovery",
        "heldout_accessed": False,
        "ok": all(checks.values()),
    }


def _run_oc_guided_headroom(
    *,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    ensemble: Any,
    selector: Any,
    opportunity_selector: Any,
    spec: Any,
    xwam_provider: Any,
    collision_checker: Any,
    xwam_geometry_converter: Any,
) -> dict[str, Any]:
    from cowam.coordination.v031 import V031OracleCoordinationLabeler
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.guided_xwam import (
        nested_guided_generation_seeds,
        validate_cfg_schedule,
    )
    from cowam.learned.dual_source_runtime import validate_score_mapping
    from cowam.learned.opportunity_selector import select_guided_expansion
    from cowam.media import MediaSpec, MultiCameraRecorder, validate_media_manifest
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import (
        evaluate_xwam_static_geometry,
        xwam_generation_seeds,
        xwam_hold_action,
        xwam_pool_digest,
    )
    from cowam.xwam_runtime import XWAMCandidatePool

    started = time.perf_counter()
    guided = args.protocol["guided_headroom"]
    candidate_counts = tuple(int(value) for value in guided["candidate_counts"])
    initial_count, expanded_count = candidate_counts
    maximum_replans = int(guided["maximum_replans"])
    cfg_schedule = validate_cfg_schedule(
        guided["cfg_schedule"],
        initial_count=initial_count,
        expanded_count=expanded_count,
    )
    material_progress_delta = float(guided["minimum_material_progress_delta"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    branch_start_step = int(task.take_action_cnt)
    effective_limit = min(
        int(task.step_lim),
        branch_start_step + int(args.max_branch_steps),
    )
    media_spec = MediaSpec.from_mapping(args.protocol["runtime"]["media"])
    recorder = MultiCameraRecorder(media_spec)
    recorder.append(adapter.observe(), events=("initial",))

    replans: list[dict[str, Any]] = []
    total_oracle_rollouts = 0
    total_oracle_failures = 0
    total_guided_failures = 0
    total_oracle_action_steps = 0
    restore_errors: list[float] = []
    stop_reason = "maximum_replans"

    while (
        len(replans) < maximum_replans
        and task.take_action_cnt < effective_limit
        and not adapter.get_success()
    ):
        replan_index = len(replans)
        replan_root = args.output_dir / "replans" / f"replan-{replan_index:03d}"
        replan_root.mkdir(parents=True, exist_ok=True)
        observation = adapter.observe()
        recorder.append(observation, events=(f"decision_{replan_index}",))
        initial_state = np.asarray(observation.state, dtype=np.float64)
        initial_step = int(task.take_action_cnt)
        initial_progress = adapter.get_task_progress()
        _save_observation(replan_root / "observation.npz", observation)

        candidates, xwam_result, proposal_manifest, proposal_seconds = (
            _guided_xwam_proposal_bundle(
                args=args,
                provider=xwam_provider,
                task=task,
                replan_index=replan_index,
                output_dir=replan_root,
            )
        )
        if len(candidates) != expanded_count:
            raise ValueError("Guided-headroom request returned the wrong pool size")
        candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
        if len(set(candidate_ids)) != expanded_count:
            raise ValueError("Guided-headroom candidate identities are not unique")
        geometry = evaluate_xwam_static_geometry(
            xwam_result.pool,
            converter=xwam_geometry_converter,
            collision_checker=collision_checker,
            current_qpos=initial_state,
        )
        hold_action = xwam_hold_action(xwam_result.observation)

        frozen_by_k: dict[str, dict[str, Any]] = {}
        prefix_pools: dict[int, Any] = {}
        future_scores_by_k: dict[int, dict[str, Any]] = {}
        opportunity_scores_by_k: dict[int, dict[str, float]] = {}
        for count in candidate_counts:
            prefix_pool = XWAMCandidatePool(
                sources=xwam_result.pool.sources[:count],
                samples=xwam_result.pool.samples[:count],
            )
            prefix_pools[count] = prefix_pool
            prefix_candidates = prefix_pool.candidates
            current_scores, current_diagnostics = ensemble.score_xwam_variant(
                observation,
                prefix_pool,
                verifier="current_only",
            )
            future_scores, future_diagnostics = ensemble.score_xwam_variant(
                observation,
                prefix_pool,
                verifier="learned_future",
                opportunity_config=opportunity_selector.config,
            )
            consensus_scores, consensus_diagnostics = (
                ensemble.score_xwam_future_consensus(prefix_pool)
            )
            validate_score_mapping(current_scores)
            validate_score_mapping(future_scores)
            opportunity = future_diagnostics.get("opportunity_constrained")
            if not isinstance(opportunity, dict):
                raise ValueError("Guided-headroom opportunity scores are unavailable")
            opportunity_scores = {
                str(candidate_id): float(value)
                for candidate_id, value in opportunity["candidate_scores"].items()
            }
            future_scores_by_k[count] = future_scores
            opportunity_scores_by_k[count] = opportunity_scores
            decision_specs = (
                ("xwam_top1", future_scores, (), None, None),
                (
                    "xwam_static_collision",
                    future_scores,
                    geometry.collision_results[:count],
                    None,
                    None,
                ),
                ("xwam_current_action", current_scores, (), None, None),
                ("xwam_future_consensus", consensus_scores, (), None, None),
                ("xwam_cowam", future_scores, (), None, None),
                (
                    "xwam_oc_cowam",
                    future_scores,
                    (),
                    opportunity_selector,
                    future_diagnostics,
                ),
            )
            decisions: dict[str, dict[str, Any]] = {}
            for (
                branch_name,
                scores,
                static_results,
                oc_selector,
                diagnostics,
            ) in decision_specs:
                selected_id, _, payload = _selection_payload(
                    branch_name=branch_name,
                    candidates=prefix_candidates,
                    scores=scores,
                    selector=selector,
                    current_state=hold_action,
                    static_collision_results=static_results,
                    opportunity_selector=oc_selector,
                    score_diagnostics=diagnostics,
                )
                decisions[branch_name] = {
                    "selected_candidate_id": selected_id,
                    "selection": payload,
                }
            if count == initial_count:
                initial_oc = copy.deepcopy(decisions["xwam_oc_cowam"])
                initial_oc["selection"]["reason"] = (
                    "oc_cowam_guided:k4_identity:"
                    f"{initial_oc['selection']['reason']}"
                )
                initial_oc["selection"]["initial_candidate_count"] = initial_count
                initial_oc["selection"]["expansion_triggered"] = False
                decisions["xwam_oc_cowam_guided"] = initial_oc
            else:
                guided_id, guided_payload = select_guided_expansion(
                    candidate_ids,
                    future_scores,
                    opportunity_scores_by_k[initial_count],
                    opportunity_scores,
                    opportunity_selector.config,
                    initial_candidate_count=initial_count,
                    strict_extra_utility_floor=float(
                        guided["strict_extra_utility_floor"]
                    ),
                    strict_extra_score_margin=float(
                        guided["strict_extra_score_margin"]
                    ),
                )
                decisions["xwam_oc_cowam_guided"] = {
                    "selected_candidate_id": guided_id,
                    "selection": guided_payload,
                }
            frozen_by_k[str(count)] = {
                "candidate_ids": [
                    candidate.candidate_id for candidate in prefix_candidates
                ],
                "candidate_digest": _candidate_digest(prefix_candidates),
                "pool_digest_sha256": xwam_pool_digest(prefix_pool),
                "scores": {
                    "current_action": {
                        "scores": to_jsonable(current_scores),
                        "diagnostics": to_jsonable(current_diagnostics),
                    },
                    "learned_future": {
                        "scores": to_jsonable(future_scores),
                        "diagnostics": to_jsonable(future_diagnostics),
                    },
                    "future_consensus": {
                        "scores": to_jsonable(consensus_scores),
                        "diagnostics": to_jsonable(consensus_diagnostics),
                    },
                    "static_geometry": {
                        "results": [
                            result.to_dict()
                            for result in geometry.collision_results[:count]
                        ],
                        "conversions": [
                            conversion.to_dict()
                            for conversion in geometry.conversions[:count]
                        ],
                    },
                },
                "decisions": decisions,
            }
        pre_oracle_path = replan_root / "prefix_decisions_pre_oracle.json"
        _write_json(
            pre_oracle_path,
            {
                "candidate_counts": list(candidate_counts),
                "cfg_schedule": list(cfg_schedule),
                "max_pool_digest_sha256": xwam_result.pool_digest,
                "frozen_by_k": frozen_by_k,
            },
        )
        pre_oracle_sha256 = hashlib.sha256(
            pre_oracle_path.read_bytes()
        ).hexdigest()
        frozen_decisions_at = time.perf_counter()

        labeler = V031OracleCoordinationLabeler(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=initial_progress,
            initial_agent_states=adapter.get_agent_states(),
        )
        oracle_started_at = time.perf_counter()
        futures = OraclePredictor(adapter).predict_batch_resilient(
            observation,
            candidates,
            execution_exceptions=(
                RuntimeError,
                ValueError,
                AssertionError,
                IndexError,
            ),
        )
        labels = tuple(labeler.label(future) for future in futures)
        oracle_seconds = time.perf_counter() - oracle_started_at
        total_oracle_rollouts += len(futures)
        candidate_failures = sum(
            bool(future.metadata.get("execution_failed")) for future in futures
        )
        guided_failures = sum(
            bool(future.metadata.get("execution_failed"))
            for future in futures[initial_count:]
        )
        total_oracle_failures += candidate_failures
        total_guided_failures += guided_failures
        total_oracle_action_steps += sum(
            int(future.metadata.get("executed_horizon", 0))
            for future in futures
        )
        labels_path = replan_root / "oracle_labels_max_pool.json"
        _write_json(labels_path, [to_jsonable(label) for label in labels])

        rows_by_k: dict[str, list[dict[str, Any]]] = {}
        opportunity_by_k: dict[str, dict[str, Any]] = {}
        progress_by_k: dict[str, dict[str, Any]] = {}
        for count in candidate_counts:
            prefix_labels = labels[:count]
            prefix_candidates = prefix_pools[count].candidates
            prefix_ids = tuple(
                candidate.candidate_id for candidate in prefix_candidates
            )
            baseline_id = prefix_ids[0]
            label_by_id = {
                label.candidate_id: label for label in prefix_labels
            }
            baseline_label = label_by_id[baseline_id]
            decisions = copy.deepcopy(
                frozen_by_k[str(count)]["decisions"]
            )
            oracle_candidate_id = select_oracle_candidate(prefix_labels)
            decisions["xwam_oracle"] = {
                "selected_candidate_id": oracle_candidate_id,
                "selection": {
                    "selected_candidate_id": oracle_candidate_id,
                    "fallback_used": False,
                    "reason": "oracle_upper_bound",
                    "ranking": [oracle_candidate_id],
                },
            }
            rows = []
            for branch_name, decision in decisions.items():
                selected_id = decision["selected_candidate_id"]
                selected_label = label_by_id.get(selected_id)
                audit = _post_selection_audit(
                    prefix_labels,
                    future_scores_by_k[count],
                    baseline_candidate_id=baseline_id,
                    selected_candidate_id=selected_id,
                )
                rows.append(
                    {
                        "branch": branch_name,
                        "baseline_candidate_id": baseline_id,
                        "selected_candidate_id": selected_id,
                        "intervention": selected_id not in {None, baseline_id},
                        "fallback_used": selected_id is None,
                        "selection": decision["selection"],
                        "coordination_valid": (
                            bool(selected_label.coordination_valid)
                            if selected_label is not None
                            else None
                        ),
                        "task_success_in_horizon": (
                            bool(selected_label.task_success)
                            if selected_label is not None
                            else None
                        ),
                        "progress_delta": (
                            float(selected_label.progress_delta)
                            if selected_label is not None
                            else None
                        ),
                        "coordination_harm": bool(
                            selected_label is not None
                            and baseline_label.coordination_valid
                            and not selected_label.coordination_valid
                        ),
                        "task_success_harm": bool(
                            selected_label is not None
                            and baseline_label.task_success
                            and not selected_label.task_success
                        ),
                        "post_selection_oracle_audit": audit,
                    }
                )
            rows_by_k[str(count)] = rows
            top1 = next(row for row in rows if row["branch"] == "xwam_top1")
            top1_audit = top1["post_selection_oracle_audit"]
            opportunity_by_k[str(count)] = {
                "coordination": bool(
                    top1_audit["coordination_rescue_opportunity"]
                ),
                "task_success": bool(
                    top1_audit["task_success_rescue_opportunity"]
                ),
                "union": bool(
                    top1_audit["coordination_rescue_opportunity"]
                    or top1_audit["task_success_rescue_opportunity"]
                ),
                "coordination_valid_candidate_count": int(
                    top1_audit["coordination_valid_candidate_count"]
                ),
                "task_success_candidate_count": int(
                    top1_audit["task_success_candidate_count"]
                ),
            }
            safe_progress = [
                float(label.progress_delta)
                for label in prefix_labels
                if label.coordination_valid and not label.terminal_failure
            ]
            best_safe_progress = max(safe_progress, default=float("-inf"))
            baseline_progress = float(baseline_label.progress_delta)
            progress_gap = best_safe_progress - baseline_progress
            progress_by_k[str(count)] = {
                "baseline_progress_delta": baseline_progress,
                "best_safe_progress_delta": best_safe_progress,
                "best_safe_minus_baseline": progress_gap,
                "material_headroom": progress_gap >= material_progress_delta,
                "minimum_material_progress_delta": material_progress_delta,
            }
        guidance_added = {
            "coordination": bool(
                opportunity_by_k[str(expanded_count)]["coordination"]
                and not opportunity_by_k[str(initial_count)]["coordination"]
            ),
            "task_success": bool(
                opportunity_by_k[str(expanded_count)]["task_success"]
                and not opportunity_by_k[str(initial_count)]["task_success"]
            ),
            "union": bool(
                opportunity_by_k[str(expanded_count)]["union"]
                and not opportunity_by_k[str(initial_count)]["union"]
            ),
            "material_progress": bool(
                progress_by_k[str(expanded_count)]["material_headroom"]
                and not progress_by_k[str(initial_count)]["material_headroom"]
            ),
        }
        if guidance_added["union"]:
            recorder.mark_event(f"guided_opportunity_decision_{replan_index}")

        restored = np.asarray(adapter.observe().state, dtype=np.float64)
        restore_error = float(np.max(np.abs(restored - initial_state)))
        restore_errors.append(restore_error)
        restored_step = int(task.take_action_cnt)
        pre_execution_ok = (
            restore_error <= args.state_tolerance
            and restored_step == initial_step
        )

        carrier = candidates[0]
        executed_actions: list[tuple[float, ...]] = []
        execution = []
        for action_index, action in enumerate(
            carrier.actions[: args.replan_steps]
        ):
            action_values = tuple(float(value) for value in action)
            executed_actions.append(action_values)
            next_observation = adapter.step(action)
            recorder.append(
                next_observation,
                events=("task_success",) if adapter.get_success() else (),
            )
            execution.append(
                {
                    "action_index": action_index,
                    "policy_step": int(next_observation.step),
                    "progress": adapter.get_task_progress(),
                    "task_success": adapter.get_success(),
                }
            )
            if (
                adapter.get_success()
                or task.take_action_cnt >= effective_limit
            ):
                break
        expected_prefix = tuple(
            tuple(float(value) for value in action)
            for action in carrier.actions[: len(executed_actions)]
        )
        carrier_execution_identity = (
            tuple(executed_actions) == expected_prefix
        )
        task_index = list(args.protocol["tasks"]).index(args.task)
        expected_initial_seeds = xwam_generation_seeds(
            task_index=task_index,
            episode_seed=args.seed,
            replan_index=replan_index,
            count=initial_count,
        )
        expected_all_seeds = nested_guided_generation_seeds(
            task_index=task_index,
            episode_seed=args.seed,
            replan_index=replan_index,
            initial_count=initial_count,
            expanded_count=expanded_count,
            extra_seed_namespace_start=int(
                guided["extra_seed_namespace_start"]
            ),
        )
        k4_oc = frozen_by_k[str(initial_count)]["decisions"][
            "xwam_oc_cowam"
        ]
        k4_guided = frozen_by_k[str(initial_count)]["decisions"][
            "xwam_oc_cowam_guided"
        ]
        checks = {
            "expanded_candidate_count_matches": (
                len(candidates) == expanded_count
            ),
            "candidate_ids_unique": (
                len(set(candidate_ids)) == expanded_count
            ),
            "nested_prefixes_exact": all(
                frozen_by_k[str(count)]["candidate_ids"]
                == list(candidate_ids[:count])
                for count in candidate_counts
            ),
            "initial_seed_prefix_exact": (
                tuple(xwam_result.generation_seeds[:initial_count])
                == expected_initial_seeds
            ),
            "full_seed_schedule_exact": (
                tuple(xwam_result.generation_seeds) == expected_all_seeds
            ),
            "cfg_schedule_exact": (
                tuple(xwam_result.cfg_schedule) == cfg_schedule
            ),
            "unguided_k4_prefix": all(
                value == 0.0
                for value in xwam_result.cfg_schedule[:initial_count]
            ),
            "seven_non_oracle_decisions_per_prefix": all(
                len(frozen_by_k[str(count)]["decisions"]) == 7
                for count in candidate_counts
            ),
            "k4_guided_decision_identity": (
                k4_oc["selected_candidate_id"]
                == k4_guided["selected_candidate_id"]
            ),
            "all_non_oracle_decisions_frozen_before_oracle": (
                frozen_decisions_at <= oracle_started_at
            ),
            "pre_oracle_artifact_immutable": (
                hashlib.sha256(pre_oracle_path.read_bytes()).hexdigest()
                == pre_oracle_sha256
            ),
            "one_oracle_batch_for_expanded_pool": (
                len(futures) == expanded_count
            ),
            "oracle_labels_cover_expanded_pool": {
                label.candidate_id for label in labels
            }
            == set(candidate_ids),
            "eight_selectors_per_prefix": all(
                len(rows_by_k[str(count)]) == 8
                for count in candidate_counts
            ),
            "state_and_step_restored_before_carrier": pre_execution_ok,
            "carrier_is_policy_top1": carrier.candidate_id == candidate_ids[0],
            "carrier_execution_identity": carrier_execution_identity,
            "selector_choices_do_not_control_carrier": True,
            "heldout_not_accessed": True,
        }
        summary = {
            "schema_version": "0.1.0",
            "replan_index": replan_index,
            "decision_stage": replan_index,
            "policy_step_before": initial_step,
            "policy_step_after": int(task.take_action_cnt),
            "initial_progress": initial_progress,
            "progress_after": adapter.get_task_progress(),
            "task_success_after": adapter.get_success(),
            "candidate_counts": list(candidate_counts),
            "candidate_ids": list(candidate_ids),
            "candidate_digest": _candidate_digest(candidates),
            "pool_digest_sha256": xwam_result.pool_digest,
            "generation_seeds": list(xwam_result.generation_seeds),
            "cfg_schedule": list(xwam_result.cfg_schedule),
            "proposal_manifest": proposal_manifest,
            "proposal_seconds": proposal_seconds,
            "pre_oracle_decisions_path": str(pre_oracle_path),
            "pre_oracle_decisions_sha256": pre_oracle_sha256,
            "oracle_labels_path": str(labels_path),
            "oracle_seconds": oracle_seconds,
            "oracle_candidate_execution_failure_count": candidate_failures,
            "guided_candidate_execution_failure_count": guided_failures,
            "oracle_simulator_action_steps_evaluated": sum(
                int(future.metadata.get("executed_horizon", 0))
                for future in futures
            ),
            "oracle_restore_state_max_abs": restore_error,
            "frozen_by_k": frozen_by_k,
            "rows_by_k": rows_by_k,
            "opportunity_by_k": opportunity_by_k,
            "progress_by_k": progress_by_k,
            "guidance_added": guidance_added,
            "carrier_candidate_id": carrier.candidate_id,
            "carrier_executed_action_count": len(executed_actions),
            "carrier_executed_action_sha256": _action_sequence_digest(
                executed_actions
            ),
            "execution": execution,
            "checks": checks,
            "ok": all(checks.values()),
        }
        _write_json(replan_root / "summary.json", summary)
        replans.append(summary)
        print(
            f"guided_headroom task={args.task} seed={args.seed} "
            f"decision={replan_index} step={task.take_action_cnt} "
            f"added={guidance_added['union']} success={adapter.get_success()}",
            flush=True,
        )

    if adapter.get_success():
        stop_reason = "task_success"
    elif task.take_action_cnt >= effective_limit:
        stop_reason = "step_limit"
    recorder.mark_event(
        "task_success" if adapter.get_success() else f"terminal_{stop_reason}"
    )
    prefix = f"cowam_e10a_{args.task}_s{args.seed}_guided_k4_k8"
    media_manifest = recorder.export(args.output_dir / "media", prefix=prefix)
    media_qa = validate_media_manifest(media_manifest)
    _write_json(
        args.output_dir / "media" / f"{prefix}__media_qa.json",
        media_qa,
    )
    checks = {
        "at_least_one_replan": bool(replans),
        "maximum_replans_respected": len(replans) <= maximum_replans,
        "all_replans_ok": bool(replans) and all(item["ok"] for item in replans),
        "oracle_batch_count_matches_replans": (
            total_oracle_rollouts == expanded_count * len(replans)
        ),
        "carrier_only_policy_top1": all(
            item["carrier_candidate_id"] == item["candidate_ids"][0]
            for item in replans
        ),
        "maximum_oracle_restore_error": (
            max(restore_errors, default=0.0) <= args.state_tolerance
        ),
        "media_qa": bool(media_qa["passed"]),
        "heldout_not_accessed": True,
    }
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-guided-headroom-case-v0.1",
        "framework_id": args.protocol["framework_id"],
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": hashlib.sha256(
            args.protocol_config.read_bytes()
        ).hexdigest(),
        "split_role": args.split_role,
        "task": args.task,
        "seed": args.seed,
        "candidate_counts": list(candidate_counts),
        "cfg_schedule": list(cfg_schedule),
        "maximum_replans": maximum_replans,
        "carrier_branch": "xwam_top1",
        "selector_choices_control_carrier": False,
        "replan_count": len(replans),
        "stop_reason": stop_reason,
        "task_success": adapter.get_success(),
        "final_step": int(task.take_action_cnt),
        "final_progress": adapter.get_task_progress(),
        "oracle_accessed": True,
        "oracle_batch_count": len(replans),
        "oracle_candidate_rollout_count": total_oracle_rollouts,
        "oracle_candidate_execution_failure_count": total_oracle_failures,
        "guided_candidate_rollout_count": (
            (expanded_count - initial_count) * len(replans)
        ),
        "guided_candidate_execution_failure_count": total_guided_failures,
        "oracle_simulator_action_steps_evaluated": total_oracle_action_steps,
        "selection_finalized_before_oracle": True,
        "simulator_actions_executed_after_selection": (
            int(task.take_action_cnt) - branch_start_step
        ),
        "maximum_oracle_restore_state_abs": max(
            restore_errors, default=0.0
        ),
        "replans": replans,
        "media_manifest": media_manifest,
        "media_qa": media_qa,
        "checks": checks,
        "wall_seconds": time.perf_counter() - started,
        "development_only": True,
        "claim_eligible": args.split_role == "discovery",
        "heldout_accessed": False,
        "ok": all(checks.values()),
    }


def _run_branch(
    *,
    branch_name: str,
    args: argparse.Namespace,
    adapter: Any,
    task: Any,
    policy: Any,
    ensemble: Any,
    selector: Any,
    opportunity_selector: Any | None,
    spec: Any,
    output_dir: Path,
    collision_checker: Any | None = None,
    xwam_provider: Any | None = None,
    xwam_geometry_converter: Any | None = None,
) -> dict[str, Any]:
    from cowam.coordination import OracleCoordinationLabeler
    from cowam.coordination.expanded import ExpandedOracleCoordinationLabeler
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.media import MediaSpec, MultiCameraRecorder, validate_media_manifest
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable

    source = _source_for_branch(branch_name)
    if source == "structured" and policy is None:
        raise ValueError(f"{branch_name} requires a Fast-WAM policy")
    if source == "xwam" and xwam_provider is None:
        raise ValueError(f"{branch_name} requires an X-WAM proposal provider")
    if branch_name in {"static_collision", "xwam_static_collision"} and (
        collision_checker is None
    ):
        raise ValueError(f"{branch_name} requires a geometry checker")
    if branch_name == "xwam_static_collision" and xwam_geometry_converter is None:
        raise ValueError("xwam_static_collision requires an EE-to-qpos converter")
    branch_start_step = int(task.take_action_cnt)
    effective_limit = min(
        int(task.step_lim),
        branch_start_step + int(args.max_branch_steps),
    )
    replans = []
    initial_observation = adapter.observe()
    video_frames = [_head_frame(initial_observation)]
    media_recorder = None
    if _is_v03(args.protocol):
        media_recorder = MultiCameraRecorder(
            MediaSpec.from_mapping(args.protocol["runtime"]["media"])
        )
        media_recorder.append(initial_observation, events=("initial",))
    restore_errors = []
    consecutive_fallbacks = 0
    stop_reason = "step_limit"
    branch_start = time.perf_counter()

    while task.take_action_cnt < effective_limit and not adapter.get_success():
        replan_index = len(replans)
        replan_root = output_dir / "replans" / f"replan-{replan_index:03d}"
        observation = adapter.observe()
        if media_recorder is not None:
            media_recorder.append(observation, events=(f"replan_{replan_index:03d}",))
        initial_state = np.asarray(observation.state, dtype=np.float64)
        initial_progress = adapter.get_task_progress()
        _save_observation(replan_root / "observation.npz", observation)
        xwam_pool = None
        xwam_result = None
        if source == "structured":
            candidates, proposal_manifest, proposal_seconds = _proposal_bundle(
                args=args,
                policy=policy,
                observation=observation,
                replan_index=replan_index,
                output_dir=replan_root,
            )
        else:
            candidates, xwam_result, proposal_manifest, proposal_seconds = (
                _xwam_proposal_bundle(
                    args=args,
                    provider=xwam_provider,
                    task=task,
                    replan_index=replan_index,
                    output_dir=replan_root,
                )
            )
            xwam_pool = xwam_result.pool

        static_collision_results = ()
        geometry_conversion_audit = []
        if branch_name == "static_collision":
            collision_checker.set_current_state(initial_state)
            static_collision_results = tuple(
                collision_checker.evaluate(
                    candidate.candidate_id,
                    np.asarray(candidate.actions, dtype=np.float64),
                )
                for candidate in candidates
            )
        elif branch_name == "xwam_static_collision":
            from cowam.xwam_branching import evaluate_xwam_static_geometry

            geometry_evaluation = evaluate_xwam_static_geometry(
                xwam_pool,
                converter=xwam_geometry_converter,
                collision_checker=collision_checker,
                current_qpos=initial_state,
            )
            static_collision_results = geometry_evaluation.collision_results
            geometry_conversion_audit = [
                conversion.to_dict()
                for conversion in geometry_evaluation.conversions
            ]
            _write_json(
                replan_root / "xwam_geometry_conversion_audit.json",
                geometry_conversion_audit,
            )
        if (
            branch_name in {"static_collision", "xwam_static_collision"}
            and media_recorder is not None
            and any(not result.collision_free for result in static_collision_results)
        ):
            media_recorder.mark_event("collision_rejection")

        if branch_name in FUTURE_CONSENSUS_BRANCHES:
            score_variant = "future_consensus"
            if source == "structured":
                scores, score_diagnostics = (
                    ensemble.score_structured_future_consensus(
                        observation,
                        candidates,
                    )
                )
            else:
                scores, score_diagnostics = ensemble.score_xwam_future_consensus(
                    xwam_pool
                )
        elif _is_v031(args.protocol):
            score_variant = (
                "current_only"
                if branch_name in {"current_only", "xwam_current_action"}
                else "learned_future"
            )
            if source == "structured":
                scores, score_diagnostics = ensemble.score_structured_variant(
                    observation,
                    candidates,
                    verifier=score_variant,
                )
            else:
                scores, score_diagnostics = ensemble.score_xwam_variant(
                    observation,
                    xwam_pool,
                    verifier=score_variant,
                    opportunity_config=(
                        opportunity_selector.config
                        if branch_name == "xwam_oc_cowam"
                        else None
                    ),
                )
            from cowam.learned.dual_source_runtime import validate_score_mapping

            validate_score_mapping(scores)
        else:
            score_variant = (
                "current_only"
                if branch_name in {"current_only", "xwam_current_action"}
                else "learned_future"
            )
            scores, score_diagnostics = ensemble.score_variant(
                observation,
                candidates,
                task=args.task,
                verifier=score_variant,
            )
        selected_id: str | None = None
        fallback_actions: tuple[tuple[float, ...], ...] = ()
        selection_payload: dict[str, Any] = {}
        selection_finalized_at = None
        if branch_name in NON_ORACLE_BRANCHES:
            selector_state = observation.state
            if source == "xwam":
                from cowam.xwam_branching import xwam_hold_action

                selector_state = xwam_hold_action(xwam_result.observation)
            selected_id, fallback_actions, selection_payload = _selection_payload(
                branch_name=branch_name,
                candidates=candidates,
                scores=scores,
                selector=selector,
                current_state=selector_state,
                static_collision_results=static_collision_results,
                opportunity_selector=opportunity_selector,
                score_diagnostics=score_diagnostics,
            )
            selection_finalized_at = time.perf_counter()

        previous_fallback = bool(replans and replans[-1]["fallback_used"])
        if media_recorder is not None and branch_name in NON_ORACLE_BRANCHES:
            baseline_id = candidates[0].candidate_id
            if selected_id is None:
                media_recorder.mark_event("fallback")
            elif selected_id != baseline_id:
                media_recorder.mark_event("intervention")
            if previous_fallback and selected_id is not None:
                media_recorder.mark_event("recovery")

        if _is_v031(args.protocol):
            from cowam.coordination.v031 import V031OracleCoordinationLabeler

            labeler_class = V031OracleCoordinationLabeler
        elif _is_v03(args.protocol):
            labeler_class = ExpandedOracleCoordinationLabeler
        else:
            labeler_class = OracleCoordinationLabeler
        labeler = labeler_class(
            spec,
            initial_contacts=adapter.get_contacts(),
            initial_object_states=adapter.get_object_states(),
            initial_progress=initial_progress,
            initial_agent_states=adapter.get_agent_states(),
        )
        audit_start = time.perf_counter()
        predictor = OraclePredictor(adapter)
        if source == "xwam":
            futures = predictor.predict_batch_resilient(
                observation,
                candidates,
                execution_exceptions=(
                    RuntimeError,
                    ValueError,
                    AssertionError,
                    IndexError,
                ),
            )
        else:
            futures = predictor.predict_batch(observation, candidates)
        labels = tuple(labeler.label(future) for future in futures)
        oracle_audit_seconds = time.perf_counter() - audit_start
        if branch_name in ORACLE_BRANCHES:
            selected_id = select_oracle_candidate(labels)
            selection_finalized_at = time.perf_counter()
            selection_payload = {
                "selected_candidate_id": selected_id,
                "fallback_used": False,
                "reason": "oracle_upper_bound",
                "ranking": [selected_id],
            }
            if media_recorder is not None and selected_id != candidates[0].candidate_id:
                media_recorder.mark_event("intervention")

        restored = np.asarray(adapter.observe().state, dtype=np.float64)
        restore_error = float(np.max(np.abs(restored - initial_state)))
        restore_errors.append(restore_error)
        label_by_id = {label.candidate_id: label for label in labels}
        baseline_id = candidates[0].candidate_id
        baseline_label = label_by_id[baseline_id]
        selected_label = label_by_id.get(selected_id) if selected_id is not None else None
        post_selection_audit = _post_selection_audit(
            labels,
            scores,
            baseline_candidate_id=baseline_id,
            selected_candidate_id=selected_id,
        )
        if media_recorder is not None and (
            post_selection_audit["coordination_rescue_opportunity"]
            or post_selection_audit["task_success_rescue_opportunity"]
        ):
            media_recorder.mark_event("oracle_opportunity")
        selected_candidate = next(
            (candidate for candidate in candidates if candidate.candidate_id == selected_id),
            None,
        )
        if selected_id is not None and selected_candidate is None:
            raise ValueError("Selector returned an unknown candidate identity")
        oracle_candidate = next(
            candidate
            for candidate in candidates
            if candidate.candidate_id == post_selection_audit["oracle_candidate_id"]
        )
        _write_json(
            replan_root / "selector_scores.json",
            {
                "branch": branch_name,
                "score_variant": score_variant,
                "diagnostics": score_diagnostics,
                "selection": selection_payload,
                "static_collision_results": [
                    result.to_dict() for result in static_collision_results
                ],
                "xwam_geometry_conversions": geometry_conversion_audit,
            },
        )
        _write_json(
            replan_root / "oracle_labels.json",
            [to_jsonable(label) for label in labels],
        )
        if args.persist_oracle_futures:
            _write_json(
                replan_root / "oracle_futures.json",
                [to_jsonable(future) for future in futures],
            )

        execution = []
        executed_action_values: list[tuple[float, ...]] = []
        execution_candidate_id = None
        if selected_id is None:
            consecutive_fallbacks += 1
            execution_actions = fallback_actions
        else:
            consecutive_fallbacks = 0
            execution_candidate_id = selected_candidate.candidate_id
            execution_actions = selected_candidate.actions[: args.replan_steps]
        for action_index, action in enumerate(execution_actions):
            executed_action_values.append(tuple(float(value) for value in action))
            next_observation = adapter.step(action)
            video_frames.append(_head_frame(next_observation))
            if media_recorder is not None:
                events = ("task_success",) if adapter.get_success() else ()
                media_recorder.append(next_observation, events=events)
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

        selected_action_prefix = (
            tuple(
                tuple(float(value) for value in action)
                for action in selected_candidate.actions[: len(executed_action_values)]
            )
            if selected_candidate is not None
            else ()
        )
        selected_executed_action_identity = bool(
            selected_id is None
            or (
                execution_candidate_id == selected_id
                and tuple(executed_action_values) == selected_action_prefix
            )
        )

        non_oracle_leakage_ok = bool(
            branch_name in ORACLE_BRANCHES
            or (
                selection_finalized_at is not None
                and selection_finalized_at <= audit_start
            )
        )
        summary = {
            "schema_version": FRAMEWORK_REPORT_VERSION,
            "branch": branch_name,
            "candidate_source": source,
            "replan_index": replan_index,
            "policy_step_before": int(observation.step),
            "policy_step_after": int(task.take_action_cnt),
            "initial_progress": initial_progress,
            "progress_after": adapter.get_task_progress(),
            "task_success_after": adapter.get_success(),
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
            "candidate_digest": _candidate_digest(candidates),
            "catalog_digest": proposal_manifest["catalog_digest_sha256"],
            "baseline_candidate_id": baseline_id,
            "selected_candidate_id": selected_id,
            "execution_candidate_id": execution_candidate_id,
            "selected_candidate_origin": (
                _origin(selected_candidate) if selected_candidate is not None else None
            ),
            "oracle_candidate_origin": _origin(oracle_candidate),
            "fallback_used": selected_id is None,
            "selection_reason": selection_payload["reason"],
            "oracle_used_for_selection": branch_name in ORACLE_BRANCHES,
            "selection_finalized_before_oracle_audit": (
                selection_finalized_at <= audit_start
                if branch_name not in ORACLE_BRANCHES
                and selection_finalized_at is not None
                else None
            ),
            "non_oracle_leakage_ok": non_oracle_leakage_ok,
            "baseline_coordination_valid": baseline_label.coordination_valid,
            "selected_coordination_valid": (
                selected_label.coordination_valid if selected_label is not None else None
            ),
            "baseline_task_success_in_horizon": baseline_label.task_success,
            "selected_task_success_in_horizon": (
                selected_label.task_success if selected_label is not None else None
            ),
            "proposal_event_support_added": proposal_manifest["event_support_added"],
            "proposal_selected_origin_counts": proposal_manifest[
                "selected_origin_counts"
            ],
            "proposal_seconds": proposal_seconds,
            "score_variant": score_variant,
            "score_latency_ms": score_diagnostics["latency_ms"],
            "oracle_audit_seconds": oracle_audit_seconds,
            "candidate_execution_failure_count": sum(
                bool(future.metadata.get("execution_failed"))
                for future in futures
            ),
            "oracle_audit_restore_state_max_abs": restore_error,
            "post_selection_oracle_audit": post_selection_audit,
            "executed_policy_steps": len(execution),
            "executed_action_sha256": _action_sequence_digest(executed_action_values),
            "selected_action_prefix_sha256": (
                _action_sequence_digest(selected_action_prefix)
                if selected_candidate is not None
                else None
            ),
            "selected_executed_action_identity": selected_executed_action_identity,
            "static_collision_results": [
                result.to_dict() for result in static_collision_results
            ],
            "xwam_geometry_conversions": geometry_conversion_audit,
        }
        _write_json(replan_root / "execution.json", execution)
        _write_json(replan_root / "summary.json", summary)
        replans.append(summary)
        print(
            f"branch={branch_name} replan={replan_index} step={task.take_action_cnt} "
            f"selected={selected_id} origin={summary['selected_candidate_origin']} "
            f"fallback={selected_id is None} success={adapter.get_success()}",
            flush=True,
        )
        if consecutive_fallbacks >= args.max_consecutive_fallbacks:
            stop_reason = "safe_stop_repeated_fallback"
            break

    if adapter.get_success():
        stop_reason = "task_success"
    elif task.take_action_cnt >= effective_limit:
        stop_reason = "step_limit"
    media_manifest = None
    media_qa = None
    if media_recorder is not None:
        terminal_event = "task_success" if adapter.get_success() else f"terminal_{stop_reason}"
        media_recorder.mark_event(terminal_event)
        protocol_tag = "v031" if _is_v031(args.protocol) else "v03"
        source_tag = "xwam" if source == "xwam" else "fastwam"
        prefix = (
            f"cowam_{protocol_tag}_{args.task}_s{args.seed}_"
            f"{source_tag}_{branch_name}"
        )
        media_manifest = media_recorder.export(output_dir / "media", prefix=prefix)
        media_qa = validate_media_manifest(media_manifest)
        _write_json(output_dir / "media" / f"{prefix}__media_qa.json", media_qa)
        video_path = Path(media_manifest["videos"]["composite"])
        endpoint_path = output_dir / "media" / f"{prefix}__endpoint_frames.npz"
        _write_npz(
            endpoint_path,
            first_rgb=media_recorder.frames["composite"][0],
            last_rgb=media_recorder.frames["composite"][-1],
        )
    else:
        video_path = output_dir / "media" / f"{branch_name}.mp4"
        _write_video(video_path, video_frames, fps=args.video_fps)
        endpoint_path = output_dir / "media" / "endpoint_frames.npz"
        _write_npz(
            endpoint_path,
            first_rgb=video_frames[0],
            last_rgb=video_frames[-1],
        )
        imageio.imwrite(output_dir / "media" / "first.png", video_frames[0])
        imageio.imwrite(output_dir / "media" / "last.png", video_frames[-1])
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
    selected_origins = [
        replan["selected_candidate_origin"]
        for replan in replans
        if replan["selected_candidate_origin"] is not None
    ]
    return {
        "branch": branch_name,
        "candidate_source": source,
        "start_step": branch_start_step,
        "effective_step_limit": effective_limit,
        "stop_reason": stop_reason,
        "task_success": adapter.get_success(),
        "completion_step": int(task.take_action_cnt) if adapter.get_success() else None,
        "final_step": int(task.take_action_cnt),
        "final_progress": adapter.get_task_progress(),
        "replan_count": len(replans),
        "intervention_count": sum(
            replan["selected_candidate_id"]
            not in {None, replan["baseline_candidate_id"]}
            for replan in replans
        ),
        "augmentation_selection_count": sum(
            origin == "policy_derived_event_augmentation" for origin in selected_origins
        ),
        "fallback_count": sum(replan["fallback_used"] for replan in replans),
        "rescue_count": sum(
            replan["selected_coordination_valid"] is True
            and not replan["baseline_coordination_valid"]
            for replan in replans
        ),
        "harm_count": sum(
            replan["selected_coordination_valid"] is False
            and replan["baseline_coordination_valid"]
            for replan in replans
        ),
        "selected_invalid_count": sum(
            replan["selected_coordination_valid"] is False for replan in replans
        ),
        "event_support_replan_count": sum(
            replan["proposal_event_support_added"] for replan in replans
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
        "mean_score_latency_ms": float(
            np.mean([replan["score_latency_ms"] for replan in replans])
        ),
        "max_oracle_audit_restore_state_abs": max(restore_errors, default=0.0),
        "video": str(video_path),
        "endpoint_frames": str(endpoint_path),
        "video_frame_count": (
            int(media_manifest["frame_count"])
            if media_manifest is not None
            else len(video_frames)
        ),
        "media_manifest": media_manifest,
        "media_qa": media_qa,
        "wall_seconds": time.perf_counter() - branch_start,
        "replans": replans,
        "ok": bool(
            replans
            and max(restore_errors, default=0.0) <= args.state_tolerance
            and all(item["non_oracle_leakage_ok"] for item in replans)
            and all(item["selected_executed_action_identity"] for item in replans)
            and video_path.is_file()
            and endpoint_path.is_file()
            and (media_qa is None or media_qa["passed"])
            and (
                media_recorder is not None
                or (
                    (output_dir / "media" / "first.png").is_file()
                    and (output_dir / "media" / "last.png").is_file()
                )
            )
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument(
        "--split-role",
        choices=("screen", "smoke", "discovery", "evaluation"),
        required=True,
    )
    parser.add_argument(
        "--proposer-block",
        choices=("all", "fastwam", "xwam"),
        default="all",
    )
    parser.add_argument(
        "--branches",
        nargs="+",
        help="Optional protocol-branch subset for staged development runs",
    )
    parser.add_argument(
        "--selection-screen-only",
        action="store_true",
        help="Select from one initial X-WAM pool without Oracle or execution",
    )
    parser.add_argument(
        "--oracle-label-screen-pool",
        action="store_true",
        help="Label one persisted screen pool once and compare seven selectors",
    )
    parser.add_argument(
        "--oc-opportunity-scaling",
        action="store_true",
        help="Evaluate frozen K=4/8/16 prefixes with one max-pool Oracle batch",
    )
    parser.add_argument(
        "--oc-phase-map",
        action="store_true",
        help="Map four common-carrier K=4 replans with frozen same-pool selectors",
    )
    parser.add_argument(
        "--oc-guided-headroom",
        action="store_true",
        help="Compare nested unguided K4 and guidance-expanded K8 phase pools",
    )
    parser.add_argument(
        "--screen-report",
        type=Path,
        help="Passing intervention-screen report that freezes the candidate pool",
    )
    parser.add_argument(
        "--confirmation-control",
        action="store_true",
        help="Allow a predeclared non-trigger screen case as a fixed control",
    )
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--model-base-path", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--fastwam-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--visual-encoder-dir", type=Path, required=True)
    parser.add_argument("--evaluation-reports", type=Path, nargs="+")
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--structured-evaluation-reports", type=Path, nargs="+")
    parser.add_argument("--xwam-evaluation-reports", type=Path, nargs="+")
    parser.add_argument("--structured-normalization", type=Path)
    parser.add_argument("--xwam-normalization", type=Path)
    parser.add_argument("--xwam-feature-normalization", type=Path)
    parser.add_argument(
        "--xwam-cache-root",
        type=Path,
        default=Path(
            os.environ.get("COWAM_XWAM_CACHE", ".cache/cowam/xwam_unified")
        ),
    )
    parser.add_argument("--xwam-endpoint")
    parser.add_argument("--xwam-timeout-seconds", type=float, default=7200.0)
    parser.add_argument("--xwam-root", type=Path)
    parser.add_argument("--xwam-checkpoint", type=Path)
    parser.add_argument("--xwam-base-model", type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "protocol_config",
        "fastwam_root",
        "model_base_path",
        "robotwin_root",
        "cowam_root",
        "fastwam_checkpoint",
        "dataset_stats",
        "coordination_config",
        "visual_encoder_dir",
        "output_dir",
        "report",
        "xwam_cache_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.screen_report is not None:
        args.screen_report = args.screen_report.expanduser().resolve()
    for name in (
        "normalization",
        "structured_normalization",
        "xwam_normalization",
        "xwam_feature_normalization",
        "xwam_root",
        "xwam_checkpoint",
        "xwam_base_model",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    for name in (
        "evaluation_reports",
        "structured_evaluation_reports",
        "xwam_evaluation_reports",
    ):
        values = getattr(args, name)
        if values is not None:
            setattr(
                args,
                name,
                [path.expanduser().resolve() for path in values],
            )
    args.protocol = _load_protocol(args.protocol_config)
    _validate_assignment(
        args.protocol,
        split_role=args.split_role,
        task=args.task,
        seed=args.seed,
    )
    runtime = args.protocol["runtime"]
    args.action_horizon = int(runtime["action_horizon"])
    args.replan_steps = int(runtime["replan_steps"])
    args.num_inference_steps = int(runtime["num_inference_steps"])
    args.max_branch_steps = int(runtime["max_branch_steps_by_split"][args.split_role])
    args.max_consecutive_fallbacks = int(runtime["max_consecutive_fallbacks"])
    args.state_tolerance = float(runtime["state_tolerance"])
    args.video_fps = int(
        runtime["media"]["fps"] if _is_v03(args.protocol) else runtime["video_fps"]
    )
    args.persist_oracle_futures = bool(
        runtime["persist_oracle_futures_by_split"][args.split_role]
    )
    args.base_candidate_seed = int(
        _fastwam_proposal(args.protocol)["base_candidate_seed"]
    )

    if args.branches:
        if args.proposer_block != "all":
            raise ValueError("--branches cannot be combined with --proposer-block")
        requested_branches = tuple(str(value) for value in args.branches)
        if len(requested_branches) != len(set(requested_branches)):
            raise ValueError("--branches contains duplicates")
        unknown = set(requested_branches) - set(args.protocol["branches"])
        if unknown:
            raise ValueError(f"Requested branches are outside the protocol: {sorted(unknown)}")
    elif _is_v03(args.protocol):
        requested_branches = {
            "all": tuple(args.protocol["branches"]),
            "fastwam": tuple(args.protocol["branch_blocks"]["fastwam"]),
            "xwam": tuple(args.protocol["branch_blocks"]["xwam"]),
        }[args.proposer_block]
    else:
        if args.proposer_block == "xwam":
            raise ValueError("Protocol v0.2 has no X-WAM proposer block")
        requested_branches = tuple(args.protocol["branches"])
    needs_fastwam = bool(set(requested_branches) & set(FASTWAM_SUPPORTED_BRANCHES))
    needs_xwam = bool(set(requested_branches) & set(XWAM_SUPPORTED_BRANCHES))
    if needs_xwam and not _is_v031(args.protocol):
        raise ValueError("Audited X-WAM execution requires the v0.3.1 protocol")
    special_modes = (
        args.selection_screen_only,
        args.oracle_label_screen_pool,
        args.oc_opportunity_scaling,
        args.oc_phase_map,
        args.oc_guided_headroom,
    )
    if sum(bool(value) for value in special_modes) > 1:
        raise ValueError("OC-CoWAM special execution modes are mutually exclusive")
    if args.selection_screen_only:
        _validate_selection_screen_request(
            protocol=args.protocol,
            split_role=args.split_role,
            task=args.task,
            requested_branches=requested_branches,
        )
    screen_report = None
    if args.oracle_label_screen_pool:
        screen_report = _validate_pool_confirmation_request(
            protocol=args.protocol,
            split_role=args.split_role,
            task=args.task,
            seed=args.seed,
            requested_branches=requested_branches,
            screen_report=args.screen_report,
            fixed_control=args.confirmation_control,
        )
    if args.oc_opportunity_scaling:
        _validate_opportunity_scaling_request(
            protocol=args.protocol,
            split_role=args.split_role,
            task=args.task,
            requested_branches=requested_branches,
        )
    if args.oc_phase_map:
        _validate_phase_map_request(
            protocol=args.protocol,
            split_role=args.split_role,
            task=args.task,
            requested_branches=requested_branches,
        )
    if args.oc_guided_headroom:
        _validate_guided_headroom_request(
            protocol=args.protocol,
            split_role=args.split_role,
            task=args.task,
            requested_branches=requested_branches,
        )

    if _is_v031(args.protocol):
        required_dual = {
            "structured_evaluation_reports": args.structured_evaluation_reports,
            "xwam_evaluation_reports": args.xwam_evaluation_reports,
            "structured_normalization": args.structured_normalization,
            "xwam_normalization": args.xwam_normalization,
            "xwam_feature_normalization": args.xwam_feature_normalization,
        }
        missing = sorted(name for name, value in required_dual.items() if not value)
        if missing:
            parser.error(f"v0.3.1 requires: {', '.join(missing)}")
    elif not args.evaluation_reports or args.normalization is None:
        parser.error("v0.2/v0.3 requires --evaluation-reports and --normalization")

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.fastwam_root))
    sys.path.insert(0, str(args.cowam_root))

    from cowam.baselines import RoboTwinStaticCollisionChecker
    from cowam.coordination import PilotProgressEvaluator, load_pilot_coordination_specs
    from cowam.coordination.expanded import (
        ExpandedProgressEvaluator,
        load_expanded_coordination_specs,
    )
    from cowam.environments import RoboTwinAdapter, RoboTwinEEAdapter, load_robotwin_task
    from cowam.learned.runtime import (
        LearnedCoWAMEnsemble,
        SafeLearnedSelector,
        SafeLearnedSelectorConfig,
    )

    model_load_start = time.perf_counter()
    policy = None
    if needs_fastwam:
        from experiments.robotwin.fastwam_policy.deploy_policy import get_model

        policy = get_model(_model_args(args))
    if _is_v031(args.protocol):
        from cowam.learned.dual_source_runtime import DualSourceOnlineEnsemble

        ensemble = DualSourceOnlineEnsemble(
            visual_encoder_dir=args.visual_encoder_dir,
            structured_evaluation_reports=args.structured_evaluation_reports,
            xwam_evaluation_reports=args.xwam_evaluation_reports,
            structured_normalization_path=args.structured_normalization,
            xwam_normalization_path=args.xwam_normalization,
            xwam_feature_normalization_path=args.xwam_feature_normalization,
            device=torch.device(args.device),
        )
    else:
        ensemble = LearnedCoWAMEnsemble(
            visual_encoder_dir=args.visual_encoder_dir,
            evaluation_reports=args.evaluation_reports,
            normalization_path=args.normalization,
            device=torch.device(args.device),
        )

    xwam_provider = None
    xwam_health = None
    if needs_xwam:
        from cowam.xwam_branching import XWAMProposalProvider
        from cowam.xwam_runtime import XWAMRPCClient

        proposal = args.protocol["proposers"]["xwam"]
        endpoint = args.xwam_endpoint or str(proposal["runtime_endpoint"])
        client = XWAMRPCClient(endpoint, timeout_seconds=args.xwam_timeout_seconds)
        xwam_health = client.health()
        namespace_payload = {
            "protocol_sha256": hashlib.sha256(
                args.protocol_config.read_bytes()
            ).hexdigest(),
            "checkpoint_revision": proposal["checkpoint_revision"],
            "base_revision": proposal["base_revision"],
        }
        namespace_digest = hashlib.sha256(
            json.dumps(namespace_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]
        xwam_provider = XWAMProposalProvider(
            client,
            cache_root=args.xwam_cache_root,
            cache_namespace=f"v031_{namespace_digest}",
        )
    model_load_seconds = time.perf_counter() - model_load_start
    selector = SafeLearnedSelector(
        SafeLearnedSelectorConfig(**args.protocol["selector"])
    )
    opportunity_selector = None
    if "xwam_oc_cowam" in requested_branches:
        from cowam.learned.opportunity_selector import (
            OpportunityConstrainedSelector,
            OpportunityConstraintConfig,
        )

        opportunity_selector = OpportunityConstrainedSelector(
            OpportunityConstraintConfig.from_mapping(
                args.protocol["opportunity_selector"]
            )
        )
    if _is_v031(args.protocol):
        from cowam.coordination.v031 import load_v031_coordination_specs

        specs = load_v031_coordination_specs(args.coordination_config)
    elif _is_v03(args.protocol):
        specs = load_expanded_coordination_specs(args.coordination_config)
    else:
        specs = load_pilot_coordination_specs(args.coordination_config)
    spec = specs[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=(
            args.protocol["instructions"][args.task]
            if _is_v03(args.protocol)
            else PILOT_INSTRUCTIONS[args.task]
        ),
        camera_type="Large_D435" if _is_v03(args.protocol) else None,
    )
    try:
        camera_pose_overrides = {}
        if _is_v031(args.protocol):
            from cowam.camera_setup import apply_static_camera_pose_overrides
            from cowam.coordination.v031 import (
                V031ProgressEvaluator,
                install_v031_object_aliases,
            )

            install_v031_object_aliases(args.task, task)
            camera_pose_overrides = apply_static_camera_pose_overrides(
                task,
                runtime["media"].get("global_camera_pose_overrides", {}),
            )
            progress_evaluator = V031ProgressEvaluator.from_task(args.task, task)
        elif _is_v03(args.protocol):
            progress_evaluator = ExpandedProgressEvaluator.from_task(args.task, task)
        else:
            progress_evaluator = PilotProgressEvaluator.from_task(args.task, task)
        adapter_common = {
            "episode_id": (
                f"{args.task}-seed-{args.seed}-{args.split_role}-unified-"
                f"v{args.protocol['schema_version']}"
            ),
            "tracked_object_fields": spec.tracked_object_fields,
            "progress_evaluator": progress_evaluator,
        }
        qpos_adapter = RoboTwinAdapter(task, **adapter_common)
        ee_adapter = RoboTwinEEAdapter(task, **adapter_common) if needs_xwam else None
        initial_observation = qpos_adapter.observe()
        initial_state = np.asarray(initial_observation.state, dtype=np.float64)
        initial_images = {
            key: np.asarray(value["rgb"])
            for key, value in initial_observation.sensors.items()
            if isinstance(value, dict) and "rgb" in value
        }
        initial_snapshot = qpos_adapter.snapshot()
        collision_checker = (
            RoboTwinStaticCollisionChecker(task)
            if _is_v03(args.protocol)
            and (
                set(requested_branches)
                & {"static_collision", "xwam_static_collision"}
                or args.oracle_label_screen_pool
                or args.oc_opportunity_scaling
                or args.oc_phase_map
                or args.oc_guided_headroom
            )
            else None
        )
        xwam_geometry_converter = None
        if (
            "xwam_static_collision" in requested_branches
            or args.oracle_label_screen_pool
            or args.oc_opportunity_scaling
            or args.oc_phase_map
            or args.oc_guided_headroom
        ):
            from cowam.baselines import RoboTwinXWAMGeometryConverter

            xwam_geometry_converter = RoboTwinXWAMGeometryConverter(task)
        if args.oracle_label_screen_pool:
            report = _run_oc_pool_confirmation(
                args=args,
                adapter=ee_adapter,
                task=task,
                ensemble=ensemble,
                selector=selector,
                opportunity_selector=opportunity_selector,
                spec=spec,
                xwam_provider=xwam_provider,
                collision_checker=collision_checker,
                xwam_geometry_converter=xwam_geometry_converter,
                screen_report=screen_report,
            )
            report["model_load_seconds"] = model_load_seconds
            report["xwam_server_health_at_start"] = xwam_health
            report["camera_pose_overrides"] = camera_pose_overrides
            _write_json(args.report, report)
            print(_json_text(report), flush=True)
            return 0 if report["ok"] else 1
        if args.oc_opportunity_scaling:
            report = _run_oc_opportunity_scaling(
                args=args,
                adapter=ee_adapter,
                task=task,
                ensemble=ensemble,
                selector=selector,
                opportunity_selector=opportunity_selector,
                spec=spec,
                xwam_provider=xwam_provider,
                collision_checker=collision_checker,
                xwam_geometry_converter=xwam_geometry_converter,
            )
            report["model_load_seconds"] = model_load_seconds
            report["xwam_server_health_at_start"] = xwam_health
            report["camera_pose_overrides"] = camera_pose_overrides
            _write_json(args.report, report)
            print(_json_text(report), flush=True)
            return 0 if report["ok"] else 1
        if args.oc_phase_map:
            report = _run_oc_phase_map(
                args=args,
                adapter=ee_adapter,
                task=task,
                ensemble=ensemble,
                selector=selector,
                opportunity_selector=opportunity_selector,
                spec=spec,
                xwam_provider=xwam_provider,
                collision_checker=collision_checker,
                xwam_geometry_converter=xwam_geometry_converter,
            )
            report["model_load_seconds"] = model_load_seconds
            report["xwam_server_health_at_start"] = xwam_health
            report["camera_pose_overrides"] = camera_pose_overrides
            _write_json(args.report, report)
            print(_json_text(report), flush=True)
            return 0 if report["ok"] else 1
        if args.oc_guided_headroom:
            report = _run_oc_guided_headroom(
                args=args,
                adapter=ee_adapter,
                task=task,
                ensemble=ensemble,
                selector=selector,
                opportunity_selector=opportunity_selector,
                spec=spec,
                xwam_provider=xwam_provider,
                collision_checker=collision_checker,
                xwam_geometry_converter=xwam_geometry_converter,
            )
            report["model_load_seconds"] = model_load_seconds
            report["xwam_server_health_at_start"] = xwam_health
            report["camera_pose_overrides"] = camera_pose_overrides
            _write_json(args.report, report)
            print(_json_text(report), flush=True)
            return 0 if report["ok"] else 1
        if args.selection_screen_only:
            report = _run_oc_selection_screen(
                args=args,
                adapter=ee_adapter,
                task=task,
                ensemble=ensemble,
                opportunity_selector=opportunity_selector,
                xwam_provider=xwam_provider,
            )
            report["model_load_seconds"] = model_load_seconds
            report["xwam_server_health_at_start"] = xwam_health
            report["camera_pose_overrides"] = camera_pose_overrides
            _write_json(args.report, report)
            print(_json_text(report), flush=True)
            return 0 if report["ok"] else 1
        branch_results = {}
        branch_start_integrity = {}
        planner_seed_audit = {}
        for index, branch_name in enumerate(requested_branches):
            adapter = (
                ee_adapter
                if _source_for_branch(branch_name) == "xwam"
                else qpos_adapter
            )
            if index:
                adapter.restore(initial_snapshot)
            execution_contract = args.protocol.get("execution", {})
            if execution_contract.get("reset_mplib_global_seed_per_branch"):
                import mplib

                planner_seed = int(args.seed) + int(
                    execution_contract.get("mplib_seed_offset", 0)
                )
                mplib.set_global_seed(planner_seed)
                planner_seed_audit[branch_name] = planner_seed
            restored = adapter.observe()
            state_error = float(
                np.max(np.abs(np.asarray(restored.state, dtype=np.float64) - initial_state))
            )
            images_equal = bool(
                initial_images
                and all(
                    np.array_equal(restored.sensors[key]["rgb"], image)
                    for key, image in initial_images.items()
                )
            )
            branch_start_integrity[branch_name] = {
                "state_max_abs": state_error,
                "all_cameras_equal": images_equal,
                "ok": state_error <= args.state_tolerance and images_equal,
            }
            branch_results[branch_name] = _run_branch(
                branch_name=branch_name,
                args=args,
                adapter=adapter,
                task=task,
                policy=policy,
                ensemble=ensemble,
                selector=selector,
                opportunity_selector=opportunity_selector,
                spec=spec,
                output_dir=args.output_dir / branch_name,
                collision_checker=collision_checker,
                xwam_provider=xwam_provider,
                xwam_geometry_converter=xwam_geometry_converter,
            )

        first_candidate_digests = {
            name: result["replans"][0]["candidate_digest"]
            for name, result in branch_results.items()
            if result["replans"]
        }
        first_catalog_digests = {
            name: result["replans"][0]["catalog_digest"]
            for name, result in branch_results.items()
            if result["replans"]
        }
        first_pool_integrity = _pool_integrity_by_block(
            first_candidate_digests, args.protocol
        )
        first_catalog_integrity = _pool_integrity_by_block(
            first_catalog_digests, args.protocol
        )
        first_pool_equal = bool(first_pool_integrity) and all(
            first_pool_integrity.values()
        )
        first_catalog_equal = bool(first_catalog_integrity) and all(
            first_catalog_integrity.values()
        )
        non_oracle_leakage_ok = all(
            replan["non_oracle_leakage_ok"]
            for name, result in branch_results.items()
            if name not in ORACLE_BRANCHES
            for replan in result["replans"]
        )
        selected_executed_identity_ok = all(
            replan["selected_executed_action_identity"]
            for result in branch_results.values()
            for replan in result["replans"]
        )
        protocol_digest = hashlib.sha256(args.protocol_config.read_bytes()).hexdigest()
        acceptance = {
            "all_expected_branches_present": set(branch_results)
            == set(requested_branches),
            "all_branches_ok": all(result["ok"] for result in branch_results.values()),
            "all_branch_starts_integrity_ok": all(
                item["ok"] for item in branch_start_integrity.values()
            ),
            "first_selected_pool_equal_within_proposer_block": first_pool_equal,
            "first_catalog_equal_within_proposer_block": first_catalog_equal,
            "non_oracle_selection_before_audit": non_oracle_leakage_ok,
            "selected_executed_action_identity": selected_executed_identity_ok,
            "all_branch_media_present": all(
                Path(result["video"]).is_file()
                and Path(result["endpoint_frames"]).is_file()
                for result in branch_results.values()
            ),
            "all_branch_media_qa": all(
                result["media_qa"] is None or result["media_qa"]["passed"]
                for result in branch_results.values()
            ),
        }
        report = {
            "schema_version": FRAMEWORK_REPORT_VERSION,
            "experiment_id": "E5-Learned-CoWAM-unified-natural-closed-loop",
            "framework_id": args.protocol["framework_id"],
            "protocol_config": str(args.protocol_config),
            "protocol_sha256": protocol_digest,
            "split_role": args.split_role,
            "evidence_scope": (
                "paired_natural_dual_proposer_pools"
                if _is_v031(args.protocol)
                else "policy_derived_event_augmentation"
            ),
            "task": args.task,
            "seed": args.seed,
            "model_load_seconds": model_load_seconds,
            "ensemble_seeds": list(ensemble.seeds),
            "proposal_protocol": (
                args.protocol["proposers"]
                if _is_v031(args.protocol)
                else _fastwam_proposal(args.protocol)
            ),
            "xwam_server_health_at_start": xwam_health,
            "branch_protocol": list(requested_branches),
            "execution_scope": (
                "explicit_branch_subset" if args.branches else args.proposer_block
            ),
            "full_protocol_branch_count": len(args.protocol["branches"]),
            "full_protocol_executed": set(requested_branches)
            == set(args.protocol["branches"]),
            "runtime_protocol": runtime,
            "branch_start_integrity": branch_start_integrity,
            "planner_seed_audit": planner_seed_audit,
            "camera_pose_overrides": camera_pose_overrides,
            "first_candidate_digests": first_candidate_digests,
            "first_catalog_digests": first_catalog_digests,
            "first_candidate_integrity_by_proposer": first_pool_integrity,
            "first_catalog_integrity_by_proposer": first_catalog_integrity,
            "branches": branch_results,
            "framework_acceptance": {
                "checks": acceptance,
                "passed": all(acceptance.values()),
            },
            "scientific_outcome_deferred_to_scaled_matrix": True,
            "ok": all(acceptance.values()),
        }
        _write_json(args.report, report)
        print(_json_text(report), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
