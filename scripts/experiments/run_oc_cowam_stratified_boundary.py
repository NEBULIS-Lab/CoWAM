#!/usr/bin/env python3
"""Evaluate OC-CoWAM on paired controlled opportunity strata at expert boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.experiments.collect_v031_counterfactual import (  # noqa: E402
    _control_summary,
    _pose_payload,
    _save_observation,
    _write_json,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ordered(values: tuple[Any, ...], indices: tuple[int, ...]) -> tuple[Any, ...]:
    return tuple(values[index] for index in indices)


def _label_payload(label: Any | None) -> dict[str, Any]:
    if label is None:
        return {
            "coordination_valid": None,
            "task_success": None,
            "recoverable": None,
            "progress_delta": None,
            "failure_modes": [],
        }
    return {
        "coordination_valid": bool(label.coordination_valid),
        "task_success": bool(label.task_success),
        "recoverable": bool(label.recoverable),
        "progress_delta": float(label.progress_delta),
        "failure_modes": [failure.value for failure in label.failure_modes],
    }


def _outcome_key(label: Any | None) -> tuple[float, ...]:
    if label is None:
        return (0.0, 0.0, 0.0, float("-inf"))
    return (
        float(label.task_success),
        float(label.coordination_valid),
        float(label.recoverable),
        float(label.progress_delta),
    )


def _audit_selection(
    *,
    stratum: str,
    method: str,
    baseline_id: str,
    selected_id: str | None,
    label_by_id: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    baseline = label_by_id[baseline_id]
    selected = label_by_id.get(selected_id)
    intervention = selected_id not in {None, baseline_id}
    baseline_valid = bool(baseline.coordination_valid)
    selected_valid = bool(selected is not None and selected.coordination_valid)
    recoverable_opportunity = bool(
        not baseline_valid
        and any(
            candidate_id != baseline_id and label.coordination_valid
            for candidate_id, label in label_by_id.items()
        )
    )
    return {
        "stratum": stratum,
        "method": method,
        "baseline_candidate_id": baseline_id,
        "selected_candidate_id": selected_id,
        "intervention": intervention,
        "fallback_used": selected_id is None,
        "baseline": _label_payload(baseline),
        "selected": _label_payload(selected),
        "recoverable_opportunity": recoverable_opportunity,
        "rescue": bool(recoverable_opportunity and selected_valid),
        "false_intervention": bool(baseline_valid and intervention),
        "harmful_intervention": bool(
            baseline_valid and intervention and not selected_valid
        ),
        "beneficial_intervention": bool(
            intervention and _outcome_key(selected) > _outcome_key(baseline)
        ),
        "no_effect_intervention": bool(
            intervention and _outcome_key(selected) == _outcome_key(baseline)
        ),
        "selection": selection,
    }


def _record_branch_media(
    *,
    adapter: Any,
    snapshot: Any,
    candidate: Any,
    role: str,
    task_name: str,
    seed: int,
    output_dir: Path,
    media_spec: Any,
    execution_steps: int,
    state_tolerance: float,
) -> dict[str, Any]:
    from cowam.media import MultiCameraRecorder, validate_media_manifest

    adapter.restore(snapshot)
    initial = adapter.observe()
    initial_state = np.asarray(initial.state, dtype=np.float64)
    recorder = MultiCameraRecorder(media_spec)
    recorder.append(initial, events=("boundary",))
    execution_error = None
    executed_steps = 0
    try:
        for action in candidate.actions[:execution_steps]:
            observation = adapter.step(action)
            recorder.append(observation)
            executed_steps += 1
    except (RuntimeError, ValueError, AssertionError, IndexError) as error:
        execution_error = {
            "type": type(error).__name__,
            "message": str(error)[:2000],
        }
    recorder.mark_event("terminal")
    prefix = f"cowam_e11_{task_name}_s{seed}_{role}"
    manifest = recorder.export(output_dir, prefix=prefix)
    qa = validate_media_manifest(manifest)
    _write_json(output_dir / f"{prefix}__media_qa.json", qa)
    adapter.restore(snapshot)
    restored_state = np.asarray(adapter.observe().state, dtype=np.float64)
    restore_error = float(np.max(np.abs(restored_state - initial_state)))
    return {
        "role": role,
        "candidate_id": candidate.candidate_id,
        "executed_steps": executed_steps,
        "execution_error": execution_error,
        "manifest": manifest,
        "qa": qa,
        "restore_state_max_abs": restore_error,
        "ok": bool(qa["passed"] and restore_error <= state_tolerance),
    }


def _safe_selector_decision(
    *,
    candidates: tuple[Any, ...],
    scores: dict[str, Any],
    selector: Any,
    current_state: tuple[float, ...],
) -> tuple[str | None, dict[str, Any]]:
    decision = selector.select(candidates, scores, current_state=current_state)
    return (
        None if decision.fallback_used else decision.selected_candidate_id,
        decision.to_dict(),
    )


def _future_consensus_decision(
    *,
    candidates: tuple[Any, ...],
    scores: dict[str, float],
) -> tuple[str, dict[str, Any]]:
    from cowam.evaluation.future_consensus import select_consensus_candidate

    values = np.asarray(
        [float(scores[candidate.candidate_id]) for candidate in candidates],
        dtype=np.float64,
    )
    selected_index = int(select_consensus_candidate(values))
    selected_id = candidates[selected_index].candidate_id
    ranking = np.argsort(-values, kind="stable")
    return selected_id, {
        "selected_candidate_id": selected_id,
        "selected_index": selected_index,
        "fallback_used": False,
        "reason": "xwam_future_consensus",
        "ranking": [candidates[int(index)].candidate_id for index in ranking],
        "candidate_scores": {
            candidate.candidate_id: float(values[index])
            for index, candidate in enumerate(candidates)
        },
    }


def _static_collision_decision(
    *,
    candidates: tuple[Any, ...],
    collision_results: tuple[Any, ...],
) -> tuple[str | None, dict[str, Any]]:
    from cowam.baselines import select_first_collision_free

    return select_first_collision_free(
        tuple(candidate.candidate_id for candidate in candidates),
        collision_results,
    )


def _cross_modal_components(
    diagnostics: dict[str, Any],
) -> dict[str, dict[str, float]]:
    opportunity = diagnostics["opportunity_constrained"]
    return {
        str(name): {str(key): float(value) for key, value in values.items()}
        for name, values in opportunity["score_components"].items()
    }


def _mean_component_scores(
    components: dict[str, dict[str, float]],
    names: tuple[str, ...],
) -> dict[str, float]:
    candidate_ids = tuple(components[names[0]])
    if any(set(components[name]) != set(candidate_ids) for name in names):
        raise ValueError("Opportunity score components are not candidate-aligned")
    return {
        candidate_id: float(
            np.mean([components[name][candidate_id] for name in names])
        )
        for candidate_id in candidate_ids
    }


def _freeze_selections(
    *,
    controlled: Any,
    current_scores: dict[str, Any],
    future_scores: dict[str, Any],
    future_diagnostics: dict[str, Any],
    consensus_scores: dict[str, float],
    shuffled_scores: dict[str, Any],
    shuffled_diagnostics: dict[str, Any],
    selector: Any,
    opportunity_selector: Any,
    geometry: Any,
    current_state: tuple[float, ...],
) -> dict[str, dict[str, dict[str, Any]]]:
    from cowam.learned.opportunity_selector import OpportunityConstrainedSelector

    fixed_candidates = controlled.pool.candidates
    fixed_collision = geometry.collision_results
    natural_top1_id = controlled.natural_top1_candidate_id
    cross_scores = future_diagnostics["opportunity_constrained"]["candidate_scores"]
    shuffled_cross_scores = shuffled_diagnostics["opportunity_constrained"][
        "candidate_scores"
    ]
    components = _cross_modal_components(future_diagnostics)
    config = opportunity_selector.config
    ablation_specs = {
        "pairing_shuffle": (
            config,
            shuffled_scores,
            shuffled_cross_scores,
            {"ablation": "pairing_shuffle"},
        ),
        "action_only": (
            replace(config, modalities=("temporal_alignment",)),
            future_scores,
            _mean_component_scores(components, ("temporal_alignment",)),
            {"ablation": "temporal_alignment_only"},
        ),
        "future_only": (
            replace(config, modalities=("rgb", "depth", "smoothness")),
            future_scores,
            _mean_component_scores(components, ("rgb", "depth", "smoothness")),
            {"ablation": "future_only_without_action_alignment"},
        ),
        "rgb_only": (
            replace(config, modalities=("rgb",)),
            future_scores,
            _mean_component_scores(components, ("rgb",)),
            {"ablation": "rgb_only"},
        ),
        "rgb_depth": (
            replace(config, modalities=("rgb", "depth")),
            future_scores,
            _mean_component_scores(components, ("rgb", "depth")),
            {"ablation": "rgb_depth"},
        ),
        "no_utility_floor": (
            replace(config, min_intervention_utility_lcb=0.0),
            future_scores,
            cross_scores,
            {"ablation": "no_absolute_utility_floor"},
        ),
        "no_intervention_margin": (
            replace(config, intervention_margin=0.0),
            future_scores,
            cross_scores,
            {"ablation": "no_intervention_margin"},
        ),
        "no_risk_ucb": (
            replace(
                config,
                max_risk_ucb=1.0,
                risk_std_weight=0.0,
                aleatoric_weight=0.0,
            ),
            future_scores,
            cross_scores,
            {"ablation": "mean_risk_only_no_ucb"},
        ),
    }

    strata = {
        "opportunity_positive": controlled.stress_index,
        "opportunity_negative": 0,
    }
    frozen: dict[str, dict[str, dict[str, Any]]] = {}
    for stratum, baseline_index in strata.items():
        order = controlled.ordered_indices(baseline_index=baseline_index)
        candidates = _ordered(fixed_candidates, order)
        collision = _ordered(fixed_collision, order)
        baseline_id = candidates[0].candidate_id
        methods: dict[str, dict[str, Any]] = {
            "always_abstain": {
                "selected_candidate_id": baseline_id,
                "selection": {
                    "selected_candidate_id": baseline_id,
                    "fallback_used": False,
                    "reason": "preserve_stratum_baseline",
                },
            },
            "policy_top1": {
                "selected_candidate_id": natural_top1_id,
                "selection": {
                    "selected_candidate_id": natural_top1_id,
                    "fallback_used": False,
                    "reason": "natural_xwam_top1",
                },
            },
        }
        selected_id, selection = _static_collision_decision(
            candidates=candidates,
            collision_results=collision,
        )
        methods["static_collision"] = {
            "selected_candidate_id": selected_id,
            "selection": selection,
        }
        selected_id, selection = _safe_selector_decision(
            candidates=candidates,
            scores=current_scores,
            selector=selector,
            current_state=current_state,
        )
        methods["current_action"] = {
            "selected_candidate_id": selected_id,
            "selection": selection,
        }
        selected_id, selection = _future_consensus_decision(
            candidates=candidates,
            scores=consensus_scores,
        )
        methods["future_consensus"] = {
            "selected_candidate_id": selected_id,
            "selection": selection,
        }
        selected_id, selection = _safe_selector_decision(
            candidates=candidates,
            scores=future_scores,
            selector=selector,
            current_state=current_state,
        )
        methods["cowam"] = {
            "selected_candidate_id": selected_id,
            "selection": selection,
        }
        candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
        selected_id, selection = opportunity_selector.select(
            candidate_ids,
            future_scores,
            cross_scores,
            baseline_index=0,
        )
        methods["oc_cowam"] = {
            "selected_candidate_id": selected_id,
            "selection": selection,
        }
        for name, (ablation_config, scores, values, metadata) in ablation_specs.items():
            ablation_selector = OpportunityConstrainedSelector(ablation_config)
            selected_id, selection = ablation_selector.select(
                candidate_ids,
                scores,
                values,
                baseline_index=0,
            )
            methods[name] = {
                "selected_candidate_id": selected_id,
                "selection": {**selection, **metadata},
            }
        frozen[stratum] = methods
    return frozen


def _evaluate_boundary(
    *,
    args: argparse.Namespace,
    protocol: dict[str, Any],
    e11: dict[str, Any],
    task: Any,
    adapter: Any,
    spec: Any,
    snapshot: Any,
) -> dict[str, Any]:
    from cowam.baselines import RoboTwinStaticCollisionChecker, RoboTwinXWAMGeometryConverter
    from cowam.controlled_opportunity import (
        build_controlled_cross_modal_opportunity_pool,
        build_pairing_shuffle_ablation,
    )
    from cowam.coordination.v031 import V031OracleCoordinationLabeler
    from cowam.evaluation.oracle_selection import select_oracle_candidate
    from cowam.learned.dual_source_runtime import (
        DualSourceOnlineEnsemble,
        validate_score_mapping,
    )
    from cowam.learned.opportunity_selector import (
        OpportunityConstrainedSelector,
        OpportunityConstraintConfig,
    )
    from cowam.learned.runtime import SafeLearnedSelector, SafeLearnedSelectorConfig
    from cowam.media import MediaSpec
    from cowam.predictors import OraclePredictor
    from cowam.schemas import to_jsonable
    from cowam.xwam_branching import (
        XWAMProposalProvider,
        evaluate_xwam_static_geometry,
        xwam_hold_action,
    )
    from cowam.xwam_runtime import XWAMRPCClient, save_candidate_pool

    adapter.restore(snapshot)
    observation = adapter.observe()
    initial_state = np.asarray(observation.state, dtype=np.float64)
    initial_contacts = adapter.get_contacts()
    initial_objects = adapter.get_object_states()
    initial_agents = adapter.get_agent_states()
    initial_progress = adapter.get_task_progress()
    state_root = args.output_dir / f"decision-{args.decision_index:02d}"
    state_root.mkdir(parents=True, exist_ok=True)
    _save_observation(state_root / "observation.npz", observation)

    model_started = time.perf_counter()
    ensemble = DualSourceOnlineEnsemble(
        visual_encoder_dir=args.visual_encoder_dir,
        structured_evaluation_reports=args.structured_evaluation_reports,
        xwam_evaluation_reports=args.xwam_evaluation_reports,
        structured_normalization_path=args.structured_normalization,
        xwam_normalization_path=args.xwam_normalization,
        xwam_feature_normalization_path=args.xwam_feature_normalization,
        device=torch.device(args.device),
    )
    model_load_seconds = time.perf_counter() - model_started
    opportunity_config = OpportunityConstraintConfig.from_mapping(
        protocol["opportunity_selector"]
    )
    opportunity_selector = OpportunityConstrainedSelector(opportunity_config)
    selector = SafeLearnedSelector(SafeLearnedSelectorConfig(**protocol["selector"]))

    proposer = protocol["proposers"]["xwam"]
    endpoint = args.endpoint or str(proposer["runtime_endpoint"])
    namespace = (
        f"e11_{_sha256(args.protocol_config)[:12]}_"
        f"{_sha256(args.e11_config)[:12]}"
    )
    provider = XWAMProposalProvider(
        XWAMRPCClient(endpoint, timeout_seconds=args.xwam_timeout_seconds),
        cache_root=args.xwam_cache_root,
        cache_namespace=namespace,
    )
    health = provider.client.health()
    if health.get("state") != "ready":
        raise RuntimeError(f"X-WAM service is not ready: {health}")

    proposal_started = time.perf_counter()
    proposal = provider.propose(
        task.get_obs(),
        prompt=protocol["instructions"][args.task],
        task_index=list(protocol["tasks"]).index(args.task),
        episode_seed=args.seed,
        replan_index=args.decision_index,
        count=int(e11["controlled_pool"]["natural_candidate_count"]),
    )
    proposal_seconds = time.perf_counter() - proposal_started
    controlled_spec = e11["controlled_pool"]
    controlled_kwargs: dict[str, Any] = {
        "source_natural_index": int(controlled_spec["source_natural_index"]),
        "release_step": int(controlled_spec["release_step"]),
        "release_target": float(controlled_spec["release_target"]),
        "release_arms": tuple(
            str(value) for value in controlled_spec["release_arms"]
        ),
        "future_transform": str(controlled_spec["future_transform"]),
    }
    if os.environ.get("COWAM_CONTEXTUAL_INTERVENTION") == "1":
        controlled_kwargs.update(
            {
                "task_name": args.task,
                "initial_object_states": initial_objects,
                "initial_agent_states": initial_agents,
            }
        )
    controlled = build_controlled_cross_modal_opportunity_pool(
        proposal.observation,
        proposal.pool,
        **controlled_kwargs,
    )
    shuffled_pool = build_pairing_shuffle_ablation(
        proposal.observation,
        controlled,
        shift=1,
    )
    fixed_manifest = save_candidate_pool(state_root / "fixed_pool", controlled.pool)
    shuffled_manifest = save_candidate_pool(
        state_root / "pairing_shuffle_pool", shuffled_pool
    )
    _write_json(state_root / "controlled_pool_manifest.json", controlled.manifest())

    current_scores, current_diagnostics = ensemble.score_xwam_variant(
        observation,
        controlled.pool,
        verifier="current_only",
    )
    future_scores, future_diagnostics = ensemble.score_xwam_variant(
        observation,
        controlled.pool,
        verifier="learned_future",
        opportunity_config=opportunity_config,
    )
    consensus_scores, consensus_diagnostics = (
        ensemble.score_xwam_future_consensus(controlled.pool)
    )
    shuffled_scores, shuffled_diagnostics = ensemble.score_xwam_variant(
        observation,
        shuffled_pool,
        verifier="learned_future",
        opportunity_config=opportunity_config,
    )
    for scores in (current_scores, future_scores, shuffled_scores):
        validate_score_mapping(scores)

    geometry = evaluate_xwam_static_geometry(
        controlled.pool,
        converter=RoboTwinXWAMGeometryConverter(task),
        collision_checker=RoboTwinStaticCollisionChecker(task),
        current_qpos=initial_state,
    )
    frozen = _freeze_selections(
        controlled=controlled,
        current_scores=current_scores,
        future_scores=future_scores,
        future_diagnostics=future_diagnostics,
        consensus_scores=consensus_scores,
        shuffled_scores=shuffled_scores,
        shuffled_diagnostics=shuffled_diagnostics,
        selector=selector,
        opportunity_selector=opportunity_selector,
        geometry=geometry,
        current_state=xwam_hold_action(proposal.observation),
    )
    selections_frozen_at = time.perf_counter()
    _write_json(
        state_root / "scores_and_frozen_selections.json",
        to_jsonable(
            {
                "current_scores": current_scores,
                "current_diagnostics": current_diagnostics,
                "future_scores": future_scores,
                "future_diagnostics": future_diagnostics,
                "future_consensus_scores": consensus_scores,
                "future_consensus_diagnostics": consensus_diagnostics,
                "pairing_shuffle_scores": shuffled_scores,
                "pairing_shuffle_diagnostics": shuffled_diagnostics,
                "geometry": geometry,
                "frozen_selections": frozen,
            }
        ),
    )

    labeler = V031OracleCoordinationLabeler(
        spec,
        initial_contacts=initial_contacts,
        initial_object_states=initial_objects,
        initial_progress=initial_progress,
        initial_agent_states=initial_agents,
    )
    oracle_started_at = time.perf_counter()
    futures = OraclePredictor(adapter).predict_batch_resilient(
        observation,
        controlled.pool.candidates,
        execution_exceptions=(RuntimeError, ValueError, AssertionError, IndexError),
    )
    labels = tuple(labeler.label(future) for future in futures)
    oracle_seconds = time.perf_counter() - oracle_started_at
    if oracle_started_at < selections_frozen_at:
        raise RuntimeError("Oracle evaluation began before selection freeze")
    label_by_id = {label.candidate_id: label for label in labels}
    oracle_id = select_oracle_candidate(labels)
    rows = []
    for stratum, methods in frozen.items():
        baseline_id = (
            controlled.stress_candidate_id
            if stratum == "opportunity_positive"
            else controlled.natural_top1_candidate_id
        )
        for method, payload in methods.items():
            rows.append(
                _audit_selection(
                    stratum=stratum,
                    method=method,
                    baseline_id=baseline_id,
                    selected_id=payload["selected_candidate_id"],
                    label_by_id=label_by_id,
                    selection=payload["selection"],
                )
            )
        rows.append(
            _audit_selection(
                stratum=stratum,
                method="oracle",
                baseline_id=baseline_id,
                selected_id=oracle_id,
                label_by_id=label_by_id,
                selection={
                    "selected_candidate_id": oracle_id,
                    "fallback_used": False,
                    "reason": "oracle_upper_bound",
                },
            )
        )
    _write_json(state_root / "oracle_futures.json", to_jsonable(futures))
    _write_json(state_root / "oracle_labels.json", to_jsonable(labels))
    _write_json(state_root / "stratified_rows.json", rows)

    adapter.restore(snapshot)
    restore_error = float(
        np.max(
            np.abs(
                np.asarray(adapter.observe().state, dtype=np.float64) - initial_state
            )
        )
    )
    execution_failures = sum(
        bool(future.metadata.get("execution_failed")) for future in futures
    )
    media_spec = MediaSpec.from_mapping(protocol["runtime"]["media"])
    positive_oc_id = frozen["opportunity_positive"]["oc_cowam"][
        "selected_candidate_id"
    ]
    candidate_by_id = {
        candidate.candidate_id: candidate for candidate in controlled.pool.candidates
    }
    media_roles = {
        "controlled_stress": controlled.stress_candidate_id,
        "natural_top1": controlled.natural_top1_candidate_id,
        "oc_positive": positive_oc_id,
    }
    media = {}
    media_dir = state_root / "media"
    for role, candidate_id in media_roles.items():
        if candidate_id is None:
            media[role] = {
                "role": role,
                "candidate_id": None,
                "ok": False,
                "reason": "selector_fallback_has_no_candidate_media",
            }
            continue
        media[role] = _record_branch_media(
            adapter=adapter,
            snapshot=snapshot,
            candidate=candidate_by_id[candidate_id],
            role=role,
            task_name=args.task,
            seed=args.seed,
            output_dir=media_dir,
            media_spec=media_spec,
            execution_steps=args.execution_steps,
            state_tolerance=float(e11["acceptance"]["state_restore_tolerance"]),
        )

    positive_baseline = label_by_id[controlled.stress_candidate_id]
    negative_baseline = label_by_id[controlled.natural_top1_candidate_id]
    positive_opportunity = bool(
        not positive_baseline.coordination_valid
        and any(
            label.coordination_valid
            for candidate_id, label in label_by_id.items()
            if candidate_id != controlled.stress_candidate_id
        )
    )
    negative_valid = bool(negative_baseline.coordination_valid)
    result = {
        "schema_version": "0.1.0",
        "experiment_id": e11["experiment_id"],
        "task": args.task,
        "seed": args.seed,
        "decision_index": args.decision_index,
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": _sha256(args.protocol_config),
        "e11_config": str(args.e11_config),
        "e11_config_sha256": _sha256(args.e11_config),
        "model_load_seconds": model_load_seconds,
        "proposal_seconds": proposal_seconds,
        "xwam_health": health,
        "xwam_cache_hit": proposal.cache_hit,
        "fixed_pool_manifest": fixed_manifest,
        "pairing_shuffle_manifest": shuffled_manifest,
        "controlled_pool": controlled.manifest(),
        "selection_frozen_before_oracle": True,
        "oracle_seconds": oracle_seconds,
        "oracle_candidate_id": oracle_id,
        "candidate_count": len(labels),
        "candidate_execution_failure_count": execution_failures,
        "positive_opportunity": positive_opportunity,
        "negative_baseline_valid": negative_valid,
        "rows": rows,
        "media": media,
        "restore_state_max_abs": restore_error,
        "checks": {
            "candidate_count_is_five": len(labels) == 5,
            "selection_frozen_before_oracle": True,
            "state_restored": restore_error
            <= float(e11["acceptance"]["state_restore_tolerance"]),
            "candidate_execution_failure_rate_ok": execution_failures / len(labels)
            <= float(
                e11["acceptance"]["maximum_candidate_execution_failure_rate"]
            ),
            "all_media_qa_pass": all(item.get("ok") for item in media.values()),
        },
    }
    result["ok"] = all(result["checks"].values())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--e11-config", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--xwam-cache-root", type=Path, required=True)
    parser.add_argument("--xwam-timeout-seconds", type=float, default=7200.0)
    parser.add_argument("--visual-encoder-dir", type=Path, required=True)
    parser.add_argument(
        "--structured-evaluation-reports", type=Path, nargs="+", required=True
    )
    parser.add_argument("--xwam-evaluation-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--structured-normalization", type=Path, required=True)
    parser.add_argument("--xwam-normalization", type=Path, required=True)
    parser.add_argument("--xwam-feature-normalization", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--decision-index", type=int, required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument(
        "--planner", choices=("mplib_screw", "mplib_RRT"), default="mplib_screw"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execution-steps", type=int, default=16)
    parser.add_argument("--expert-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "protocol_config",
        "e11_config",
        "coordination_config",
        "robotwin_root",
        "xwam_cache_root",
        "visual_encoder_dir",
        "structured_normalization",
        "xwam_normalization",
        "xwam_feature_normalization",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for name in ("structured_evaluation_reports", "xwam_evaluation_reports"):
        setattr(
            args,
            name,
            [path.expanduser().resolve() for path in getattr(args, name)],
        )

    protocol = json.loads(args.protocol_config.read_text(encoding="utf-8"))
    e11 = json.loads(args.e11_config.read_text(encoding="utf-8"))
    if args.task not in e11["tasks"]:
        parser.error(f"Task {args.task!r} is outside the E11 task set")
    expected_index = int(e11["decision_index_by_task"][args.task])
    if args.decision_index != expected_index:
        parser.error(
            f"E11 decision index for {args.task} is frozen to {expected_index}"
        )
    if args.execution_steps <= 0:
        parser.error("execution steps must be positive")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from cowam.camera_setup import apply_static_camera_pose_overrides
    from cowam.coordination.v031 import (
        V031ProgressEvaluator,
        install_v031_object_aliases,
        load_v031_coordination_specs,
    )
    from cowam.environments import RoboTwinEEAdapter, load_robotwin_task

    specs = load_v031_coordination_specs(args.coordination_config)
    spec = specs[args.task]
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config=args.task_config,
        seed=args.seed,
        planner=args.planner,
        instruction=protocol["instructions"][args.task],
        camera_type="Large_D435",
    )
    started = time.perf_counter()
    try:
        camera_overrides = apply_static_camera_pose_overrides(
            task,
            protocol["runtime"]["media"].get("global_camera_pose_overrides", {}),
        )
        install_v031_object_aliases(args.task, task)
        adapter = RoboTwinEEAdapter(
            task,
            episode_id=f"{args.task}-seed-{args.seed}-e11-expert-boundary",
            tracked_object_fields=spec.tracked_object_fields,
            progress_evaluator=V031ProgressEvaluator.from_task(args.task, task),
        )
        original_take_dense_action = task.take_dense_action
        original_together_move_to_pose = task.together_move_to_pose
        boundaries = []
        boundary_snapshot = None

        def record_boundary(
            primitive_kind: str,
            control: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal boundary_snapshot
            index = len(boundaries)
            boundary = {
                "decision_index": index,
                "primitive_kind": primitive_kind,
                "control": control,
                "selected": index == args.decision_index,
                "expert_progress_before": adapter.get_task_progress(),
            }
            boundaries.append(boundary)
            if boundary["selected"]:
                boundary_snapshot = adapter.snapshot()
            return boundary

        def finish_boundary(boundary: dict[str, Any]) -> None:
            boundary["expert_progress_after"] = adapter.get_task_progress()
            boundary["expert_success_after"] = adapter.get_success()

        def capture_then_execute(
            control_sequence: dict[str, Any], save_freq: int = -1
        ) -> Any:
            boundary = record_boundary(
                "dense_control", _control_summary(control_sequence)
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
            boundary = record_boundary(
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
        expert_info = None
        expert_error = None
        try:
            expert_info = task.play_once()
        except Exception as error:
            expert_error = {
                "type": type(error).__name__,
                "message": str(error)[:2000],
            }
        finally:
            task.take_dense_action = original_take_dense_action
            task.together_move_to_pose = original_together_move_to_pose

        planner_success = bool(getattr(task, "plan_success", False))
        expert_success = bool(
            expert_error is None and planner_success and adapter.get_success()
        )
        expert_report = {
            "task": args.task,
            "seed": args.seed,
            "decision_index": args.decision_index,
            "expert_only": args.expert_only,
            "planner_success": planner_success,
            "expert_success": expert_success,
            "expert_error": expert_error,
            "expert_info": expert_info,
            "decision_count": len(boundaries),
            "target_boundary_reached": boundary_snapshot is not None,
            "boundaries": boundaries,
            "camera_pose_overrides": camera_overrides,
        }
        if args.expert_only or not expert_success or boundary_snapshot is None:
            report = {
                "schema_version": "0.1.0",
                "experiment_id": e11["experiment_id"],
                **expert_report,
                "full_evaluation": None,
                "wall_seconds": time.perf_counter() - started,
                "ok": bool(expert_success and boundary_snapshot is not None),
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            _write_json(args.report, report)
            print(json.dumps(report, indent=2), flush=True)
            return 0 if report["ok"] else 1

        full_evaluation = _evaluate_boundary(
            args=args,
            protocol=protocol,
            e11=e11,
            task=task,
            adapter=adapter,
            spec=spec,
            snapshot=boundary_snapshot,
        )
        report = {
            "schema_version": "0.1.0",
            "experiment_id": e11["experiment_id"],
            **expert_report,
            "full_evaluation": full_evaluation,
            "wall_seconds": time.perf_counter() - started,
            "ok": bool(expert_success and full_evaluation["ok"]),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
