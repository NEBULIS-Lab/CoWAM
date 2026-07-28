#!/usr/bin/env python3
"""Audit online/offline probability parity for every v0.3.1 model seed."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cowam.data.v031_xwam import _load_pool_arrays
from cowam.learned.dual_source_runtime import DualSourceOnlineEnsemble
from cowam.learned.protocol_selection import (
    build_protocol_selector,
    select_protocol_group,
)
from cowam.learned.runtime import CAMERA_SENSOR_KEYS, LearnedCandidateScore
from cowam.learned.training import EVENT_NAMES
from cowam.proposers.xwam import XWAM_RELATIVE_EE_14, XWAM_VIEW_ORDER, array_sha256
from cowam.schemas import ROBOTWIN_EE_16, JointActionCandidate, Observation
from cowam.xwam_runtime import (
    XWAMCandidatePool,
    XWAMGeneratedSample,
    XWAMSourceCandidate,
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _reference_by_seed(
    paths: list[Path], *, source: str
) -> dict[int, dict[tuple[str, str], dict[str, Any]]]:
    references = {}
    for configured in paths:
        path = configured.expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        checks = {
            "source": payload.get("source") == source,
            "split": payload.get("split") == "validation",
            "split_protocol": payload.get("split_protocol") == "primary",
            "heldout_not_used": payload.get("calibration", {}).get("heldout_used")
            is False,
            "ok": payload.get("ok") is True,
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise ValueError(f"Parity reference {path} failed: {failed}")
        seed = int(payload["training_seed"])
        if seed in references:
            raise ValueError(f"Duplicate parity reference seed: {seed}")
        rows = {}
        for record in payload["prediction_records"]:
            key = (str(record["group_id"]), str(record["candidate_id"]))
            if key in rows:
                raise ValueError(f"Duplicate parity reference identity: {key}")
            rows[key] = record
        references[seed] = rows
    if not references:
        raise ValueError(f"No {source} parity references")
    return references


def compare_online_scores(
    *,
    group_id: str,
    scores: dict[str, LearnedCandidateScore],
    seeds: tuple[int, ...],
    references: dict[int, dict[tuple[str, str], dict[str, Any]]],
    variant: str,
    atol: float,
) -> dict[str, Any]:
    """Compare one online score mapping against calibrated candidate records."""
    if tuple(sorted(references)) != tuple(seeds):
        raise ValueError("Online ensemble seeds differ from offline reports")
    errors = []
    auxiliary_errors = []
    worst = None
    comparison_count = 0
    for candidate_id, score in scores.items():
        if len(score.per_seed_probabilities) != len(seeds):
            raise ValueError("Online score omits a model seed")
        expected_probabilities = []
        expected_progress = []
        expected_aleatoric = []
        auxiliary_available = True
        for seed_index, seed in enumerate(seeds):
            key = (group_id, candidate_id)
            if key not in references[seed]:
                raise ValueError(f"Offline report lacks candidate identity: {seed}/{key}")
            expected = references[seed][key]["probabilities"][variant]
            expected_probabilities.append(
                [float(expected[event]) for event in EVENT_NAMES]
            )
            record = references[seed][key]
            if (
                variant not in record.get("predicted_progress", {})
                or variant not in record.get("aleatoric_uncertainty", {})
            ):
                auxiliary_available = False
            else:
                expected_progress.append(float(record["predicted_progress"][variant]))
                expected_aleatoric.append(
                    float(record["aleatoric_uncertainty"][variant])
                )
            observed = score.per_seed_probabilities[seed_index]
            for event_index, event in enumerate(EVENT_NAMES):
                error = abs(float(observed[event_index]) - float(expected[event]))
                errors.append(error)
                comparison_count += 1
                if worst is None or error > worst["absolute_error"]:
                    worst = {
                        "training_seed": seed,
                        "candidate_id": candidate_id,
                        "event": event,
                        "expected": float(expected[event]),
                        "observed": float(observed[event_index]),
                        "absolute_error": error,
                    }
        if auxiliary_available:
            probability_array = np.asarray(expected_probabilities, dtype=np.float64)
            progress_array = np.asarray(expected_progress, dtype=np.float64)
            expected_epistemic = float(
                probability_array.std(axis=0, ddof=0).max()
            )
            expected_aleatoric_mean = float(np.mean(expected_aleatoric))
            expected_uncertainty = float(
                np.clip(expected_epistemic + 0.5 * expected_aleatoric_mean, 0.0, 1.0)
            )
            expected_progress_score = float(
                np.clip(
                    0.5 * np.mean(1.0 / (1.0 + np.exp(-progress_array)))
                    + 0.5 * probability_array[:, -1].mean(),
                    0.0,
                    1.0,
                )
            )
            for observed_value, expected_value in (
                (score.epistemic_uncertainty, expected_epistemic),
                (score.aleatoric_uncertainty, expected_aleatoric_mean),
                (score.uncertainty, expected_uncertainty),
                (score.expected_progress, expected_progress_score),
            ):
                auxiliary_errors.append(abs(observed_value - expected_value))
    maximum = max(errors, default=float("inf"))
    maximum_auxiliary = max(auxiliary_errors, default=0.0)
    return {
        "group_id": group_id,
        "variant": variant,
        "candidate_count": len(scores),
        "comparison_count": comparison_count,
        "maximum_absolute_error": maximum,
        "mean_absolute_error": float(np.mean(errors)) if errors else None,
        "auxiliary_comparison_count": len(auxiliary_errors),
        "maximum_auxiliary_absolute_error": maximum_auxiliary,
        "worst": worst,
        "atol": atol,
        "ok": bool(
            errors
            and maximum <= atol
            and (not auxiliary_errors or maximum_auxiliary <= atol)
        ),
    }


def _observation(
    group: dict[str, Any], arrays: dict[str, np.ndarray], *, source: str
) -> Observation:
    names = CAMERA_SENSOR_KEYS if source == "structured" else XWAM_VIEW_ORDER
    images = np.asarray(arrays["images"], dtype=np.uint8)
    if images.shape[0] != len(names):
        raise ValueError(f"{source} group camera count mismatch")
    sensors = {
        name: {"rgb": np.ascontiguousarray(images[index])}
        for index, name in enumerate(names)
    }
    return Observation(
        episode_id=str(group["episode_id"]),
        step=int(group.get("decision_index", 0)),
        instruction=str(group["instruction"]),
        state=tuple(float(value) for value in arrays["observation_state"]),
        sensors=sensors,
    )


def _structured_candidates(arrays: dict[str, np.ndarray]) -> tuple[JointActionCandidate, ...]:
    actions = np.asarray(arrays["actions"], dtype=np.float32)
    mask = np.asarray(arrays["action_mask"], dtype=bool)
    candidate_ids = tuple(str(value) for value in arrays["candidate_ids"])
    candidates = []
    for index, candidate_id in enumerate(candidate_ids):
        horizon = int(mask[index].sum())
        if horizon <= 0 or not mask[index, :horizon].all() or mask[index, horizon:].any():
            raise ValueError(f"Non-prefix action mask for {candidate_id}")
        candidates.append(
            JointActionCandidate.from_sequence(
                candidate_id,
                np.ascontiguousarray(actions[index, :horizon]),
            )
        )
    return tuple(candidates)


def _xwam_pool(group: dict[str, Any]) -> XWAMCandidatePool:
    raw, _, _ = _load_pool_arrays(Path(group["source_dir"]))
    candidate_ids = tuple(str(value) for value in raw["candidate_ids"])
    sources = []
    samples = []
    for index, candidate_id in enumerate(candidate_ids):
        seed = int(raw["generation_seeds"][index])
        relative = np.ascontiguousarray(raw["relative_actions"][index], dtype=np.float32)
        absolute = np.ascontiguousarray(
            raw["absolute_ee_actions"][index], dtype=np.float64
        )
        source_candidate = JointActionCandidate.from_sequence(
            candidate_id,
            relative,
            action_spec=XWAM_RELATIVE_EE_14,
            generation_seed=seed,
        )
        execution_candidate = JointActionCandidate.from_sequence(
            candidate_id,
            absolute,
            action_spec=ROBOTWIN_EE_16,
            generation_seed=seed,
        )
        sources.append(
            XWAMSourceCandidate(
                source_candidate=source_candidate,
                execution_candidate=execution_candidate,
                absolute_ee_actions=absolute,
                relative_action_sha256=array_sha256(relative),
                absolute_ee_sha256=array_sha256(absolute),
            )
        )
        samples.append(
            XWAMGeneratedSample(
                generation_seed=seed,
                relative_actions=relative,
                predicted_proprios=np.ascontiguousarray(
                    raw["predicted_proprios"][index], dtype=np.float32
                ),
                rgb_futures=np.ascontiguousarray(
                    raw["rgb_futures"][index], dtype=np.uint8
                ),
                depth_futures=np.ascontiguousarray(
                    raw["depth_futures"][index], dtype=np.uint8
                ),
            )
        )
    return XWAMCandidatePool(tuple(sources), tuple(samples))


def _selector_parity(
    *,
    group_id: str,
    candidates: tuple[JointActionCandidate, ...],
    scores: dict[str, LearnedCandidateScore],
    seeds: tuple[int, ...],
    references: dict[int, dict[tuple[str, str], dict[str, Any]]],
    variant: str,
    selector_contract: dict[str, Any],
) -> dict[str, Any]:
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    probabilities = []
    progress = []
    aleatoric = []
    for seed in seeds:
        records = [references[seed][(group_id, candidate_id)] for candidate_id in candidate_ids]
        probabilities.append(
            [
                [float(record["probabilities"][variant][event]) for event in EVENT_NAMES]
                for record in records
            ]
        )
        progress.append(
            [float(record["predicted_progress"][variant]) for record in records]
        )
        aleatoric.append(
            [float(record["aleatoric_uncertainty"][variant]) for record in records]
        )
    offline = select_protocol_group(
        candidate_ids=candidate_ids,
        probability_tensor=np.asarray(probabilities, dtype=np.float64),
        progress_tensor=np.asarray(progress, dtype=np.float64),
        aleatoric_tensor=np.asarray(aleatoric, dtype=np.float64),
        selector_contract=selector_contract,
    )
    online = build_protocol_selector(selector_contract).select(
        candidates,
        scores,
        current_state=(0.0,) * candidates[0].action_spec.dimension,
    )
    offline_selected = (
        None
        if offline["selected_candidate_offset"] is None
        else candidate_ids[int(offline["selected_candidate_offset"])]
    )
    checks = {
        "selected_candidate": online.selected_candidate_id == offline_selected,
        "fallback": online.fallback_used == offline["fallback_used"],
        "reason": online.reason == offline["reason"],
        "admissible_candidates": list(online.admissible_candidate_ids)
        == [candidate_ids[index] for index in offline["admissible_candidate_offsets"]],
    }
    return {
        "variant": variant,
        "offline_selected_candidate_id": offline_selected,
        "online_selected_candidate_id": online.selected_candidate_id,
        "checks": checks,
        "ok": all(checks.values()),
    }


def _audit_source(
    *,
    source: str,
    dataset_dir: Path,
    ensemble: DualSourceOnlineEnsemble,
    references: dict[int, dict[tuple[str, str], dict[str, Any]]],
    atol: float,
    maximum_groups: int | None,
    selector_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    groups = [
        group
        for group in _jsonl(dataset_dir / "groups.jsonl")
        if group["primary_split"] == "validation"
    ]
    if maximum_groups is not None:
        groups = groups[:maximum_groups]
    if not groups:
        raise ValueError(f"No {source} validation groups for parity")
    rows = []
    for group in groups:
        with np.load(dataset_dir / group["array_path"], allow_pickle=False) as payload:
            arrays = {name: np.asarray(payload[name]) for name in payload.files}
        observation = _observation(group, arrays, source=source)
        for variant in ("learned_future", "current_only"):
            if source == "structured":
                candidates = _structured_candidates(arrays)
                scores, _ = ensemble.score_structured_variant(
                    observation,
                    candidates,
                    verifier=variant,
                )
            else:
                pool = _xwam_pool(group)
                candidates = pool.candidates
                scores, _ = ensemble.score_xwam_variant(
                    observation,
                    pool,
                    verifier=variant,
                )
            row = compare_online_scores(
                group_id=str(group["group_id"]),
                scores=scores,
                seeds=ensemble.seeds,
                references=references,
                variant=variant,
                atol=atol,
            )
            if selector_contract is not None:
                row["selector_parity"] = _selector_parity(
                    group_id=str(group["group_id"]),
                    candidates=candidates,
                    scores=scores,
                    seeds=ensemble.seeds,
                    references=references,
                    variant=variant,
                    selector_contract=selector_contract,
                )
                row["ok"] = row["ok"] and row["selector_parity"]["ok"]
            rows.append(row)
    return {
        "source": source,
        "group_count": len(groups),
        "model_seeds": list(ensemble.seeds),
        "variant_count": 2,
        "rows": rows,
        "maximum_absolute_error": max(row["maximum_absolute_error"] for row in rows),
        "maximum_auxiliary_absolute_error": max(
            row["maximum_auxiliary_absolute_error"] for row in rows
        ),
        "selector_parity_required": selector_contract is not None,
        "selector_parity_ok": all(
            row.get("selector_parity", {}).get("ok", selector_contract is None)
            for row in rows
        ),
        "ok": all(row["ok"] for row in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-encoder-dir", type=Path, required=True)
    parser.add_argument("--structured-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--xwam-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--structured-dataset", type=Path, required=True)
    parser.add_argument("--xwam-dataset", type=Path, required=True)
    parser.add_argument("--structured-normalization", type=Path, required=True)
    parser.add_argument("--xwam-normalization", type=Path, required=True)
    parser.add_argument("--xwam-feature-normalization", type=Path, required=True)
    parser.add_argument("--source", choices=("both", "structured", "xwam"), default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--maximum-groups", type=int)
    parser.add_argument("--selector-config", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.atol <= 0.0:
        parser.error("--atol must be positive")
    if args.maximum_groups is not None and args.maximum_groups <= 0:
        parser.error("--maximum-groups must be positive")
    selector_config = None
    selector_contract = None
    selector_config_path = None
    if args.selector_config is not None:
        selector_config_path = args.selector_config.expanduser().resolve()
        selector_config = json.loads(
            selector_config_path.read_text(encoding="utf-8")
        )
        selector_contract = selector_config.get("selector")
        if not isinstance(selector_contract, dict):
            parser.error("--selector-config lacks a selector contract")
    ensemble = DualSourceOnlineEnsemble(
        visual_encoder_dir=args.visual_encoder_dir,
        structured_evaluation_reports=args.structured_reports,
        xwam_evaluation_reports=args.xwam_reports,
        structured_normalization_path=args.structured_normalization,
        xwam_normalization_path=args.xwam_normalization,
        xwam_feature_normalization_path=args.xwam_feature_normalization,
        device=torch.device(args.device),
    )
    requested = (
        ("structured", "xwam") if args.source == "both" else (args.source,)
    )
    source_reports = {
        "structured": args.structured_reports,
        "xwam": args.xwam_reports,
    }
    source_datasets = {
        "structured": args.structured_dataset.expanduser().resolve(),
        "xwam": args.xwam_dataset.expanduser().resolve(),
    }
    audits = {
        source: _audit_source(
            source=source,
            dataset_dir=source_datasets[source],
            ensemble=ensemble,
            references=_reference_by_seed(source_reports[source], source=source),
            atol=args.atol,
            maximum_groups=args.maximum_groups,
            selector_contract=selector_contract,
        )
        for source in requested
    }
    payload = {
        "schema_version": "0.3.1",
        "experiment_id": "Learned-CoWAM-v031-online-offline-parity",
        "atol": args.atol,
        "selector_config": (
            None if selector_config_path is None else str(selector_config_path)
        ),
        "selector_config_sha256": (
            None
            if selector_config_path is None
            else hashlib.sha256(selector_config_path.read_bytes()).hexdigest()
        ),
        "sources": audits,
        "all_model_seeds_checked": all(
            tuple(audit["model_seeds"]) == ensemble.seeds for audit in audits.values()
        ),
        "ok": all(audit["ok"] for audit in audits.values()),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
