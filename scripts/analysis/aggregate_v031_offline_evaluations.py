#!/usr/bin/env python3
"""Aggregate three-seed v0.3.1 offline ablations without pooling identities."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cowam.evaluation.paired_stats import (
    binary_pair_counts,
    exact_mcnemar_p_value,
    paired_risk_difference_interval,
)
from cowam.evaluation.v031_release import verify_v031_heldout_release
from cowam.learned.evaluation import binary_metrics
from cowam.learned.protocol_selection import select_protocol_group
from cowam.learned.training import EVENT_NAMES
from cowam.protocol import load_protocol, protocol_digest

REQUIRED_VARIANTS = {
    "learned_future",
    "current_only",
    "action_only",
    "future_shuffled",
    "no_future",
    "action_shuffled",
    "no_action",
    "left_only",
    "right_only",
}
PRIMARY_EVENTS = ("coordination_failure", "task_success")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _load_reports(
    paths: Sequence[Path],
    *,
    source: str,
    split: str,
    split_protocol: str,
    expected_seeds: set[int],
) -> dict[int, dict[str, Any]]:
    reports: dict[int, dict[str, Any]] = {}
    for configured in paths:
        path = configured.expanduser().resolve()
        report = json.loads(path.read_text(encoding="utf-8"))
        seed = int(report.get("training_seed", -1))
        checks = {
            "schema": report.get("schema_version") == "0.3.1",
            "source": report.get("source") == source,
            "split": report.get("split") == split,
            "split_protocol": report.get("split_protocol") == split_protocol,
            "validation_only_calibration": report.get("calibration", {}).get(
                "fit_split"
            )
            == "validation",
            "heldout_not_used_for_calibration": report.get("calibration", {}).get(
                "heldout_used"
            )
            is False,
            "required_ablations": set(report.get("required_ablations", ()))
            >= REQUIRED_VARIANTS,
            "candidate_records": bool(report.get("prediction_records")),
            "ok": report.get("ok") is True,
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise ValueError(f"Offline report {path} failed checks: {failed}")
        if seed in reports:
            raise ValueError(f"Duplicate {source} model seed: {seed}")
        report["_path"] = str(path)
        reports[seed] = report
    if set(reports) != expected_seeds:
        raise ValueError(
            f"{source} reports must use exactly {sorted(expected_seeds)}, got "
            f"{sorted(reports)}"
        )
    return reports


def _aligned_arrays(
    reports: Mapping[int, Mapping[str, Any]],
    *,
    require_selector_auxiliary: bool = False,
) -> dict[str, Any]:
    seeds = sorted(reports)
    reference_records = reports[seeds[0]]["prediction_records"]
    reference_keys = [
        (str(record["group_id"]), str(record["candidate_id"]))
        for record in reference_records
    ]
    if len(reference_keys) != len(set(reference_keys)):
        raise ValueError("Duplicate group/candidate identity in offline report")
    targets = np.asarray(
        [
            [float(record["targets"][event]) for event in EVENT_NAMES]
            for record in reference_records
        ],
        dtype=np.float64,
    )
    progress = np.asarray(
        [float(record["progress_delta"]) for record in reference_records],
        dtype=np.float64,
    )
    probabilities: dict[str, list[np.ndarray]] = defaultdict(list)
    predicted_progress: dict[str, list[np.ndarray]] = defaultdict(list)
    aleatoric_uncertainty: dict[str, list[np.ndarray]] = defaultdict(list)
    for seed in seeds:
        records = reports[seed]["prediction_records"]
        keys = [
            (str(record["group_id"]), str(record["candidate_id"]))
            for record in records
        ]
        if keys != reference_keys:
            raise ValueError(f"Candidate identity/order mismatch for model seed {seed}")
        candidate_targets = np.asarray(
            [
                [float(record["targets"][event]) for event in EVENT_NAMES]
                for record in records
            ],
            dtype=np.float64,
        )
        candidate_progress = np.asarray(
            [float(record["progress_delta"]) for record in records],
            dtype=np.float64,
        )
        if not np.array_equal(candidate_targets, targets):
            raise ValueError(f"Target mismatch for model seed {seed}")
        if not np.allclose(candidate_progress, progress, atol=0.0, rtol=0.0):
            raise ValueError(f"Progress mismatch for model seed {seed}")
        variants = set(records[0]["probabilities"])
        if variants < REQUIRED_VARIANTS:
            raise ValueError(f"Missing candidate variants for model seed {seed}")
        if require_selector_auxiliary and any(
            set(record.get("predicted_progress", ())) < variants
            or set(record.get("aleatoric_uncertainty", ())) < variants
            for record in records
        ):
            raise ValueError(
                f"Protocol-safe selector auxiliary records are missing for seed {seed}"
            )
        for variant in sorted(variants):
            probabilities[variant].append(
                np.asarray(
                    [
                        [
                            float(record["probabilities"][variant][event])
                            for event in EVENT_NAMES
                        ]
                        for record in records
                    ],
                    dtype=np.float64,
                )
            )
            if require_selector_auxiliary:
                predicted_progress[variant].append(
                    np.asarray(
                        [
                            float(record["predicted_progress"][variant])
                            for record in records
                        ],
                        dtype=np.float64,
                    )
                )
                aleatoric_uncertainty[variant].append(
                    np.asarray(
                        [
                            float(record["aleatoric_uncertainty"][variant])
                            for record in records
                        ],
                        dtype=np.float64,
                    )
                )
    arrays = {
        variant: np.stack(values, axis=0)
        for variant, values in probabilities.items()
    }
    for variant, values in arrays.items():
        if values.shape != (len(seeds), len(reference_records), len(EVENT_NAMES)):
            raise ValueError(f"Malformed probability array for {variant}: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite probabilities for {variant}")
    progress_arrays = {
        variant: np.stack(values, axis=0)
        for variant, values in predicted_progress.items()
    }
    aleatoric_arrays = {
        variant: np.stack(values, axis=0)
        for variant, values in aleatoric_uncertainty.items()
    }
    if require_selector_auxiliary:
        expected_shape = (len(seeds), len(reference_records))
        for name, payload in (
            ("predicted progress", progress_arrays),
            ("aleatoric uncertainty", aleatoric_arrays),
        ):
            if set(payload) != set(arrays):
                raise ValueError(f"Protocol selector {name} variants are incomplete")
            if any(values.shape != expected_shape for values in payload.values()):
                raise ValueError(f"Protocol selector {name} arrays are malformed")
            if any(not np.isfinite(values).all() for values in payload.values()):
                raise ValueError(f"Protocol selector {name} arrays are non-finite")
    return {
        "seeds": seeds,
        "keys": reference_keys,
        "group_ids": [key[0] for key in reference_keys],
        "targets": targets,
        "progress": progress,
        "probabilities": arrays,
        "predicted_progress": progress_arrays,
        "aleatoric_uncertainty": aleatoric_arrays,
    }


def _verify_frozen_heldout_calibration(
    reports_by_source: Mapping[str, Mapping[int, Mapping[str, Any]]],
    release_audit: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_path = Path(str(release_audit.get("manifest", ""))).expanduser().resolve()
    if not manifest_path.is_file():
        raise ValueError("Held-out release audit lacks its frozen manifest")
    manifest_sha256 = _sha256(manifest_path)
    if release_audit.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Held-out release manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = {
        int(row["training_seed"]): row
        for row in manifest.get("rows", ())
    }
    checked = 0
    for source, reports in reports_by_source.items():
        for seed, report in reports.items():
            if seed not in rows:
                raise ValueError(f"Frozen manifest lacks model seed {seed}")
            row = rows[seed]
            calibration = report.get("calibration", {})
            checks = {
                "temperature_source": calibration.get("temperature_source")
                == "frozen_manifest",
                "manifest_path": Path(
                    str(calibration.get("frozen_manifest", ""))
                ).expanduser().resolve()
                == manifest_path,
                "manifest_digest": calibration.get("frozen_manifest_sha256")
                == manifest_sha256,
                "checkpoint_path": Path(str(report.get("checkpoint", "")))
                .expanduser()
                .resolve()
                == Path(str(row.get("checkpoint", ""))).expanduser().resolve(),
                "checkpoint_digest": calibration.get("frozen_checkpoint_sha256")
                == row.get("checkpoint_sha256"),
                "temperatures": calibration.get("temperatures")
                == row.get("temperatures", {}).get(source),
            }
            if not all(checks.values()):
                failed = sorted(name for name, passed in checks.items() if not passed)
                raise ValueError(
                    f"Held-out {source} calibration for seed {seed} is not frozen: "
                    f"{failed}"
                )
            checked += 1
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "source_seed_report_count": checked,
        "all_reports_use_exact_frozen_temperatures": True,
        "ok": True,
    }


def _group_indices(group_ids: Sequence[str]) -> list[tuple[str, np.ndarray]]:
    grouped: dict[str, list[int]] = {}
    for index, group_id in enumerate(group_ids):
        grouped.setdefault(group_id, []).append(index)
    return [
        (group_id, np.asarray(indices, dtype=np.int64))
        for group_id, indices in grouped.items()
    ]


def _selection_rows(
    probabilities: np.ndarray,
    *,
    group_ids: Sequence[str],
    targets: np.ndarray,
    progress: np.ndarray,
    uncertainty: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    coordination_index = EVENT_NAMES.index("coordination_failure")
    success_index = EVENT_NAMES.index("task_success")
    rows = []
    for group_id, indices in _group_indices(group_ids):
        utilities = (
            probabilities[indices, success_index]
            - probabilities[indices, coordination_index]
        )
        local_index = int(np.argmax(utilities))
        selected = int(indices[local_index])
        row = {
            "group_id": group_id,
            "selected_candidate_offset": local_index,
            "coordination_failure": bool(targets[selected, coordination_index] > 0.5),
            "task_success": bool(targets[selected, success_index] > 0.5),
            "progress_delta": float(progress[selected]),
        }
        if uncertainty is not None:
            row["uncertainty"] = float(uncertainty[selected])
        rows.append(row)
    return rows


def _protocol_selection_rows(
    probability_tensor: np.ndarray,
    progress_tensor: np.ndarray,
    aleatoric_tensor: np.ndarray,
    *,
    keys: Sequence[tuple[str, str]],
    group_ids: Sequence[str],
    targets: np.ndarray,
    progress: np.ndarray,
    selector_contract: Mapping[str, Any],
) -> list[dict[str, Any]]:
    coordination_index = EVENT_NAMES.index("coordination_failure")
    success_index = EVENT_NAMES.index("task_success")
    rows = []
    for group_id, indices in _group_indices(group_ids):
        candidate_ids = [keys[int(index)][1] for index in indices]
        decision = select_protocol_group(
            candidate_ids=candidate_ids,
            probability_tensor=probability_tensor[:, indices],
            progress_tensor=progress_tensor[:, indices],
            aleatoric_tensor=aleatoric_tensor[:, indices],
            selector_contract=selector_contract,
        )
        local_index = int(decision["evaluation_candidate_offset"])
        selected = int(indices[local_index])
        selected_id = candidate_ids[local_index]
        row = {
            "group_id": group_id,
            "selected_candidate_offset": decision["selected_candidate_offset"],
            "evaluation_candidate_offset": local_index,
            "coordination_failure": bool(targets[selected, coordination_index] > 0.5),
            "task_success": bool(targets[selected, success_index] > 0.5),
            "progress_delta": float(progress[selected]),
            "uncertainty": float(decision["scores"][selected_id]["uncertainty"]),
            "baseline_preserved": bool(decision["baseline_preserved"]),
            "fallback_used": bool(decision["fallback_used"]),
            "reason": str(decision["reason"]),
            "admissible_candidate_offsets": decision["admissible_candidate_offsets"],
            "utility_by_candidate": decision["utility_by_candidate"],
        }
        rows.append(row)
    return rows


def _policy_rows(
    *, group_ids: Sequence[str], targets: np.ndarray, progress: np.ndarray
) -> list[dict[str, Any]]:
    coordination_index = EVENT_NAMES.index("coordination_failure")
    success_index = EVENT_NAMES.index("task_success")
    rows = []
    for group_id, indices in _group_indices(group_ids):
        selected = int(indices[0])
        rows.append(
            {
                "group_id": group_id,
                "selected_candidate_offset": 0,
                "coordination_failure": bool(
                    targets[selected, coordination_index] > 0.5
                ),
                "task_success": bool(targets[selected, success_index] > 0.5),
                "progress_delta": float(progress[selected]),
            }
        )
    return rows


def _summarize_selection(
    rows: Sequence[Mapping[str, Any]],
    *,
    policy_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if [row["group_id"] for row in rows] != [
        row["group_id"] for row in policy_rows
    ]:
        raise ValueError("Selection rows are not aligned with policy rows")
    count = len(rows)
    return {
        "group_count": count,
        "coordination_failure_rate": _mean(
            [float(row["coordination_failure"]) for row in rows]
        ),
        "task_success_rate": _mean([float(row["task_success"]) for row in rows]),
        "mean_progress_delta": _mean([float(row["progress_delta"]) for row in rows]),
        "rescue_count": sum(
            bool(policy["coordination_failure"])
            and not bool(method["coordination_failure"])
            for policy, method in zip(policy_rows, rows, strict=True)
        ),
        "harm_count": sum(
            not bool(policy["coordination_failure"])
            and bool(method["coordination_failure"])
            for policy, method in zip(policy_rows, rows, strict=True)
        ),
        "intervention_count": sum(
            int(row.get("evaluation_candidate_offset", row["selected_candidate_offset"]))
            != 0
            for row in rows
        ),
        "fallback_count": sum(bool(row.get("fallback_used", False)) for row in rows),
        "baseline_preservation_count": sum(
            bool(row.get("baseline_preserved", False)) for row in rows
        ),
    }


def _event_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    return {
        event: binary_metrics(
            targets[:, EVENT_NAMES.index(event)],
            probabilities[:, EVENT_NAMES.index(event)],
        )
        for event in PRIMARY_EVENTS
    }


def _paired_future_necessity(
    current_rows: Sequence[Mapping[str, Any]],
    learned_rows: Sequence[Mapping[str, Any]],
    *,
    current_metrics: Mapping[str, Any],
    learned_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    if [row["group_id"] for row in current_rows] != [
        row["group_id"] for row in learned_rows
    ]:
        raise ValueError("Future-necessity rows are not paired")
    current_success = [bool(row["task_success"]) for row in current_rows]
    learned_success = [bool(row["task_success"]) for row in learned_rows]
    pair_counts = binary_pair_counts(current_success, learned_success)
    harm_count = sum(
        baseline and not method
        for baseline, method in zip(current_success, learned_success, strict=True)
    )
    group_count = len(current_rows)
    candidate_deltas = {
        metric: (
            None
            if learned_metrics["coordination_failure"][metric] is None
            or current_metrics["coordination_failure"][metric] is None
            else float(
                learned_metrics["coordination_failure"][metric]
                - current_metrics["coordination_failure"][metric]
            )
        )
        for metric in ("auprc", "auroc")
    }
    candidate_deltas.update(
        {
            metric: float(
                current_metrics["coordination_failure"][metric]
                - learned_metrics["coordination_failure"][metric]
            )
            for metric in ("brier", "ece")
        }
    )
    success_delta = _mean([float(value) for value in learned_success]) - _mean(
        [float(value) for value in current_success]
    )
    progress_delta = _mean(
        [float(row["progress_delta"]) for row in learned_rows]
    ) - _mean([float(row["progress_delta"]) for row in current_rows])
    coordination_delta = _mean(
        [float(row["coordination_failure"]) for row in current_rows]
    ) - _mean([float(row["coordination_failure"]) for row in learned_rows])
    strict_signal = any(
        value is not None and value > 0.0
        for value in (*candidate_deltas.values(), success_delta, progress_delta)
    )
    noninferior_selection = success_delta >= 0.0 and coordination_delta >= 0.0
    harm_rate = harm_count / group_count
    return {
        "comparison": "current_only__vs__learned_future",
        "paired_success": {
            "counts": pair_counts.to_dict(),
            "exact_mcnemar_p_value": exact_mcnemar_p_value(pair_counts),
            "interval": paired_risk_difference_interval(
                current_success, learned_success
            ),
        },
        "selection_task_success_delta": success_delta,
        "selection_progress_delta": progress_delta,
        "selection_coordination_validity_delta": coordination_delta,
        "candidate_coordination_metric_gains": candidate_deltas,
        "success_harm_count": harm_count,
        "success_harm_rate": harm_rate,
        "strict_future_signal": strict_signal,
        "noninferior_selection": noninferior_selection,
        "within_two_percent_harm_ceiling": harm_rate <= 0.02,
        "passed": bool(
            strict_signal and noninferior_selection and harm_rate <= 0.02
        ),
    }


def _source_aggregate(
    reports: Mapping[int, Mapping[str, Any]],
    *,
    max_uncertainty: float,
    selector_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    aligned = _aligned_arrays(
        reports, require_selector_auxiliary=selector_contract is not None
    )
    policy_rows = _policy_rows(
        group_ids=aligned["group_ids"],
        targets=aligned["targets"],
        progress=aligned["progress"],
    )
    variants: dict[str, Any] = {}
    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    for variant, model_probabilities in aligned["probabilities"].items():
        ensemble = model_probabilities.mean(axis=0)
        if selector_contract is None:
            ensemble_rows = _selection_rows(
                ensemble,
                group_ids=aligned["group_ids"],
                targets=aligned["targets"],
                progress=aligned["progress"],
            )
        else:
            ensemble_rows = _protocol_selection_rows(
                model_probabilities,
                aligned["predicted_progress"][variant],
                aligned["aleatoric_uncertainty"][variant],
                keys=aligned["keys"],
                group_ids=aligned["group_ids"],
                targets=aligned["targets"],
                progress=aligned["progress"],
                selector_contract=selector_contract,
            )
        rows_by_variant[variant] = ensemble_rows
        individuals = []
        for seed_index, seed in enumerate(aligned["seeds"]):
            probabilities = model_probabilities[seed_index]
            individuals.append(
                {
                    "training_seed": seed,
                    "events": _event_metrics(aligned["targets"], probabilities),
                    "selection": _summarize_selection(
                        _selection_rows(
                            probabilities,
                            group_ids=aligned["group_ids"],
                            targets=aligned["targets"],
                            progress=aligned["progress"],
                        ),
                        policy_rows=policy_rows,
                    ),
                }
            )
        variants[variant] = {
            "ensemble_events": _event_metrics(aligned["targets"], ensemble),
            "ensemble_selection": _summarize_selection(
                ensemble_rows, policy_rows=policy_rows
            ),
            "ensemble_selection_rows": (
                ensemble_rows if selector_contract is not None else None
            ),
            "individual_models": individuals,
        }

    learned_probabilities = aligned["probabilities"]["learned_future"]
    learned_ensemble = learned_probabilities.mean(axis=0)
    event_index = EVENT_NAMES.index("coordination_failure")
    individual_brier = [
        binary_metrics(aligned["targets"][:, event_index], values[:, event_index])[
            "brier"
        ]
        for values in learned_probabilities
    ]
    individual_ece = [
        binary_metrics(aligned["targets"][:, event_index], values[:, event_index])[
            "ece"
        ]
        for values in learned_probabilities
    ]
    ensemble_metrics = variants["learned_future"]["ensemble_events"][
        "coordination_failure"
    ]
    uncertainty = learned_probabilities[:, :, [event_index, -1]].std(axis=0).mean(
        axis=1
    )
    if selector_contract is None:
        uncertainty_rows = _selection_rows(
            learned_ensemble,
            group_ids=aligned["group_ids"],
            targets=aligned["targets"],
            progress=aligned["progress"],
            uncertainty=uncertainty,
        )
    else:
        uncertainty_rows = rows_by_variant["learned_future"]
    accepted = [
        row for row in uncertainty_rows if float(row["uncertainty"]) <= max_uncertainty
    ]
    selective_coordination_failure_rate = (
        _mean([float(row["coordination_failure"]) for row in accepted])
        if accepted
        else None
    )
    all_coordination_failure_rate = _mean(
        [float(row["coordination_failure"]) for row in uncertainty_rows]
    )
    brier_gain = _mean(individual_brier) - float(ensemble_metrics["brier"])
    ece_gain = _mean(individual_ece) - float(ensemble_metrics["ece"])
    selective_gain = (
        None
        if selective_coordination_failure_rate is None
        else all_coordination_failure_rate - selective_coordination_failure_rate
    )
    uncertainty_useful = bool(
        brier_gain >= 0.0
        and ece_gain >= 0.0
        and (
            brier_gain > 0.0
            or ece_gain > 0.0
            or (selective_gain is not None and selective_gain > 0.0)
        )
    )
    future_necessity = _paired_future_necessity(
        rows_by_variant["current_only"],
        rows_by_variant["learned_future"],
        current_metrics=variants["current_only"]["ensemble_events"],
        learned_metrics=variants["learned_future"]["ensemble_events"],
    )
    return {
        "model_seeds": aligned["seeds"],
        "candidate_count": len(aligned["keys"]),
        "group_count": len(policy_rows),
        "selector_mode": (
            "legacy_direct_argmax"
            if selector_contract is None
            else "protocol_safe_ensemble"
        ),
        "policy_top1": _summarize_selection(policy_rows, policy_rows=policy_rows),
        "variants": variants,
        "future_necessity": future_necessity,
        "three_model_uncertainty": {
            "coordination_brier_gain_vs_mean_single_model": brier_gain,
            "coordination_ece_gain_vs_mean_single_model": ece_gain,
            "mean_epistemic_uncertainty": float(uncertainty.mean()),
            "max_uncertainty_threshold": max_uncertainty,
            "accepted_group_count": len(accepted),
            "coverage": len(accepted) / len(uncertainty_rows),
            "all_coordination_failure_rate": all_coordination_failure_rate,
            "accepted_coordination_failure_rate": selective_coordination_failure_rate,
            "selective_coordination_validity_gain": selective_gain,
            "passed": uncertainty_useful,
        },
    }


def aggregate_v031_offline_evaluations(
    *,
    structured_reports: Sequence[Path],
    xwam_reports: Sequence[Path],
    protocol_path: Path,
    split: str,
    split_protocol: str,
    heldout_release_audit: Mapping[str, Any] | None = None,
    selector_config_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate calibrated candidate records across the frozen model seeds."""
    protocol_path = protocol_path.expanduser().resolve()
    protocol = load_protocol(protocol_path)
    selector_config = None
    selector_contract = None
    if selector_config_path is not None:
        selector_config_path = selector_config_path.expanduser().resolve()
        selector_config = json.loads(selector_config_path.read_text(encoding="utf-8"))
        if selector_config.get("protocol_config_sha256") != protocol_digest(
            protocol_path
        ):
            raise ValueError("Protocol-safe selector config is bound to another protocol")
        selector_contract = selector_config.get("selector")
        if not isinstance(selector_contract, dict):
            raise ValueError("Protocol-safe selector config lacks its selector contract")
    expected_seeds = {int(seed) for seed in protocol["verifier"]["model_seeds"]}
    if split == "test":
        if split_protocol != "task_ood":
            raise ValueError("Held-out reports must use task_ood split protocol")
        if heldout_release_audit is None or heldout_release_audit.get("ok") is not True:
            raise ValueError("Held-out aggregation requires a passing release audit")
    structured = _load_reports(
        structured_reports,
        source="structured",
        split=split,
        split_protocol=split_protocol,
        expected_seeds=expected_seeds,
    )
    xwam = _load_reports(
        xwam_reports,
        source="xwam",
        split=split,
        split_protocol=split_protocol,
        expected_seeds=expected_seeds,
    )
    frozen_calibration_audit = None
    if split == "test":
        frozen_calibration_audit = _verify_frozen_heldout_calibration(
            {"structured": structured, "xwam": xwam},
            heldout_release_audit or {},
        )
    max_uncertainty = float(protocol["selector"]["max_uncertainty"])
    sources = {
        "structured": _source_aggregate(
            structured,
            max_uncertainty=max_uncertainty,
            selector_contract=selector_contract,
        ),
        "xwam": _source_aggregate(
            xwam,
            max_uncertainty=max_uncertainty,
            selector_contract=selector_contract,
        ),
    }
    source_rows = {
        source: {
            "coordination_auprc": payload["variants"]["learned_future"][
                "ensemble_events"
            ]["coordination_failure"]["auprc"],
            "coordination_brier": payload["variants"]["learned_future"][
                "ensemble_events"
            ]["coordination_failure"]["brier"],
            **payload["variants"]["learned_future"]["ensemble_selection"],
        }
        for source, payload in sources.items()
    }
    heldout = split == "test"
    source_gates = {
        source: {
            "future_necessity": payload["future_necessity"]["passed"],
            "three_model_uncertainty": payload["three_model_uncertainty"]["passed"],
        }
        for source, payload in sources.items()
    }
    formal_gate_passed = bool(
        heldout
        and all(
            gate
            for source_gate in source_gates.values()
            for gate in source_gate.values()
        )
    )
    return {
        "schema_version": "0.3.1",
        "experiment_id": "Learned-CoWAM-v031-three-seed-offline-aggregate",
        "protocol_config": str(protocol_path),
        "protocol_sha256": protocol_digest(protocol_path),
        "selector_mode": (
            "legacy_direct_argmax"
            if selector_config_path is None
            else "protocol_safe_ensemble"
        ),
        "selector_config": (
            None if selector_config_path is None else str(selector_config_path)
        ),
        "selector_config_sha256": (
            None if selector_config_path is None else _sha256(selector_config_path)
        ),
        "split": split,
        "split_protocol": split_protocol,
        "heldout_release_audit": dict(heldout_release_audit or {}),
        "frozen_calibration_audit": frozen_calibration_audit,
        "sources": sources,
        "future_source_ablation": {
            "comparison": "structured_future__vs__xwam_rgbd_future",
            "paired": False,
            "claim_eligibility": "descriptive_only_distinct_candidate_pools",
            "source_metrics": source_rows,
        },
        "ablation_coverage": {
            "persisted_pool": sorted(REQUIRED_VARIANTS),
            "future_source": "complete_descriptive_unpaired",
            "one_model_vs_three_model_uncertainty": "complete",
            "static_geometry": "delegated_to_matched_online_preflight",
            "candidate_source": "delegated_to_matched_online_preflight",
        },
        "evidence_gate": {
            "status": "evaluated_heldout" if heldout else "calibration_only",
            "source_checks": source_gates,
            "passed": formal_gate_passed,
        },
        "ok": True,
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Learned-CoWAM v0.3.1 Offline Aggregate",
        "",
        f"- Split: `{payload['split']}` / `{payload['split_protocol']}`",
        f"- Evidence gate: `{payload['evidence_gate']['status']}`; "
        f"pass = **{str(payload['evidence_gate']['passed']).lower()}**",
        "",
        "| Source | Groups | Future necessity | 3-model uncertainty | "
        "Learned success | Learned coord. failure |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for source, result in payload["sources"].items():
        selection = result["variants"]["learned_future"]["ensemble_selection"]
        lines.append(
            f"| {source} | {result['group_count']} | "
            f"{result['future_necessity']['passed']} | "
            f"{result['three_model_uncertainty']['passed']} | "
            f"{selection['task_success_rate']:.3f} | "
            f"{selection['coordination_failure_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The structured/RGB-D future-source comparison is descriptive because "
            "the persisted candidate pools are distinct. Static-geometry and "
            "candidate-source ablations are completed in the matched online preflight.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structured-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--xwam-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path)
    parser.add_argument("--calibration-freeze-manifest", type=Path)
    parser.add_argument("--selector-config", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument(
        "--split-protocol", choices=("primary", "task_ood"), required=True
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    release_audit = None
    if args.split == "test":
        if args.collection_config is None or args.calibration_freeze_manifest is None:
            parser.error(
                "test split requires --collection-config and "
                "--calibration-freeze-manifest"
            )
        release_audit = verify_v031_heldout_release(
            manifest_path=args.calibration_freeze_manifest,
            protocol_path=args.protocol_config,
            collection_path=args.collection_config,
        )
    payload = aggregate_v031_offline_evaluations(
        structured_reports=args.structured_reports,
        xwam_reports=args.xwam_reports,
        protocol_path=args.protocol_config,
        split=args.split,
        split_protocol=args.split_protocol,
        heldout_release_audit=release_audit,
        selector_config_path=args.selector_config,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["ok"]:
        return 1
    if args.split == "test" and not payload["evidence_gate"]["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
