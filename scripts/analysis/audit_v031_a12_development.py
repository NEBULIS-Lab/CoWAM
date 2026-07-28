#!/usr/bin/env python3
"""Audit A12 inference-mask training before releasing v0.3.1 heldout tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.analysis.aggregate_v031_offline_evaluations import REQUIRED_VARIANTS
from scripts.analysis.materialize_v031_a8_fusion_bundle import (
    BASELINE_PREFIXES,
    _baseline_output_identity,
    _load_model,
    _matches_prefix,
)

SOURCES = ("structured", "xwam")
IMPLEMENTATION_PATHS = (
    Path("cowam/learned/dual_source.py"),
    Path("cowam/learned/dual_source_training.py"),
    Path("cowam/learned/dual_source_evaluation.py"),
    Path("cowam/learned/dual_source_runtime.py"),
)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != "0.3.1":
        raise ValueError(f"Invalid v0.3.1 checkpoint: {path}")
    return payload


def _validate_config(config: dict[str, Any]) -> dict[str, Any]:
    recorded = {}
    for name in (
        "authority",
        "protocol_config",
        "selector_config",
        "a8_complete_config",
        "data_preparation_summary",
    ):
        path = Path(str(config[name])).expanduser().resolve()
        digest = _sha256(path)
        if digest != config[f"{name}_sha256"]:
            raise ValueError(f"A12 {name} digest drifted")
        recorded[name] = str(path)
        recorded[f"{name}_sha256"] = digest
    selector = _load_json(Path(recorded["selector_config"]))
    checks = {
        "experiment": config.get("experiment_id")
        == "Learned-CoWAM-v0.3.1-A12-inference-available-mask",
        "frozen_before_implementation": config.get(
            "frozen_before_corrected_implementation_tests"
        )
        is True,
        "frozen_before_training": config.get("frozen_before_corrected_training_outcomes")
        is True,
        "heldout_sealed": config.get("heldout_accessed") is False,
        "mask_prediction": config.get("mask_contract", {}).get(
            "structured_learned_future"
        )
        == "action_mask",
        "mask_uncertainty": config.get("mask_contract", {}).get(
            "structured_predicted_future_uncertainty"
        )
        == "action_mask",
        "mask_supervision": config.get("mask_contract", {}).get(
            "structured_world_supervision"
        )
        == "future_mask",
        "selector_unchanged": config.get("selector") == selector.get("selector"),
    }
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"A12 config contract failed: {failed}")
    recorded["checks"] = checks
    return recorded


def _dataset_audit(config: dict[str, Any]) -> dict[str, Any]:
    summary_path = Path(str(config["data_preparation_summary"])).expanduser().resolve()
    summary = _load_json(summary_path)
    dataset_root = Path(config["output_contract"]["dataset_root"]).expanduser().resolve()
    names = {
        "structured_dataset": dataset_root / "structured" / "manifest.json",
        "xwam_dataset": dataset_root / "xwam" / "manifest.json",
        "structured_features": dataset_root / "features_structured" / "manifest.json",
        "xwam_features": dataset_root / "features_xwam" / "manifest.json",
    }
    manifest_sha256 = {}
    for name, path in names.items():
        expected = summary.get("artifacts", {}).get(name, {})
        if Path(str(expected.get("manifest", ""))).expanduser().resolve() != path:
            raise ValueError(f"A12 data summary path mismatch: {name}")
        digest = _sha256(path)
        if digest != expected.get("manifest_sha256"):
            raise ValueError(f"A12 data manifest digest mismatch: {name}")
        manifest_sha256[name] = digest

    structured_root = dataset_root / "structured"
    groups = [
        json.loads(line)
        for line in (structured_root / "groups.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    inventory = {
        split: {"group_count": 0, "mask_mismatch_group_count": 0, "candidate_count": 0}
        for split in ("train", "validation", "test")
    }
    for group in groups:
        split = str(group["primary_split"])
        with np.load(structured_root / group["array_path"], allow_pickle=False) as payload:
            action_mask = np.asarray(payload["action_mask"], dtype=bool)
            future_mask = np.asarray(payload["future_mask"], dtype=bool)
        mismatch = np.any(action_mask != future_mask, axis=1)
        inventory[split]["group_count"] += 1
        inventory[split]["mask_mismatch_group_count"] += int(mismatch.any())
        inventory[split]["candidate_count"] += int(action_mask.shape[0])
    checks = {
        "summary_ok": summary.get("ok") is True,
        "heldout_excluded": summary.get("heldout_included") is False,
        "no_test_groups": inventory["test"]["group_count"] == 0,
        "mismatch_reproduced_in_train": inventory["train"][
            "mask_mismatch_group_count"
        ]
        == 6,
        "mismatch_reproduced_in_validation": inventory["validation"][
            "mask_mismatch_group_count"
        ]
        == 2,
    }
    return {
        "manifest_sha256": manifest_sha256,
        "structured_mask_inventory": inventory,
        "checks": checks,
        "ok": all(checks.values()),
    }


def _report_checks(
    report: dict[str, Any], *, source: str, seed: int, checkpoint: Path
) -> dict[str, bool]:
    records = report.get("prediction_records", ())
    return {
        "schema": report.get("schema_version") == "0.3.1",
        "source": report.get("source") == source,
        "seed": int(report.get("training_seed", -1)) == seed,
        "validation": report.get("split") == "validation",
        "primary": report.get("split_protocol") == "primary",
        "checkpoint": Path(str(report.get("checkpoint", ""))).expanduser().resolve()
        == checkpoint,
        "heldout_free": report.get("calibration", {}).get("heldout_used") is False,
        "ablations": set(report.get("required_ablations", ())) >= REQUIRED_VARIANTS,
        "selector_auxiliary": bool(records)
        and all(
            set(record.get("predicted_progress", ())) >= REQUIRED_VARIANTS
            and set(record.get("aleatoric_uncertainty", ())) >= REQUIRED_VARIANTS
            for record in records
        ),
        "report_ok": report.get("ok") is True,
    }


def _seed_audits(
    config: dict[str, Any], dataset: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_root = Path(config["output_contract"]["model_root"]).expanduser().resolve()
    a8_config = _load_json(Path(config["a8_complete_config"]))
    a8_root = Path(a8_config["output_contract"]["model_root"]).expanduser().resolve()
    baselines = {int(row["seed"]): row for row in config["frozen_baselines"]}
    expected_implementation = {
        str(path): _sha256(path.resolve()) for path in IMPLEMENTATION_PATHS
    }
    audits = {}
    artifacts = {}
    for seed in (int(value) for value in config["training_seeds"]):
        baseline_row = baselines[seed]
        baseline_path = Path(baseline_row["checkpoint"]).expanduser().resolve()
        future_path = model_root / "future" / f"seed-{seed}" / "learned_cowam_dual_source.pt"
        a8_future_path = a8_root / "future" / f"seed-{seed}" / "learned_cowam_dual_source.pt"
        history_path = future_path.parent / "training_history.json"
        summary_path = future_path.parent / "seed_summary.json"
        baseline = _load_checkpoint(baseline_path)
        future = _load_checkpoint(future_path)
        history = json.loads(history_path.read_text(encoding="utf-8"))
        summary = _load_json(summary_path)
        anchor = future.get("frozen_baseline_anchor") or {}
        data = future.get("data_contract", {})
        baseline_state = baseline["state_dicts"]["dual_source_verifier"]
        future_state = future["state_dicts"]["dual_source_verifier"]
        baseline_names = [
            name for name in future_state if _matches_prefix(name, BASELINE_PREFIXES)
        ]
        baseline_model = _load_model(baseline)
        future_model = _load_model(future)
        verifier = future["verifier_config"]
        training = future["training_config"]
        checks = {
            "baseline_digest": _sha256(baseline_path) == baseline_row["sha256"],
            "baseline_seed": int(baseline["training_config"]["seed"]) == seed,
            "future_seed": int(training["seed"]) == seed,
            "future_trained_from_scratch": _sha256(future_path)
            != _sha256(a8_future_path),
            "heldout_free": baseline.get("data_contract", {}).get("heldout_used")
            is False
            and data.get("heldout_used") is False,
            "mask_contract": data.get("structured_prediction_mask") == "action_mask"
            and data.get("structured_target_mask") == "future_mask",
            "future_contract": float(verifier["future_action_residual_weight"]) == 0.0
            and verifier["independent_baseline_action_adapters"] is True
            and verifier["method_current_residual_fusion"] is True
            and verifier["zero_initialize_future_correction_output"] is False,
            "fusion_contract": float(verifier["structured_current_fusion_weight"])
            == 0.0
            and float(verifier["structured_future_fusion_weight"]) == 1.0
            and float(verifier["xwam_current_fusion_weight"]) == 1.0
            and float(verifier["xwam_future_fusion_weight"]) == 4.0,
            "training_contract": int(training["epochs"]) == 120
            and int(training["patience"]) == 25
            and float(training["current_baseline_weight"]) == 0.0
            and float(training["action_baseline_weight"]) == 0.0
            and float(training["future_contrastive_weight"]) == 0.0
            and float(training["structured_oracle_aux_weight"]) == 0.25,
            "anchor_path": Path(str(anchor.get("checkpoint", ""))).expanduser().resolve()
            == baseline_path,
            "anchor_digest": anchor.get("checkpoint_sha256") == _sha256(baseline_path),
            "anchor_record": anchor.get("exact_tensor_identity") is True
            and anchor.get("post_training_exact_tensor_identity") is True,
            "baseline_tensor_identity": bool(baseline_names)
            and all(
                name in baseline_state
                and torch.equal(future_state[name], baseline_state[name])
                for name in baseline_names
            ),
            "baseline_logit_identity": _baseline_output_identity(
                baseline_model, future_model
            ),
            "initial_not_selectable": bool(history)
            and int(history[0].get("epoch", 0)) == -1
            and history[0].get("stage") == "initial_frozen_baseline_anchor"
            and history[0].get("selection_eligible") is False
            and int(future.get("best_epoch", -1)) >= 0,
            "structured_dataset_digest": data.get(
                "structured_dataset_manifest_sha256"
            )
            == dataset["manifest_sha256"]["structured_dataset"],
            "xwam_dataset_digest": data.get("xwam_dataset_manifest_sha256")
            == dataset["manifest_sha256"]["xwam_dataset"],
            "structured_feature_digest": data.get(
                "structured_feature_manifest_sha256"
            )
            == dataset["manifest_sha256"]["structured_features"],
            "xwam_feature_digest": data.get("xwam_feature_manifest_sha256")
            == dataset["manifest_sha256"]["xwam_features"],
            "summary_config": summary.get("config_sha256") == _sha256(Path(config["_path"])),
            "summary_mask": summary.get("structured_prediction_mask") == "action_mask",
            "summary_implementation": summary.get("implementation_sha256")
            == expected_implementation,
        }
        for source in SOURCES:
            report_path = future_path.parent / f"{source}_validation_calibration.json"
            checks[f"{source}_report"] = all(
                _report_checks(
                    _load_json(report_path),
                    source=source,
                    seed=seed,
                    checkpoint=future_path,
                ).values()
            )
        audits[str(seed)] = checks
        artifacts[str(seed)] = {
            "baseline_checkpoint_sha256": _sha256(baseline_path),
            "future_checkpoint_sha256": _sha256(future_path),
            "training_history_sha256": _sha256(history_path),
            "seed_summary_sha256": _sha256(summary_path),
            "structured_report_sha256": _sha256(
                future_path.parent / "structured_validation_calibration.json"
            ),
            "xwam_report_sha256": _sha256(
                future_path.parent / "xwam_validation_calibration.json"
            ),
        }
    return audits, {
        "implementation_sha256": expected_implementation,
        "seeds": artifacts,
    }


def _individual_auprc(
    variants: dict[str, Any], variant: str
) -> dict[int, float]:
    return {
        int(row["training_seed"]): float(
            row["events"]["coordination_failure"]["auprc"]
        )
        for row in variants[variant]["individual_models"]
    }


def scientific_summary(
    aggregate: dict[str, Any], gate: dict[str, Any]
) -> dict[str, Any]:
    sources = {}
    total_nonfallback_interventions = 0
    for source in SOURCES:
        result = aggregate["sources"][source]
        variants = result["variants"]
        learned = _individual_auprc(variants, "learned_future")
        current = _individual_auprc(variants, "current_only")
        no_future = _individual_auprc(variants, "no_future")
        shuffled = _individual_auprc(variants, "future_shuffled")
        seeds = sorted(learned)
        learned_current = [learned[seed] - current[seed] for seed in seeds]
        learned_no_future = [learned[seed] - no_future[seed] for seed in seeds]
        learned_shuffled = [learned[seed] - shuffled[seed] for seed in seeds]
        selection = variants["learned_future"]["ensemble_selection"]
        policy = result["policy_top1"]
        selection_rows = variants["learned_future"]["ensemble_selection_rows"]
        nonfallback = sum(
            int(row["evaluation_candidate_offset"]) != 0
            and not bool(row["fallback_used"])
            for row in selection_rows
        )
        total_nonfallback_interventions += nonfallback
        checks = {
            "positive_mean_learned_minus_current": float(np.mean(learned_current))
            > float(gate["minimum_mean_learned_minus_current_auprc_exclusive"]),
            "positive_mean_learned_minus_no_future": float(np.mean(learned_no_future))
            > float(gate["minimum_mean_learned_minus_no_future_auprc_exclusive"]),
            "zero_coordination_harm": int(selection["harm_count"])
            <= int(gate["maximum_coordination_harm_count_each_source"]),
            "task_success_noninferior": float(selection["task_success_rate"])
            - float(policy["task_success_rate"])
            >= float(gate["minimum_task_success_delta_each_source"]),
            "progress_noninferior": float(selection["mean_progress_delta"])
            - float(policy["mean_progress_delta"])
            >= float(gate["minimum_mean_progress_delta_each_source"]),
        }
        sources[source] = {
            "model_seeds": seeds,
            "learned_minus_current_auprc": learned_current,
            "mean_learned_minus_current_auprc": float(np.mean(learned_current)),
            "learned_minus_no_future_auprc": learned_no_future,
            "mean_learned_minus_no_future_auprc": float(np.mean(learned_no_future)),
            "learned_minus_future_shuffled_auprc_reported": learned_shuffled,
            "mean_learned_minus_future_shuffled_auprc_reported": float(
                np.mean(learned_shuffled)
            ),
            "selector": selection,
            "policy_top1": policy,
            "task_success_delta": float(selection["task_success_rate"])
            - float(policy["task_success_rate"]),
            "mean_progress_delta": float(selection["mean_progress_delta"])
            - float(policy["mean_progress_delta"]),
            "nonfallback_intervention_count": nonfallback,
            "three_model_uncertainty_reported": result["three_model_uncertainty"],
            "checks": checks,
            "passed": all(checks.values()),
        }
    intervention_passed = total_nonfallback_interventions >= int(
        gate["minimum_total_non_fallback_interventions"]
    )
    return {
        "sources": sources,
        "total_nonfallback_interventions": total_nonfallback_interventions,
        "intervention_gate_passed": intervention_passed,
        "passed": intervention_passed
        and all(result["passed"] for result in sources.values()),
    }


def audit_a12_development(
    *, config_path: Path, aggregate_path: Path, parity_path: Path
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    aggregate_path = aggregate_path.expanduser().resolve()
    parity_path = parity_path.expanduser().resolve()
    config = _load_json(config_path)
    config["_path"] = str(config_path)
    config_audit = _validate_config(config)
    dataset = _dataset_audit(config)
    seed_checks, artifacts = _seed_audits(config, dataset)
    aggregate = _load_json(aggregate_path)
    parity = _load_json(parity_path)
    expected_seeds = sorted(int(value) for value in config["training_seeds"])
    aggregate_checks = {
        "schema": aggregate.get("schema_version") == "0.3.1",
        "validation": aggregate.get("split") == "validation",
        "primary": aggregate.get("split_protocol") == "primary",
        "selector_mode": aggregate.get("selector_mode") == "protocol_safe_ensemble",
        "selector_digest": aggregate.get("selector_config_sha256")
        == config["selector_config_sha256"],
        "sources": set(aggregate.get("sources", {})) == set(SOURCES),
        "seeds": all(
            result.get("model_seeds") == expected_seeds
            for result in aggregate.get("sources", {}).values()
        ),
        "aggregate_ok": aggregate.get("ok") is True,
    }
    maximum_error = float(config["development_gate"]["maximum_online_offline_absolute_error"])
    parity_checks = {
        "schema": parity.get("schema_version") == "0.3.1",
        "selector_digest": parity.get("selector_config_sha256")
        == config["selector_config_sha256"],
        "all_seeds": parity.get("all_model_seeds_checked") is True,
        "sources": set(parity.get("sources", {})) == set(SOURCES),
        "probability_error": all(
            float(result.get("maximum_absolute_error", float("inf"))) <= maximum_error
            for result in parity.get("sources", {}).values()
        ),
        "auxiliary_error": all(
            float(result.get("maximum_auxiliary_absolute_error", float("inf")))
            <= maximum_error
            for result in parity.get("sources", {}).values()
        ),
        "selector_parity": all(
            result.get("selector_parity_required") is True
            and result.get("selector_parity_ok") is True
            for result in parity.get("sources", {}).values()
        ),
        "auxiliary_compared": all(
            all(int(row.get("auxiliary_comparison_count", 0)) > 0 for row in result["rows"])
            for result in parity.get("sources", {}).values()
        ),
        "parity_ok": parity.get("ok") is True,
    }
    scientific = scientific_summary(aggregate, config["development_gate"])
    engineering_passed = bool(
        dataset["ok"]
        and all(aggregate_checks.values())
        and all(parity_checks.values())
        and all(all(checks.values()) for checks in seed_checks.values())
    )
    passed = engineering_passed and scientific["passed"]
    return {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-v0.3.1-A12-development-audit-v0.1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "config_audit": config_audit,
        "heldout_accessed": False,
        "claim_eligible": False,
        "dataset_audit": dataset,
        "seed_checks": seed_checks,
        "artifact_sha256": artifacts,
        "aggregate": str(aggregate_path),
        "aggregate_sha256": _sha256(aggregate_path),
        "aggregate_checks": aggregate_checks,
        "parity": str(parity_path),
        "parity_sha256": _sha256(parity_path),
        "parity_checks": parity_checks,
        "scientific": scientific,
        "engineering_passed": engineering_passed,
        "development_gate_passed": passed,
        "heldout_release_allowed": passed,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A12 development audit: {output}")
    payload = audit_a12_development(
        config_path=args.config,
        aggregate_path=args.aggregate,
        parity_path=args.parity,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["heldout_release_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
