#!/usr/bin/env python3
"""Audit complete-development A8 training before heldout release."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from scripts.analysis.materialize_v031_a8_fusion_bundle import (
    BASELINE_PREFIXES,
    _baseline_output_identity,
    _load_model,
    _matches_prefix,
)

SOURCES = ("structured", "xwam")


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != "0.3.1":
        raise ValueError(f"Invalid v0.3.1 checkpoint: {path}")
    return payload


def _report_metrics(report: dict[str, Any]) -> dict[str, float | int]:
    calibrated = report["calibrated"]
    candidates = calibrated["candidate_metrics"]
    event = "coordination_failure"

    def auprc(branch: str) -> float:
        return float(candidates[branch]["events"][event]["auprc"])

    learned = auprc("learned_future")
    current = auprc("current_only")
    return {
        "learned_auprc": learned,
        "current_action_auprc": current,
        "learned_minus_current_auprc": learned - current,
        "future_shuffle_drop": learned - auprc("future_shuffled"),
        "no_future_drop": learned - auprc("no_future"),
        "selector_harm_count": int(calibrated["selection_metrics"]["learned_future"]["harm_count"]),
    }


def _validate_config(config_path: Path, config: dict[str, Any]) -> None:
    for name in (
        "authority",
        "protocol_config",
        "collection_config",
        "coordination_config",
        "a8_partial_config",
        "a8_partial_audit",
    ):
        path = Path(str(config[name])).expanduser().resolve()
        if _sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"A8 complete-data {name} digest drifted")
    valid_freeze = config.get("frozen_before_complete_collection_outcomes") is True or (
        config.get("training_contract_changed_from_v0.1") is False
        and config.get("frozen_before_corrected_a9_formal_outcome") is True
        and config.get("frozen_before_complete_dataset_materialization") is True
    ) or (
        config.get("training_contract_changed_from_v0.2") is False
        and config.get("frozen_before_corrected_a10_formal_outcome") is True
        and config.get("frozen_before_complete_dataset_materialization") is True
    )
    if not valid_freeze:
        raise ValueError("Complete-data contract lacks a valid pre-outcome freeze")
    if config.get("heldout_accessed") is not False:
        raise ValueError("Development audit cannot access heldout data")


def _report_checks(
    report: dict[str, Any],
    *,
    source: str,
    seed: int,
    checkpoint_path: Path,
) -> dict[str, bool]:
    return {
        "schema": report.get("schema_version") == "0.3.1",
        "source": report.get("source") == source,
        "seed": int(report.get("training_seed", -1)) == seed,
        "validation": report.get("split") == "validation",
        "primary": report.get("split_protocol") == "primary",
        "checkpoint": Path(str(report.get("checkpoint", ""))).resolve() == checkpoint_path,
        "heldout_free": report.get("calibration", {}).get("heldout_used") is False,
        "report_ok": report.get("ok") is True,
    }


def audit_a8_complete_development(
    *,
    config_path: Path,
    parity_report_path: Path,
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    parity_report_path = parity_report_path.expanduser().resolve()
    config = _load_json(config_path)
    _validate_config(config_path, config)
    model_root = Path(config["output_contract"]["model_root"]).expanduser().resolve()
    dataset_root = Path(config["output_contract"]["dataset_root"]).expanduser().resolve()
    seeds = tuple(int(seed) for seed in config["training_seeds"])

    manifest_paths = {
        "structured_dataset": dataset_root / "structured" / "manifest.json",
        "xwam_dataset": dataset_root / "xwam" / "manifest.json",
        "structured_features": dataset_root / "features_structured" / "manifest.json",
        "xwam_features": dataset_root / "features_xwam" / "manifest.json",
    }
    manifest_sha256 = {name: _sha256(path) for name, path in manifest_paths.items()}
    parity = _load_json(parity_report_path)
    parity_checks = {
        "schema": parity.get("schema_version") == "0.3.1",
        "all_model_seeds_checked": parity.get("all_model_seeds_checked") is True,
        "sources": set(parity.get("sources", {})) == set(SOURCES),
        "parity_ok": parity.get("ok") is True,
    }

    seed_checks: dict[str, dict[str, bool]] = {}
    source_metrics: dict[str, dict[str, dict[str, float | int]]] = {}
    artifact_sha256: dict[str, dict[str, str]] = {}
    for seed in seeds:
        baseline_path = model_root / "baseline" / f"seed-{seed}" / "learned_cowam_dual_source.pt"
        future_path = model_root / "future" / f"seed-{seed}" / "learned_cowam_dual_source.pt"
        baseline_sha256 = _sha256(baseline_path)
        future_sha256 = _sha256(future_path)
        baseline = _load_checkpoint(baseline_path)
        future = _load_checkpoint(future_path)
        baseline_model = _load_model(baseline)
        future_model = _load_model(future)
        baseline_config = baseline["verifier_config"]
        future_config = future["verifier_config"]
        anchor = future.get("frozen_baseline_anchor") or {}
        history_path = future_path.parent / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if not isinstance(history, list) or not history:
            raise ValueError(f"Missing A8 training history for seed {seed}")
        baseline_state = baseline["state_dicts"]["dual_source_verifier"]
        future_state = future["state_dicts"]["dual_source_verifier"]
        baseline_names = [name for name in future_state if _matches_prefix(name, BASELINE_PREFIXES)]
        data = future.get("data_contract", {})
        checks = {
            "baseline_seed": int(baseline.get("training_config", {}).get("seed", -1)) == seed,
            "future_seed": int(future.get("training_config", {}).get("seed", -1)) == seed,
            "heldout_free": baseline.get("data_contract", {}).get("heldout_used") is False
            and data.get("heldout_used") is False,
            "baseline_independent": baseline_config.get("independent_baseline_action_adapters")
            is True
            and baseline_config.get("method_current_residual_fusion", False) is False,
            "future_contract": float(future_config["future_action_residual_weight"]) == 0.0
            and future_config["independent_baseline_action_adapters"] is True
            and future_config["method_current_residual_fusion"] is True
            and future_config["zero_initialize_future_correction_output"] is False,
            "structured_fusion": float(future_config["structured_current_fusion_weight"]) == 0.0
            and float(future_config["structured_future_fusion_weight"]) == 1.0,
            "xwam_fusion": float(future_config["xwam_current_fusion_weight"]) == 1.0
            and float(future_config["xwam_future_fusion_weight"]) == 4.0,
            "zero_baseline_losses": float(future["training_config"]["current_baseline_weight"])
            == 0.0
            and float(future["training_config"]["action_baseline_weight"]) == 0.0,
            "baseline_anchor_path": Path(str(anchor.get("checkpoint", ""))).resolve()
            == baseline_path,
            "baseline_anchor_digest": anchor.get("checkpoint_sha256") == baseline_sha256,
            "baseline_import_record": anchor.get("exact_tensor_identity") is True
            and anchor.get("post_training_exact_tensor_identity") is True,
            "baseline_tensor_identity": bool(baseline_names)
            and all(
                name in baseline_state and torch.equal(future_state[name], baseline_state[name])
                for name in baseline_names
            ),
            "baseline_logit_identity": _baseline_output_identity(baseline_model, future_model),
            "untrained_initial_not_selectable": int(history[0].get("epoch", 0)) == -1
            and history[0].get("stage") == "initial_frozen_baseline_anchor"
            and history[0].get("selection_eligible") is False
            and int(future.get("best_epoch", -1)) >= 0,
            "structured_dataset_digest": data.get("structured_dataset_manifest_sha256")
            == manifest_sha256["structured_dataset"],
            "xwam_dataset_digest": data.get("xwam_dataset_manifest_sha256")
            == manifest_sha256["xwam_dataset"],
            "structured_feature_digest": data.get("structured_feature_manifest_sha256")
            == manifest_sha256["structured_features"],
            "xwam_feature_digest": data.get("xwam_feature_manifest_sha256")
            == manifest_sha256["xwam_features"],
        }
        source_metrics[str(seed)] = {}
        artifact_sha256[str(seed)] = {
            "baseline_checkpoint": baseline_sha256,
            "future_checkpoint": future_sha256,
            "training_history": _sha256(history_path),
        }
        for source in SOURCES:
            report_path = future_path.parent / f"{source}_validation_calibration.json"
            report = _load_json(report_path)
            report_checks = _report_checks(
                report,
                source=source,
                seed=seed,
                checkpoint_path=future_path,
            )
            checks[f"{source}_report"] = all(report_checks.values())
            source_metrics[str(seed)][source] = _report_metrics(report)
            artifact_sha256[str(seed)][f"{source}_report"] = _sha256(report_path)
        seed_checks[str(seed)] = checks

    source_mean_gains = {
        source: sum(
            float(source_metrics[str(seed)][source]["learned_minus_current_auprc"])
            for seed in seeds
        )
        / len(seeds)
        for source in SOURCES
    }
    rows = [source_metrics[str(seed)][source] for seed in seeds for source in SOURCES]
    mean_shuffle = sum(float(row["future_shuffle_drop"]) for row in rows) / len(rows)
    mean_no_future = sum(float(row["no_future_drop"]) for row in rows) / len(rows)
    gate = config["development_gate"]
    scientific_checks = {
        "positive_three_seed_mean_gain_each_source": all(
            gain > 0.0 for gain in source_mean_gains.values()
        ),
        "mean_future_shuffle_drop": mean_shuffle
        > float(gate["minimum_mean_future_shuffle_drop_exclusive"]),
        "mean_no_future_drop": mean_no_future
        > float(gate["minimum_mean_no_future_drop_exclusive"]),
        "zero_selector_harm_every_seed_source": all(
            int(row["selector_harm_count"]) == 0 for row in rows
        ),
    }
    engineering_passed = all(parity_checks.values()) and all(
        all(checks.values()) for checks in seed_checks.values()
    )
    development_gate_passed = engineering_passed and all(scientific_checks.values())
    return {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-v0.3.1-A8-complete-development-audit-v0.1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "claim_eligible": False,
        "heldout_accessed": False,
        "dataset_manifest_sha256": manifest_sha256,
        "artifact_sha256": artifact_sha256,
        "parity_report": str(parity_report_path),
        "parity_report_sha256": _sha256(parity_report_path),
        "parity_checks": parity_checks,
        "seed_checks": seed_checks,
        "source_metrics": source_metrics,
        "source_mean_gains": source_mean_gains,
        "mean_future_shuffle_drop": mean_shuffle,
        "mean_no_future_drop": mean_no_future,
        "scientific_checks": scientific_checks,
        "engineering_passed": engineering_passed,
        "development_gate_passed": development_gate_passed,
        "heldout_release_allowed": development_gate_passed,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parity-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A8 development audit: {output}")
    payload = audit_a8_complete_development(
        config_path=args.config,
        parity_report_path=args.parity_report,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["heldout_release_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
