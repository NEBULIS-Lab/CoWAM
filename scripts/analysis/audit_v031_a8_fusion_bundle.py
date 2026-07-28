#!/usr/bin/env python3
"""Audit A8 packaging identity and its heldout-free mechanism gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from scripts.analysis.materialize_v031_a8_fusion_bundle import (
    BASELINE_PREFIXES,
    METHOD_PREFIXES,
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


def _checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint payload: {path}")
    return payload


def _tensor_mappings_equal(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> bool:
    return left.keys() == right.keys() and all(
        torch.equal(left[name], right[name]) for name in left
    )


def _report_metrics(report: dict[str, Any]) -> dict[str, float | int]:
    calibrated = report["calibrated"]
    candidate = calibrated["candidate_metrics"]
    event = "coordination_failure"

    def auprc(branch: str) -> float:
        return float(candidate[branch]["events"][event]["auprc"])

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


def audit_a8_fusion_bundles(
    *,
    config_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    manifest_path = manifest_path.expanduser().resolve()
    config = _load_json(config_path)
    manifest = _load_json(manifest_path)
    for name in ("authority", "dataset_config", "a7_audit"):
        path = Path(str(config[name])).expanduser().resolve()
        if _sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"A8 {name} digest drifted")
    config_sha256 = _sha256(config_path)
    manifest_checks = {
        "manifest_ok": manifest.get("ok") is True,
        "config_path": Path(str(manifest.get("config", ""))).resolve() == config_path,
        "config_digest": manifest.get("config_sha256") == config_sha256,
        "claim_ineligible": manifest.get("claim_eligible") is False,
        "heldout_free": manifest.get("heldout_accessed") is False,
        "package_count": len(manifest.get("packages", ())) == len(config["future_experts"]),
    }

    baseline_record = config["baseline_anchor"]
    baseline_path = Path(str(baseline_record["checkpoint"])).expanduser().resolve()
    baseline_sha256 = _sha256(baseline_path)
    if baseline_sha256 != baseline_record["checkpoint_sha256"]:
        raise ValueError("A8 baseline checkpoint digest drifted")
    baseline = _checkpoint(baseline_path)
    baseline_model = _load_model(baseline)
    baseline_state = baseline["state_dicts"]["dual_source_verifier"]

    packages_by_seed = {int(row["seed"]): row for row in manifest.get("packages", ())}
    if len(packages_by_seed) != len(manifest.get("packages", ())):
        raise ValueError("A8 package manifest contains duplicate seeds")
    source_metrics: dict[str, dict[str, dict[str, float | int]]] = {}
    package_checks: dict[str, dict[str, bool]] = {}
    report_sha256: dict[str, dict[str, str]] = {}
    for expert in config["future_experts"]:
        seed = int(expert["seed"])
        package_row = packages_by_seed.get(seed)
        if package_row is None:
            raise ValueError(f"A8 manifest lacks seed {seed}")
        package_path = Path(str(package_row["checkpoint"])).expanduser().resolve()
        package_sha256 = _sha256(package_path)
        future_path = Path(str(expert["checkpoint"])).expanduser().resolve()
        future_sha256 = _sha256(future_path)
        if future_sha256 != expert["checkpoint_sha256"]:
            raise ValueError(f"A8 future checkpoint digest drifted for seed {seed}")
        if package_sha256 != package_row["checkpoint_sha256"]:
            raise ValueError(f"A8 packaged checkpoint digest drifted for seed {seed}")
        packaged = _checkpoint(package_path)
        future = _checkpoint(future_path)
        packaged_state = packaged["state_dicts"]["dual_source_verifier"]
        future_state = future["state_dicts"]["dual_source_verifier"]
        method_names = [name for name in packaged_state if _matches_prefix(name, METHOD_PREFIXES)]
        baseline_names = [
            name for name in packaged_state if _matches_prefix(name, BASELINE_PREFIXES)
        ]
        fusion = packaged.get("source_reliability_fusion", {})
        verifier_config = packaged["verifier_config"]
        packaged_model = _load_model(packaged)
        identity = package_row.get("identity", {})
        checks = {
            "package_ok": package_row.get("ok") is True,
            "claim_ineligible": package_row.get("claim_eligible") is False
            and fusion.get("claim_eligible") is False,
            "heldout_free": package_row.get("heldout_accessed") is False
            and fusion.get("heldout_accessed") is False
            and packaged.get("data_contract", {}).get("heldout_used") is False,
            "future_digest": package_row.get("future_expert_checkpoint_sha256") == future_sha256
            and fusion.get("future_expert_checkpoint_sha256") == future_sha256,
            "baseline_digest": package_row.get("baseline_checkpoint_sha256") == baseline_sha256
            and packaged.get("frozen_baseline_anchor", {}).get("checkpoint_sha256")
            == baseline_sha256,
            "config_digest": fusion.get("config_sha256") == config_sha256,
            "packaging_only": fusion.get("packaging_only_no_parameter_updates") is True,
            "method_partition_complete": len(method_names) + len(baseline_names)
            == len(packaged_state),
            "method_tensors_exact": bool(method_names)
            and all(torch.equal(packaged_state[name], future_state[name]) for name in method_names),
            "baseline_tensors_exact": bool(baseline_names)
            and all(
                name in baseline_state and torch.equal(packaged_state[name], baseline_state[name])
                for name in baseline_names
            ),
            "world_model_exact": _tensor_mappings_equal(
                packaged["state_dicts"]["world_model"],
                future["state_dicts"]["world_model"],
            ),
            "baseline_logits_exact": _baseline_output_identity(baseline_model, packaged_model),
            "identity_report_exact": all(
                identity.get(name) is True
                for name in (
                    "exact_method_tensor_identity",
                    "exact_baseline_tensor_identity",
                    "exact_current_and_action_logit_identity",
                )
            ),
            "method_contract": float(verifier_config["future_action_residual_weight"]) == 0.0
            and verifier_config["independent_baseline_action_adapters"] is True
            and verifier_config["method_current_residual_fusion"] is True
            and verifier_config["zero_initialize_future_correction_output"] is False,
            "structured_fusion": float(verifier_config["structured_current_fusion_weight"]) == 0.0
            and float(verifier_config["structured_future_fusion_weight"]) == 1.0,
            "xwam_fusion": float(verifier_config["xwam_current_fusion_weight"]) == 1.0
            and float(verifier_config["xwam_future_fusion_weight"]) == 4.0,
        }
        package_checks[str(seed)] = checks

        source_metrics[str(seed)] = {}
        report_sha256[str(seed)] = {}
        for source in SOURCES:
            report_path = package_path.parent / f"{source}_validation_calibration_a8.json"
            report = _load_json(report_path)
            report_checks = {
                "source": report.get("source") == source,
                "seed": int(report.get("training_seed", -1)) == seed,
                "validation": report.get("split") == "validation",
                "primary": report.get("split_protocol") == "primary",
                "checkpoint": Path(str(report.get("checkpoint", ""))).resolve() == package_path,
                "report_ok": report.get("ok") is True,
            }
            if not all(report_checks.values()):
                failed = sorted(name for name, passed in report_checks.items() if not passed)
                raise ValueError(f"A8 seed {seed} {source} report failed: {failed}")
            source_metrics[str(seed)][source] = _report_metrics(report)
            report_sha256[str(seed)][source] = _sha256(report_path)

    source_mean_gains = {
        source: sum(
            float(source_metrics[str(seed)][source]["learned_minus_current_auprc"])
            for seed in packages_by_seed
        )
        / len(packages_by_seed)
        for source in SOURCES
    }
    all_rows = [
        source_metrics[str(seed)][source] for seed in packages_by_seed for source in SOURCES
    ]
    mean_shuffle = sum(float(row["future_shuffle_drop"]) for row in all_rows) / len(all_rows)
    mean_no_future = sum(float(row["no_future_drop"]) for row in all_rows) / len(all_rows)
    gate = config["packaging_gate"]
    scientific_checks = {
        "positive_three_seed_mean_gain_each_source": all(
            value > 0.0 for value in source_mean_gains.values()
        ),
        "mean_future_shuffle_drop": mean_shuffle
        > float(gate["minimum_three_seed_mean_future_shuffle_drop_exclusive"]),
        "mean_no_future_drop": mean_no_future
        > float(gate["minimum_three_seed_mean_no_future_drop_exclusive"]),
        "zero_selector_harm_every_seed_source": all(
            int(row["selector_harm_count"]) == 0 for row in all_rows
        ),
    }
    engineering_passed = all(manifest_checks.values()) and all(
        all(checks.values()) for checks in package_checks.values()
    )
    packaging_passed = engineering_passed and all(scientific_checks.values())
    return {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-v0.3.1-A8-source-reliability-fusion-audit-v0.1",
        "config": str(config_path),
        "config_sha256": config_sha256,
        "package_manifest": str(manifest_path),
        "package_manifest_sha256": _sha256(manifest_path),
        "baseline_checkpoint": str(baseline_path),
        "baseline_checkpoint_sha256": baseline_sha256,
        "claim_eligible": False,
        "heldout_accessed": False,
        "manifest_checks": manifest_checks,
        "package_checks": package_checks,
        "report_sha256": report_sha256,
        "source_metrics": source_metrics,
        "source_mean_gains": source_mean_gains,
        "mean_future_shuffle_drop": mean_shuffle,
        "mean_no_future_drop": mean_no_future,
        "scientific_checks": scientific_checks,
        "engineering_passed": engineering_passed,
        "packaging_passed": packaging_passed,
        "formal_complete_data_training_allowed": packaging_passed,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A8 audit: {output}")
    payload = audit_a8_fusion_bundles(
        config_path=args.config,
        manifest_path=args.manifest,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["formal_complete_data_training_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
