#!/usr/bin/env python3
"""Audit the fixed A6 diagnostic against its preregistered gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

SOURCES = ("structured", "xwam")


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _report_metrics(report: dict[str, Any]) -> dict[str, float | int]:
    calibrated = report["calibrated"]
    candidate = calibrated["candidate_metrics"]
    event = "coordination_failure"
    learned = float(candidate["learned_future"]["events"][event]["auprc"])
    current = float(candidate["current_only"]["events"][event]["auprc"])
    return {
        "learned_auprc": learned,
        "current_action_auprc": current,
        "learned_minus_current_auprc": learned - current,
        "future_shuffle_drop": learned
        - float(candidate["future_shuffled"]["events"][event]["auprc"]),
        "no_future_drop": learned
        - float(candidate["no_future"]["events"][event]["auprc"]),
        "selector_harm_count": int(
            calibrated["selection_metrics"]["learned_future"]["harm_count"]
        ),
    }


def audit_a6_diagnostic(
    *,
    config_path: Path,
    structured_report_path: Path,
    xwam_report_path: Path,
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    config = _load(config_path)
    authority = Path(str(config["authority"])).expanduser().resolve()
    dataset_config = Path(str(config["dataset_config"])).expanduser().resolve()
    if _sha256(authority) != config["authority_sha256"]:
        raise ValueError("A6 authority digest drifted")
    if _sha256(dataset_config) != config["dataset_config_sha256"]:
        raise ValueError("A6 dataset config digest drifted")
    if config.get("frozen_before_implementation_and_outcomes") is not True:
        raise ValueError("A6 was not frozen before implementation and outcomes")
    if config.get("claim_eligible") is not False or config.get("heldout_accessed") is not False:
        raise ValueError("A6 diagnostic must remain claim-ineligible and heldout-free")

    report_paths = {
        "structured": structured_report_path.expanduser().resolve(),
        "xwam": xwam_report_path.expanduser().resolve(),
    }
    reports = {source: _load(path) for source, path in report_paths.items()}
    seed = int(config["diagnostic_seed"])
    checkpoint_paths = set()
    source_metrics: dict[str, dict[str, float | int]] = {}
    for source, report in reports.items():
        checks = {
            "source": report.get("source") == source,
            "seed": int(report.get("training_seed", -1)) == seed,
            "validation": report.get("split") == "validation",
            "primary_split_protocol": report.get("split_protocol") == "primary",
            "report_ok": report.get("ok") is True,
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise ValueError(f"A6 {source} report failed identity checks: {failed}")
        checkpoint_paths.add(Path(str(report["checkpoint"])).expanduser().resolve())
        source_metrics[source] = _report_metrics(report)
    if len(checkpoint_paths) != 1:
        raise ValueError("A6 source reports do not share one checkpoint")
    checkpoint_path = checkpoint_paths.pop()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    verifier_config = checkpoint["verifier_config"]
    training_config = checkpoint["training_config"]
    expected_model = config["model"]
    expected_training = config["training"]
    checkpoint_checks = {
        "residual_weight": float(verifier_config["future_action_residual_weight"])
        == float(expected_model["future_action_residual_weight"]),
        "independent_baselines": verifier_config.get(
            "independent_baseline_action_adapters"
        )
        is expected_model["independent_baseline_action_adapters"],
        "contrastive_weight": float(training_config["future_contrastive_weight"])
        == float(expected_training["future_contrastive_weight"]),
        "contrastive_margin": float(training_config["future_contrastive_margin"])
        == float(expected_training["future_contrastive_margin"]),
        "independent_current_checkpoint": int(
            checkpoint.get("best_current_baseline_epoch", -1)
        )
        >= 0,
        "independent_action_checkpoint": int(
            checkpoint.get("best_action_baseline_epoch", -1)
        )
        >= 0,
    }
    mean_shuffle = sum(
        float(row["future_shuffle_drop"]) for row in source_metrics.values()
    ) / len(SOURCES)
    mean_no_future = sum(
        float(row["no_future_drop"]) for row in source_metrics.values()
    ) / len(SOURCES)
    gate = config["diagnostic_gate"]
    scientific_checks = {
        "positive_gain_each_source": all(
            float(row["learned_minus_current_auprc"]) > 0.0
            for row in source_metrics.values()
        ),
        "mean_shuffle_drop": mean_shuffle
        > float(gate["minimum_mean_future_shuffle_drop_exclusive"]),
        "mean_no_future_drop": mean_no_future
        > float(gate["minimum_mean_no_future_drop_exclusive"]),
        "zero_harm_each_source": all(
            int(row["selector_harm_count"]) == 0
            for row in source_metrics.values()
        ),
        "strong_current_baseline_floor": all(
            float(source_metrics[source]["current_action_auprc"])
            >= float(gate["minimum_current_action_auprc_by_source"][source])
            for source in SOURCES
        ),
    }
    passed = all(checkpoint_checks.values()) and all(scientific_checks.values())
    return {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-v0.3.1-A6-diagnostic-audit-v0.1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "claim_eligible": False,
        "heldout_accessed": False,
        "source_metrics": source_metrics,
        "mean_future_shuffle_drop": mean_shuffle,
        "mean_no_future_drop": mean_no_future,
        "checkpoint_checks": checkpoint_checks,
        "scientific_checks": scientific_checks,
        "replication_allowed": passed,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--structured-report", type=Path, required=True)
    parser.add_argument("--xwam-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A6 audit: {output}")
    payload = audit_a6_diagnostic(
        config_path=args.config,
        structured_report_path=args.structured_report,
        xwam_report_path=args.xwam_report,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["replication_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
