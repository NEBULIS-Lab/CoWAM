#!/usr/bin/env python3
"""Audit the frozen-baseline A7 diagnostic against its preregistered gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from cowam.learned.dual_source import (
    DualSourceCoordinationVerifier,
    DualSourceVerifierConfig,
)

SOURCES = ("structured", "xwam")


def _load(path: Path) -> dict[str, Any]:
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


def _matches_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes)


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
        "no_future_drop": learned - float(candidate["no_future"]["events"][event]["auprc"]),
        "selector_harm_count": int(calibrated["selection_metrics"]["learned_future"]["harm_count"]),
    }


def _baseline_identity(
    source_checkpoint: dict[str, Any],
    candidate_checkpoint: dict[str, Any],
    *,
    prefixes: tuple[str, ...],
) -> dict[str, Any]:
    source_state = source_checkpoint["state_dicts"]["dual_source_verifier"]
    candidate_state = candidate_checkpoint["state_dicts"]["dual_source_verifier"]
    names = sorted(name for name in candidate_state if _matches_prefix(name, prefixes))
    tensor_identity = bool(names) and all(
        name in source_state and torch.equal(source_state[name], candidate_state[name])
        for name in names
    )

    source_model = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(**source_checkpoint["verifier_config"])
    ).eval()
    candidate_model = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(**candidate_checkpoint["verifier_config"])
    ).eval()
    source_model.load_state_dict(source_state, strict=True)
    candidate_model.load_state_dict(candidate_state, strict=True)
    config = candidate_model.config
    generator = torch.Generator().manual_seed(20260723)
    batch, horizon = 5, 4
    state = torch.randn(batch, config.state_dim, generator=generator)
    visual = torch.randn(
        batch,
        config.xwam_view_count,
        config.visual_dim,
        generator=generator,
    )
    actions = torch.randn(batch, horizon, config.action_dim, generator=generator)
    mask = torch.ones(batch, horizon, dtype=torch.bool)
    output_identity = True
    for source in SOURCES:
        source_current = source_model.forward_current_action(
            state, visual, actions, mask, source=source
        )
        candidate_current = candidate_model.forward_current_action(
            state, visual, actions, mask, source=source
        )
        source_action = source_model.forward_action_only(actions, mask, source=source)
        candidate_action = candidate_model.forward_action_only(actions, mask, source=source)
        output_identity &= all(
            torch.equal(source_current[name], candidate_current[name])
            and torch.equal(source_action[name], candidate_action[name])
            for name in source_current
        )
    return {
        "tensor_count": len(names),
        "exact_tensor_identity": tensor_identity,
        "exact_current_and_action_logit_identity": output_identity,
    }


def audit_a7_diagnostic(
    *,
    config_path: Path,
    structured_report_path: Path,
    xwam_report_path: Path,
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    config = _load(config_path)
    for name in ("authority", "dataset_config", "a6_audit"):
        path = Path(str(config[name])).expanduser().resolve()
        if _sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"A7 {name} digest drifted")
    if config.get("frozen_before_implementation_and_outcomes") is not True:
        raise ValueError("A7 was not frozen before implementation and outcomes")
    if config.get("claim_eligible") is not False or config.get("heldout_accessed") is not False:
        raise ValueError("A7 diagnostic must remain claim-ineligible and heldout-free")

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
            raise ValueError(f"A7 {source} report failed identity checks: {failed}")
        checkpoint_paths.add(Path(str(report["checkpoint"])).expanduser().resolve())
        source_metrics[source] = _report_metrics(report)
    if len(checkpoint_paths) != 1:
        raise ValueError("A7 source reports do not share one checkpoint")
    checkpoint_path = checkpoint_paths.pop()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    anchor_config = config["baseline_anchor"]
    source_checkpoint_path = Path(str(anchor_config["checkpoint"])).expanduser().resolve()
    if _sha256(source_checkpoint_path) != anchor_config["checkpoint_sha256"]:
        raise ValueError("A7 source baseline checkpoint digest drifted")
    source_checkpoint = torch.load(source_checkpoint_path, map_location="cpu", weights_only=False)
    prefixes = tuple(str(value) for value in anchor_config["frozen_prefixes"])
    identity = _baseline_identity(source_checkpoint, checkpoint, prefixes=prefixes)
    verifier_config = checkpoint["verifier_config"]
    training_config = checkpoint["training_config"]
    expected_model = config["model"]
    expected_training = config["training"]
    checkpoint_anchor = checkpoint.get("frozen_baseline_anchor") or {}
    history = _load_history(checkpoint_path.parent / "training_history.json")
    checkpoint_checks = {
        "residual_fusion": verifier_config.get("method_current_residual_fusion")
        is expected_model["method_current_residual_fusion"],
        "zero_direct_action_residual": float(verifier_config["future_action_residual_weight"])
        == float(expected_model["future_action_residual_weight"]),
        "independent_baselines": verifier_config.get("independent_baseline_action_adapters")
        is expected_model["independent_baseline_action_adapters"],
        "contrastive_weight": float(training_config["future_contrastive_weight"])
        == float(expected_training["future_contrastive_weight"]),
        "contrastive_margin": float(training_config["future_contrastive_margin"])
        == float(expected_training["future_contrastive_margin"]),
        "zero_baseline_loss_weights": float(training_config["current_baseline_weight"]) == 0.0
        and float(training_config["action_baseline_weight"]) == 0.0,
        "anchor_digest_recorded": checkpoint_anchor.get("checkpoint_sha256")
        == anchor_config["checkpoint_sha256"],
        "import_record_exact": checkpoint_anchor.get("exact_tensor_identity") is True
        and checkpoint_anchor.get("post_training_exact_tensor_identity") is True,
        "zero_update_anchor_recorded": bool(history)
        and int(history[0].get("epoch", 0)) == -1
        and history[0].get("stage") == "zero_update_frozen_baseline_anchor",
        "zero_update_source_gains": bool(history) and _initial_source_gains_are_zero(history[0]),
        "exact_baseline_tensors": identity["exact_tensor_identity"],
        "exact_baseline_logits": identity["exact_current_and_action_logit_identity"],
    }

    mean_shuffle = sum(float(row["future_shuffle_drop"]) for row in source_metrics.values()) / len(
        SOURCES
    )
    mean_no_future = sum(float(row["no_future_drop"]) for row in source_metrics.values()) / len(
        SOURCES
    )
    gate = config["diagnostic_gate"]
    scientific_checks = {
        "positive_gain_each_source": all(
            float(row["learned_minus_current_auprc"]) > 0.0 for row in source_metrics.values()
        ),
        "mean_shuffle_drop": mean_shuffle
        > float(gate["minimum_mean_future_shuffle_drop_exclusive"]),
        "mean_no_future_drop": mean_no_future
        > float(gate["minimum_mean_no_future_drop_exclusive"]),
        "zero_harm_each_source": all(
            int(row["selector_harm_count"]) == 0 for row in source_metrics.values()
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
        "audit_id": "Learned-CoWAM-v0.3.1-A7-diagnostic-audit-v0.1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "baseline_checkpoint": str(source_checkpoint_path),
        "baseline_checkpoint_sha256": _sha256(source_checkpoint_path),
        "claim_eligible": False,
        "heldout_accessed": False,
        "source_metrics": source_metrics,
        "mean_future_shuffle_drop": mean_shuffle,
        "mean_no_future_drop": mean_no_future,
        "baseline_identity": identity,
        "checkpoint_checks": checkpoint_checks,
        "scientific_checks": scientific_checks,
        "replication_allowed": passed,
        "ok": True,
    }


def _load_history(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError("A7 training history must be a list of objects")
    return payload


def _initial_source_gains_are_zero(row: dict[str, Any]) -> bool:
    return all(
        float(row[f"validation_{source}_coordination_auprc"])
        == float(row[f"validation_{source}_current_action_coordination_auprc"])
        for source in SOURCES
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--structured-report", type=Path, required=True)
    parser.add_argument("--xwam-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A7 audit: {output}")
    payload = audit_a7_diagnostic(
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
