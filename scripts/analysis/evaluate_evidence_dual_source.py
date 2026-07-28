#!/usr/bin/env python3
"""Evaluate one frozen A13 model on a separate confirmatory test dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from cowam.learned.dataset import CounterfactualGroupDataset
from cowam.learned.dual_source_evaluation import evaluate_dual_source_split
from cowam.learned.dual_source_training import load_dual_source_bundle
from cowam.learned.xwam_dataset import XWAMGroupDataset
from scripts.analysis.evaluate_v031_dual_source import load_frozen_temperatures


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _dataset(
    source: str,
    dataset_dir: Path,
    feature_dir: Path,
    split: str,
) -> object:
    cls = CounterfactualGroupDataset if source == "structured" else XWAMGroupDataset
    return cls(
        dataset_dir,
        split=split,
        feature_dir=feature_dir,
        split_protocol="primary",
    )


def _audit_confirmatory_inputs(
    *,
    source: str,
    dataset_dir: Path,
    feature_dir: Path,
) -> dict[str, Any]:
    dataset_manifest_path = dataset_dir / "manifest.json"
    feature_manifest_path = feature_dir / "manifest.json"
    dataset_manifest = _load_json(dataset_manifest_path)
    feature_manifest = _load_json(feature_manifest_path)
    normalization = dataset_manifest.get("normalization_provenance", {})
    checks = {
        "test_only_split": set(dataset_manifest.get("split_counts", {})) == {"test"},
        "heldout_included": dataset_manifest.get("heldout_included") is True,
        "external_frozen_normalization": normalization.get("fit_split")
        == "external_frozen_train",
        "normalization_source_bound": bool(normalization.get("source_sha256")),
        "feature_dataset_identity": Path(str(feature_manifest.get("dataset", "")))
        .expanduser()
        .resolve()
        == dataset_dir,
    }
    feature_normalization = feature_manifest.get("normalization_provenance")
    if source == "xwam":
        checks["external_frozen_feature_normalization"] = (
            isinstance(feature_normalization, dict)
            and feature_normalization.get("fit_split") == "external_frozen_train"
            and bool(feature_normalization.get("source_sha256"))
        )
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"Confirmatory {source} input audit failed: {failed}")
    return {
        "dataset_manifest": str(dataset_manifest_path),
        "dataset_manifest_sha256": _sha256(dataset_manifest_path),
        "feature_manifest": str(feature_manifest_path),
        "feature_manifest_sha256": _sha256(feature_manifest_path),
        "normalization_provenance": normalization,
        "feature_normalization_provenance": feature_normalization,
        "checks": checks,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("structured", "xwam"), required=True)
    parser.add_argument("--validation-dataset-dir", type=Path, required=True)
    parser.add_argument("--validation-feature-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dataset-dir", type=Path, required=True)
    parser.add_argument("--evaluation-feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-freeze-manifest", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite confirmatory report: {report_path}")
    source = args.source
    validation_dataset_dir = args.validation_dataset_dir.expanduser().resolve()
    validation_feature_dir = args.validation_feature_dir.expanduser().resolve()
    evaluation_dataset_dir = args.evaluation_dataset_dir.expanduser().resolve()
    evaluation_feature_dir = args.evaluation_feature_dir.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    calibration_path = args.calibration_freeze_manifest.expanduser().resolve()
    protocol_path = args.protocol_config.expanduser().resolve()
    collection_path = args.collection_config.expanduser().resolve()
    device = torch.device(args.device)

    input_audit = _audit_confirmatory_inputs(
        source=source,
        dataset_dir=evaluation_dataset_dir,
        feature_dir=evaluation_feature_dir,
    )
    world, verifier, checkpoint = load_dual_source_bundle(
        checkpoint_path,
        device=device,
    )
    training_seed = int(checkpoint["training_config"]["seed"])
    frozen_temperatures, frozen_audit = load_frozen_temperatures(
        calibration_path,
        checkpoint_path=checkpoint_path,
        training_seed=training_seed,
        source=source,
    )
    validation = _dataset(
        source,
        validation_dataset_dir,
        validation_feature_dir,
        "validation",
    )
    evaluation = _dataset(
        source,
        evaluation_dataset_dir,
        evaluation_feature_dir,
        "test",
    )
    report = evaluate_dual_source_split(
        world_model=world,
        verifier=verifier,
        validation_dataset=validation,
        evaluation_dataset=evaluation,
        source=source,
        device=device,
        frozen_temperatures=frozen_temperatures,
    )
    group_metadata = {
        str(group["group_id"]): {
            "task": str(group["task"]),
            "environment_seed": int(group["seed"]),
            "decision_index": int(
                group.get("decision_index", str(group.get("decision_id", "0")).split("-")[-1])
            ),
        }
        for group in evaluation.groups
    }
    for record in report["prediction_records"]:
        record.update(group_metadata[str(record["group_id"])])
    report["calibration"].update(frozen_audit)
    report.update(
        {
            "experiment_id": "Learned-CoWAM-evidence-consolidation-EC-R1-R2",
            "split": "test",
            "split_protocol": "primary",
            "scientific_role": "supported_task_fresh_seed_confirmation",
            "task_transfer_claim_allowed": False,
            "validation_dataset": str(validation_dataset_dir),
            "validation_feature_cache": str(validation_feature_dir),
            "evaluation_dataset": str(evaluation_dataset_dir),
            "evaluation_feature_cache": str(evaluation_feature_dir),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "training_seed": training_seed,
            "protocol_config": str(protocol_path),
            "protocol_sha256": _sha256(protocol_path),
            "collection_config": str(collection_path),
            "collection_config_sha256": _sha256(collection_path),
            "confirmatory_input_audit": input_audit,
        }
    )
    report["ok"] = bool(report["ok"] and input_audit["ok"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
