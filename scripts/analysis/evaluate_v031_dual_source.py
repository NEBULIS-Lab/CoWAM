#!/usr/bin/env python3
"""Calibrate and evaluate one v0.3.1 Learned-CoWAM future source."""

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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_temperatures(
    manifest_path: Path,
    *,
    checkpoint_path: Path,
    training_seed: int,
    source: str,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Load one source/seed calibration only when its frozen artifact matches."""
    manifest_path = manifest_path.expanduser().resolve()
    checkpoint_path = checkpoint_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != "0.3.1"
        or manifest.get("freeze_id")
        != "Learned-CoWAM-v031-validation-calibration-freeze"
        or manifest.get("status") != "frozen"
        or manifest.get("ok") is not True
    ):
        raise ValueError("Invalid frozen calibration manifest")
    matches = [
        row
        for row in manifest.get("rows", ())
        if int(row.get("training_seed", -1)) == training_seed
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one frozen calibration row for seed {training_seed}")
    row = matches[0]
    if Path(str(row.get("checkpoint", ""))).expanduser().resolve() != checkpoint_path:
        raise ValueError("Frozen calibration checkpoint path mismatch")
    if _sha256(checkpoint_path) != row.get("checkpoint_sha256"):
        raise ValueError("Frozen calibration checkpoint digest mismatch")
    raw_temperatures = row.get("temperatures", {}).get(source)
    if not isinstance(raw_temperatures, dict) or not raw_temperatures:
        raise ValueError(f"Frozen calibration lacks {source} temperatures")
    temperatures = {
        str(name): [float(value) for value in values]
        for name, values in raw_temperatures.items()
    }
    return temperatures, {
        "frozen_manifest": str(manifest_path),
        "frozen_manifest_sha256": _sha256(manifest_path),
        "frozen_checkpoint_sha256": row["checkpoint_sha256"],
    }


def _dataset(
    source: str,
    dataset_dir: Path,
    feature_dir: Path,
    split: str,
    split_protocol: str,
) -> object:
    cls = CounterfactualGroupDataset if source == "structured" else XWAMGroupDataset
    return cls(
        dataset_dir,
        split=split,
        feature_dir=feature_dir,
        split_protocol=split_protocol,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("structured", "xwam"), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--split-protocol", choices=("primary", "task_ood"), default="primary"
    )
    parser.add_argument("--calibration-freeze-manifest", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    world, verifier, checkpoint = load_dual_source_bundle(
        args.checkpoint, device=device
    )
    training_seed = int(checkpoint["training_config"]["seed"])
    frozen_temperatures = None
    frozen_audit = None
    if args.split == "test":
        if args.calibration_freeze_manifest is None:
            parser.error("test split requires --calibration-freeze-manifest")
        frozen_temperatures, frozen_audit = load_frozen_temperatures(
            args.calibration_freeze_manifest,
            checkpoint_path=args.checkpoint,
            training_seed=training_seed,
            source=args.source,
        )
    validation = _dataset(
        args.source,
        args.dataset_dir,
        args.feature_dir,
        "validation",
        args.split_protocol,
    )
    evaluation = _dataset(
        args.source,
        args.dataset_dir,
        args.feature_dir,
        args.split,
        args.split_protocol,
    )
    report = evaluate_dual_source_split(
        world_model=world,
        verifier=verifier,
        validation_dataset=validation,
        evaluation_dataset=evaluation,
        source=args.source,
        device=device,
        frozen_temperatures=frozen_temperatures,
    )
    if frozen_audit is not None:
        report["calibration"].update(frozen_audit)
    report.update(
        {
            "split": args.split,
            "split_protocol": args.split_protocol,
            "dataset": str(args.dataset_dir.resolve()),
            "feature_cache": str(args.feature_dir.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "training_seed": training_seed,
        }
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
