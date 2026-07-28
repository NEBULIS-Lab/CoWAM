#!/usr/bin/env python3
"""Train the Learned-CoWAM predictor and frozen-pool verifier baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cowam.learned.dataset import CounterfactualGroupDataset
from cowam.learned.model import LearnedCoWAMConfig
from cowam.learned.training import TrainingConfig, train_model_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--hidden-dim", type=int, default=192)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    train_dataset = CounterfactualGroupDataset(
        args.dataset_dir,
        split="train",
        feature_dir=args.feature_dir,
    )
    validation_dataset = CounterfactualGroupDataset(
        args.dataset_dir,
        split="validation",
        feature_dir=args.feature_dir,
    )
    feature_manifest = json.loads(
        (args.feature_dir / "manifest.json").read_text(encoding="utf-8")
    )
    dataset_manifest = json.loads(
        (args.dataset_dir / "manifest.json").read_text(encoding="utf-8")
    )
    model_config = LearnedCoWAMConfig(
        visual_dim=int(feature_manifest["feature_dim"]),
        camera_count=int(feature_manifest.get("camera_count", 4)),
        future_dim=int(dataset_manifest.get("future_dim", 49)),
        task_count=int(dataset_manifest.get("task_count", 3)),
        hidden_dim=args.hidden_dim,
    )
    summary = train_model_bundle(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        model_config=model_config,
        training_config=TrainingConfig(
            seed=args.seed,
            epochs=args.epochs,
            patience=args.patience,
        ),
        output_dir=args.output_dir,
        device=device,
    )
    summary.update(
        {
            "schema_version": "0.2.0",
            "experiment_id": "Learned-CoWAM-training",
            "dataset": str(args.dataset_dir.expanduser().resolve()),
            "dataset_version": dataset_manifest.get("dataset_version"),
            "task_index_mode": dataset_manifest.get(
                "task_index_mode", "legacy_named_task_indices"
            ),
            "feature_cache": str(args.feature_dir.expanduser().resolve()),
            "device": str(device),
            "ok": True,
        }
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.report)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
