#!/usr/bin/env python3
"""Evaluate Learned-CoWAM and all frozen-pool baselines on a fixed split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cowam.learned.dataset import CounterfactualGroupDataset
from cowam.learned.evaluation import (
    collect_predictions,
    fit_temperature_map,
    prediction_records,
    summarize_predictions,
)
from cowam.learned.training import load_model_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--split-protocol", choices=("primary", "task_ood"), default="primary")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    dataset = CounterfactualGroupDataset(
        args.dataset_dir,
        split=args.split,
        split_protocol=args.split_protocol,
        feature_dir=args.feature_dir,
    )
    _, models, checkpoint = load_model_bundle(args.checkpoint, device=device)
    validation_dataset = CounterfactualGroupDataset(
        args.dataset_dir,
        split="validation",
        split_protocol=args.split_protocol,
        feature_dir=args.feature_dir,
    )
    validation_predictions = collect_predictions(
        models, validation_dataset, device=device
    )
    temperatures = fit_temperature_map(validation_predictions)
    calibrated_validation_predictions = collect_predictions(
        models,
        validation_dataset,
        device=device,
        temperatures=temperatures,
    )
    uncalibrated_predictions = collect_predictions(models, dataset, device=device)
    calibrated_predictions = collect_predictions(
        models,
        dataset,
        device=device,
        temperatures=temperatures,
    )
    uncalibrated = summarize_predictions(uncalibrated_predictions)
    calibrated = summarize_predictions(calibrated_predictions)
    report = {
        "schema_version": "0.3.0",
        "experiment_id": "Learned-CoWAM-offline-evaluation",
        "split": args.split,
        "split_protocol": args.split_protocol,
        "dataset": str(args.dataset_dir.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "best_epoch": checkpoint["best_epoch"],
        "training_seed": checkpoint["training_config"]["seed"],
        "verifier_input_contracts": checkpoint.get("verifier_input_contracts", {}),
        "calibration": {
            "fit_split": "validation",
            "temperatures": temperatures,
            "validation_uncalibrated": summarize_predictions(validation_predictions),
            "validation_calibrated": summarize_predictions(
                calibrated_validation_predictions
            ),
        },
        "uncalibrated": uncalibrated,
        "calibrated": calibrated,
        "prediction_records": prediction_records(calibrated_predictions),
        "boundary_pairs": calibrated_predictions["boundary_pairs"],
        **calibrated,
    }
    report["ok"] = bool(report["finite"] and report["selection_metrics"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
