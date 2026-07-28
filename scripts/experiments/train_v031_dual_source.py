#!/usr/bin/env python3
"""Train one frozen-seed v0.3.1 structured/X-WAM Learned-CoWAM bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from cowam.learned.dataset import CounterfactualGroupDataset
from cowam.learned.dual_source import DualSourceVerifierConfig
from cowam.learned.dual_source_training import (
    DualSourceTrainingConfig,
    train_dual_source_bundle,
)
from cowam.learned.model import LearnedCoWAMConfig
from cowam.learned.xwam_dataset import XWAMGroupDataset


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structured-dataset", type=Path, required=True)
    parser.add_argument("--structured-features", type=Path, required=True)
    parser.add_argument("--xwam-dataset", type=Path, required=True)
    parser.add_argument("--xwam-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--future-action-residual-weight", type=float, default=0.0)
    parser.add_argument(
        "--independent-baseline-action-adapters",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--method-current-residual-fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--zero-initialize-future-correction-output",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--structured-current-fusion-weight", type=float, default=1.0)
    parser.add_argument("--structured-future-fusion-weight", type=float, default=1.0)
    parser.add_argument("--xwam-current-fusion-weight", type=float, default=1.0)
    parser.add_argument("--xwam-future-fusion-weight", type=float, default=1.0)
    parser.add_argument("--frozen-baseline-checkpoint", type=Path)
    parser.add_argument("--frozen-baseline-checkpoint-sha256")
    parser.add_argument("--current-baseline-weight", type=float, default=0.5)
    parser.add_argument("--action-baseline-weight", type=float, default=0.25)
    parser.add_argument("--future-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--future-contrastive-margin", type=float, default=0.25)
    parser.add_argument("--structured-oracle-aux-weight", type=float, default=0.25)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    for name in (
        "structured_dataset",
        "structured_features",
        "xwam_dataset",
        "xwam_features",
        "output_dir",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.frozen_baseline_checkpoint is not None:
        args.frozen_baseline_checkpoint = args.frozen_baseline_checkpoint.expanduser().resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    structured_train = CounterfactualGroupDataset(
        args.structured_dataset,
        split="train",
        feature_dir=args.structured_features,
    )
    structured_validation = CounterfactualGroupDataset(
        args.structured_dataset,
        split="validation",
        feature_dir=args.structured_features,
    )
    xwam_train = XWAMGroupDataset(
        args.xwam_dataset,
        split="train",
        feature_dir=args.xwam_features,
    )
    xwam_validation = XWAMGroupDataset(
        args.xwam_dataset,
        split="validation",
        feature_dir=args.xwam_features,
    )
    structured_manifest_path = args.structured_dataset / "manifest.json"
    structured_feature_manifest_path = args.structured_features / "manifest.json"
    xwam_manifest_path = args.xwam_dataset / "manifest.json"
    xwam_feature_manifest_path = args.xwam_features / "manifest.json"
    structured_manifest = json.loads(structured_manifest_path.read_text(encoding="utf-8"))
    structured_features = json.loads(structured_feature_manifest_path.read_text(encoding="utf-8"))
    xwam_features = json.loads(xwam_feature_manifest_path.read_text(encoding="utf-8"))
    visual_dim = int(structured_features["feature_dim"])
    if int(xwam_features["feature_dim"]) != visual_dim:
        raise ValueError("Structured and X-WAM frozen visual encoders disagree")
    world_config = LearnedCoWAMConfig(
        visual_dim=visual_dim,
        camera_count=4,
        future_dim=int(structured_manifest["future_dim"]),
        task_count=1,
        hidden_dim=args.hidden_dim,
    )
    verifier_config = DualSourceVerifierConfig(
        structured_dim=world_config.future_dim,
        visual_dim=visual_dim,
        hidden_dim=args.hidden_dim,
        future_action_residual_weight=args.future_action_residual_weight,
        independent_baseline_action_adapters=(args.independent_baseline_action_adapters),
        method_current_residual_fusion=args.method_current_residual_fusion,
        zero_initialize_future_correction_output=(args.zero_initialize_future_correction_output),
        structured_current_fusion_weight=args.structured_current_fusion_weight,
        structured_future_fusion_weight=args.structured_future_fusion_weight,
        xwam_current_fusion_weight=args.xwam_current_fusion_weight,
        xwam_future_fusion_weight=args.xwam_future_fusion_weight,
        depth_geometry_dim=int(xwam_features["depth_geometry_dim"]),
    )
    data_contract = {
        "structured_dataset": str(args.structured_dataset),
        "structured_dataset_manifest_sha256": _sha256(structured_manifest_path),
        "structured_features": str(args.structured_features),
        "structured_feature_manifest_sha256": _sha256(structured_feature_manifest_path),
        "xwam_dataset": str(args.xwam_dataset),
        "xwam_dataset_manifest_sha256": _sha256(xwam_manifest_path),
        "xwam_features": str(args.xwam_features),
        "xwam_feature_manifest_sha256": _sha256(xwam_feature_manifest_path),
        "structured_prediction_mask": "action_mask",
        "structured_target_mask": "future_mask",
        "heldout_used": False,
    }
    summary = train_dual_source_bundle(
        structured_train=structured_train,
        structured_validation=structured_validation,
        xwam_train=xwam_train,
        xwam_validation=xwam_validation,
        world_config=world_config,
        verifier_config=verifier_config,
        training_config=DualSourceTrainingConfig(
            seed=args.seed,
            epochs=args.epochs,
            patience=args.patience,
            future_contrastive_weight=args.future_contrastive_weight,
            future_contrastive_margin=args.future_contrastive_margin,
            structured_oracle_aux_weight=args.structured_oracle_aux_weight,
            current_baseline_weight=args.current_baseline_weight,
            action_baseline_weight=args.action_baseline_weight,
        ),
        output_dir=args.output_dir,
        device=device,
        data_contract=data_contract,
        frozen_baseline_checkpoint=args.frozen_baseline_checkpoint,
        frozen_baseline_checkpoint_sha256=(args.frozen_baseline_checkpoint_sha256),
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
