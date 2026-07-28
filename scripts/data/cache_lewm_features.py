#!/usr/bin/env python3
"""Cache frozen official LeWorldModel visual features for CoWAM groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cowam.learned.lewm_encoder import cache_dataset_features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lewm-code-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    manifest = cache_dataset_features(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        lewm_code_root=args.lewm_code_root,
        device=device,
    )
    manifest["ok"] = bool(
        manifest["group_count"] > 0
        and manifest["feature_dim"] > 0
        and manifest["encoder_frozen"]
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.report)
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
