#!/usr/bin/env python3
"""Cache frozen LeWM RGB/depth features for a v0.3.1 X-WAM dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cowam.learned.xwam_features import cache_v031_xwam_features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lewm-code-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--normalization-source", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    manifest = cache_v031_xwam_features(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        lewm_code_root=args.lewm_code_root,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        normalization_source=args.normalization_source,
    )
    payload = {**manifest, "ok": True}
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
