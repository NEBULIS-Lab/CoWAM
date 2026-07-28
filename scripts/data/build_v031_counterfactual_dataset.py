#!/usr/bin/env python3
"""Build the registered task-agnostic v0.3.1 counterfactual dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cowam.data.v031_counterfactual import build_v031_counterfactual_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--include-heldout",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--normalization-source", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = build_v031_counterfactual_dataset(
        runs_root=args.runs_root,
        coordination_config=args.coordination_config,
        collection_config=args.collection_config,
        output_dir=args.output_dir,
        include_heldout=args.include_heldout,
        normalization_source=args.normalization_source,
    )
    payload = {
        "schema_version": "0.1.0",
        "dataset_dir": str(result.output_dir),
        "group_count": result.group_count,
        "sample_count": result.sample_count,
        "boundary_pair_count": result.boundary_pair_count,
        "ivji_count": result.ivji_count,
        "duplicate_group_count": result.duplicate_group_count,
        "split_counts": dict(result.split_counts),
        "heldout_included": args.include_heldout,
        "ok": result.group_count > 0 and result.sample_count > 0,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.report)
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
