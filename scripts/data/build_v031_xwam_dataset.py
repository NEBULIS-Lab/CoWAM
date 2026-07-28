#!/usr/bin/env python3
"""Build the frozen paired X-WAM v0.3.1 dataset."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from cowam.data.v031_xwam import build_v031_xwam_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-heldout", action="store_true")
    parser.add_argument("--normalization-source", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = build_v031_xwam_dataset(
        runs_root=args.runs_root,
        collection_config=args.collection_config,
        output_dir=args.output_dir,
        include_heldout=args.include_heldout,
        normalization_source=args.normalization_source,
    )
    payload = {**asdict(result), "output_dir": str(result.output_dir), "ok": True}
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
