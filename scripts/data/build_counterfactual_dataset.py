#!/usr/bin/env python3
"""Build the immutable Learned-CoWAM counterfactual dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _seeds(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-seeds", type=_seeds, default=(100003,))
    parser.add_argument("--test-seeds", type=_seeds, default=(100004,))
    args = parser.parse_args()
    sys.path.insert(0, str(args.cowam_root.expanduser().resolve()))

    from cowam.data import build_counterfactual_dataset

    result = build_counterfactual_dataset(
        runs_root=args.runs_root,
        coordination_config=args.coordination_config,
        output_dir=args.output_dir,
        validation_seeds=args.validation_seeds,
        test_seeds=args.test_seeds,
    )
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir),
                "group_count": result.group_count,
                "sample_count": result.sample_count,
                "boundary_pair_count": result.boundary_pair_count,
                "ivji_count": result.ivji_count,
                "duplicate_group_count": result.duplicate_group_count,
                "split_counts": result.split_counts,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
