#!/usr/bin/env python3
"""Close the failed v0.3.2 task-OOD path before evidence consolidation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.evidence_consolidation import finalize_v032_negative  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/evidence_consolidation_v0.1/a20_negative_finalization.json"),
    )
    args = parser.parse_args()
    root = args.repository_root.expanduser().resolve()
    execution = root / "outputs/v031_a13_xwam_uncertainty_parity_v0.1/heldout_a15_execution"
    report = finalize_v032_negative(
        repository_root=root,
        plan_path=root / "project/evidence_consolidation_plan_v1.md",
        parity_path=execution / "a19_dynamic_reserved_full_gpu_parity.json",
        structured_audit_path=execution / "structured_attempt-3_audit.json",
        xwam_audit_path=execution / "xwam_attempt-2_audit.json",
        xwam_attempt3_root=(
            root / "runs/v031_xwam_counterfactual_collection_v05_heldout_a20_attempt3_20260724"
        ),
        matrix_manifest_path=root / "outputs/v032_matrix_31ada2e5_20260724/manifest.json",
        preflight_root=root / "outputs/v032_a21_future_consensus_preflight_v0.1",
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
