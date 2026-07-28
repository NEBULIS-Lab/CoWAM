#!/usr/bin/env python3
"""Audit the native mainline OC-CoWAM selector against frozen development rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.learned.opportunity_selector import (  # noqa: E402
    CandidateBounds,
    OpportunityConstraintConfig,
    select_opportunity_candidate,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-rows", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--reference-report-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows_path = args.selection_rows.expanduser().resolve()
    report_path = args.reference_report.expanduser().resolve()
    report_sha256 = _sha256(report_path)
    if report_sha256 != args.reference_report_sha256:
        raise ValueError("Frozen OC-CoWAM report digest mismatch")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    method = report["method"]
    constraints = method["constraint_config"]
    config = OpportunityConstraintConfig(
        max_risk_ucb=float(constraints["max_risk_ucb"]),
        risk_std_weight=float(constraints["risk_std_weight"]),
        aleatoric_weight=float(constraints["aleatoric_weight"]),
        utility_std_weight=float(constraints["utility_std_weight"]),
        progress_weight=float(constraints["progress_weight"]),
        utility_drop_tolerance=float(constraints["utility_drop_tolerance"]),
        intervention_margin=float(
            method["train_calibrated_margins"][
                "rgb+depth+smoothness+temporal_alignment"
            ]
        ),
        min_intervention_utility_lcb=float(
            constraints["min_intervention_utility_lcb"]
        ),
    )

    checked = 0
    exact = 0
    mismatches = []
    for line_number, line in enumerate(
        rows_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        row = json.loads(line)
        if row.get("split") != "validation":
            continue
        audit = row["selection_audits"]["oc_cowam"]
        decision = select_opportunity_candidate(
            np.asarray(audit["candidate_scores"], dtype=np.float64),
            CandidateBounds(
                risk_ucb=np.asarray(audit["risk_ucb"], dtype=np.float64),
                utility_lcb=np.asarray(audit["utility_lcb"], dtype=np.float64),
            ),
            config,
            baseline_index=int(audit["baseline_index"]),
        )
        expected = int(row["selected_indices"]["oc_cowam"])
        checked += 1
        if decision.selected_index == expected and decision.reason == audit["reason"]:
            exact += 1
        else:
            mismatches.append(
                {
                    "line": line_number,
                    "group_id": row["group_id"],
                    "expected_index": expected,
                    "actual_index": decision.selected_index,
                    "expected_reason": audit["reason"],
                    "actual_reason": decision.reason,
                }
            )
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-mainline-adoption-parity-v0.1",
        "selection_rows": str(rows_path),
        "selection_rows_sha256": _sha256(rows_path),
        "reference_report": str(report_path),
        "reference_report_sha256": report_sha256,
        "validation_group_count": checked,
        "exact_selection_and_reason_count": exact,
        "mismatches": mismatches,
        "heldout_accessed": False,
        "ok": checked == 24 and exact == checked,
    }
    _write_json(args.output.expanduser().resolve(), payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
