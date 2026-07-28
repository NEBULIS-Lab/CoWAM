#!/usr/bin/env python3
"""Audit short-horizon progress headroom in complete E9 Oracle batches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _quantiles(values: np.ndarray) -> dict[str, float]:
    levels = {
        "minimum": 0.0,
        "q01": 0.01,
        "q05": 0.05,
        "q25": 0.25,
        "median": 0.5,
        "q75": 0.75,
        "q95": 0.95,
        "q99": 0.99,
        "maximum": 1.0,
    }
    return {
        name: float(np.quantile(values, level))
        for name, level in levels.items()
    }


def audit_progress(
    runs_root: Path,
    *,
    expected_decisions: int,
    expected_candidates: int,
    minimum_progress_delta: float,
) -> dict[str, Any]:
    paths = sorted(runs_root.glob("*/artifacts/replans/replan-*/oracle_labels.json"))
    if len(paths) != expected_decisions:
        raise ValueError(
            f"Expected {expected_decisions} Oracle batches, found {len(paths)}"
        )

    all_deltas = []
    top1_deltas = []
    best_safe_deltas = []
    safe_gaps = []
    material_headroom = []
    for path in paths:
        labels = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(labels, list) or len(labels) != expected_candidates:
            raise ValueError(f"Malformed Oracle batch: {path}")
        deltas = np.asarray(
            [float(label["progress_delta"]) for label in labels],
            dtype=np.float64,
        )
        safe = np.asarray(
            [
                bool(label["coordination_valid"])
                and not bool(label.get("terminal_failure", False))
                for label in labels
            ],
            dtype=np.bool_,
        )
        if not safe.any():
            raise ValueError(f"Oracle batch has no safe candidate: {path}")
        top1 = float(deltas[0])
        best_safe = float(deltas[safe].max())
        gap = best_safe - top1
        all_deltas.extend(deltas.tolist())
        top1_deltas.append(top1)
        best_safe_deltas.append(best_safe)
        safe_gaps.append(gap)
        if gap >= minimum_progress_delta:
            material_headroom.append(
                {
                    "oracle_labels": str(path),
                    "oracle_labels_sha256": _sha256(path),
                    "top1_progress_delta": top1,
                    "best_safe_progress_delta": best_safe,
                    "best_safe_minus_top1": gap,
                }
            )

    all_values = np.asarray(all_deltas, dtype=np.float64)
    top1_values = np.asarray(top1_deltas, dtype=np.float64)
    best_safe_values = np.asarray(best_safe_deltas, dtype=np.float64)
    gap_values = np.asarray(safe_gaps, dtype=np.float64)
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-E9-short-horizon-progress-audit-v0.1",
        "source_runs_root": str(runs_root),
        "decision_count": len(paths),
        "candidate_count_per_decision": expected_candidates,
        "candidate_label_count": len(all_values),
        "minimum_material_progress_delta": minimum_progress_delta,
        "all_candidate_progress_delta": {
            "quantiles": _quantiles(all_values),
            "positive_raw_count": int(np.count_nonzero(all_values > 0.0)),
            "negative_raw_count": int(np.count_nonzero(all_values < 0.0)),
            "at_least_material_threshold_count": int(
                np.count_nonzero(all_values >= minimum_progress_delta)
            ),
        },
        "policy_top1_progress_delta": {
            "quantiles": _quantiles(top1_values),
        },
        "best_safe_progress_delta": {
            "quantiles": _quantiles(best_safe_values),
        },
        "best_safe_minus_top1": {
            "quantiles": _quantiles(gap_values),
            "material_headroom_decision_count": len(material_headroom),
            "material_headroom_rate": len(material_headroom) / len(paths),
        },
        "material_headroom_decisions": material_headroom,
        "claim_boundary": (
            "Auxiliary diagnostic only. Progress differences below the frozen "
            "coordination labeler's 0.01 object-progress threshold are not "
            "treated as scientific headroom."
        ),
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-decisions", type=int, default=120)
    parser.add_argument("--expected-candidates", type=int, default=4)
    parser.add_argument("--minimum-progress-delta", type=float, default=0.01)
    args = parser.parse_args()

    result = audit_progress(
        args.runs_root.expanduser().resolve(),
        expected_decisions=args.expected_decisions,
        expected_candidates=args.expected_candidates,
        minimum_progress_delta=args.minimum_progress_delta,
    )
    report = args.report.expanduser().resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
