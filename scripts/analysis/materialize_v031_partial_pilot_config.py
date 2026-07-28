#!/usr/bin/env python3
"""Materialize a non-claim partial config from dual-source accepted assignments."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def _accepted(root: Path) -> set[tuple[str, int]]:
    accepted = set()
    for run_link in root.expanduser().resolve().glob("*__seed-*"):
        report = run_link / "metrics.json"
        if not report.is_file():
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        if payload.get("ok") is True:
            accepted.add((str(payload["task"]), int(payload["seed"])))
    return accepted


def materialize_partial_pilot_config(
    *, collection_path: Path, structured_root: Path, xwam_root: Path
) -> dict[str, Any]:
    collection_path = collection_path.expanduser().resolve()
    structured_root = structured_root.expanduser().resolve()
    xwam_root = xwam_root.expanduser().resolve()
    source = json.loads(collection_path.read_text(encoding="utf-8"))
    common = _accepted(structured_root) & _accepted(xwam_root)
    assignments = [
        row
        for row in source["development_assignments"]
        if (str(row["task"]), int(row["seed"])) in common
    ]
    if not assignments:
        raise ValueError("No common accepted dual-source development assignments")
    split_names = {str(row["dataset_split"]) for row in assignments}
    if not {"train", "validation"} <= split_names:
        raise ValueError("Partial pilot requires common train and validation assignments")

    payload = deepcopy(source)
    payload["schema_version"] = "0.2.0-partial-pilot"
    payload["development_assignments"] = assignments
    payload["heldout_assignments"] = []
    payload["heldout_release"] = "not_present_in_partial_pilot"
    payload["expected_state_counts"] = {
        "development": 4 * len(assignments),
        "heldout_after_unlock": 0,
        "total_after_unlock": 4 * len(assignments),
    }
    payload["partial_pilot"] = {
        "source_collection_config": str(collection_path),
        "structured_success_root": str(structured_root),
        "xwam_success_root": str(xwam_root),
        "selection": "intersection_of_report_ok_assignments_only",
        "assignment_count": len(assignments),
        "heldout_accessed": False,
        "fit_or_threshold_authority": False,
        "claim_eligible": False,
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--structured-root", type=Path, required=True)
    parser.add_argument("--xwam-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite partial pilot config: {output}")
    payload = materialize_partial_pilot_config(
        collection_path=args.collection_config,
        structured_root=args.structured_root,
        xwam_root=args.xwam_root,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["partial_pilot"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
