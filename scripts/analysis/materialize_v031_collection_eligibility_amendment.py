#!/usr/bin/env python3
"""Freeze paired-source collection replacements from label-blind evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows_by_assignment(report: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for row in report.get("rows", ()):
        key = (str(row["task"]), int(row["seed"]))
        if key in rows:
            raise ValueError(f"Duplicate collection aggregate row: {key}")
        rows[key] = row
    return rows


def _clean_expert_failure_count(row: dict[str, Any]) -> int:
    return sum(attempt.get("status") == "expert_failure" for attempt in row.get("attempts", ()))


def materialize_eligibility_amendment(
    *,
    source_collection_path: Path,
    structured_aggregate_path: Path,
    xwam_aggregate_path: Path,
    reserve_audit_path: Path,
) -> dict[str, Any]:
    paths = {
        "source_collection": source_collection_path.expanduser().resolve(),
        "structured_aggregate": structured_aggregate_path.expanduser().resolve(),
        "xwam_aggregate": xwam_aggregate_path.expanduser().resolve(),
        "reserve_audit": reserve_audit_path.expanduser().resolve(),
    }
    source = _load_json(paths["source_collection"])
    structured_report = _load_json(paths["structured_aggregate"])
    xwam_report = _load_json(paths["xwam_aggregate"])
    reserve_audit = _load_json(paths["reserve_audit"])
    for name, report in (
        ("structured", structured_report),
        ("xwam", xwam_report),
    ):
        configured = Path(str(report.get("collection_config", ""))).expanduser()
        if configured.resolve() != paths["source_collection"]:
            raise ValueError(f"{name} aggregate is not bound to the source collection")
    if reserve_audit.get("screen_complete") is not True:
        raise ValueError("All registered feasibility reserve screens must complete")
    if reserve_audit.get("screen_valid") is not True:
        raise ValueError("Feasibility reserve screen failed its audit")
    if reserve_audit.get("method_evidence_eligible") is not False:
        raise ValueError("Reserve audit must be method-evidence ineligible")
    if reserve_audit.get("heldout_accessed") is not False:
        raise ValueError("Reserve audit must not access held-out tasks")

    structured_rows = _rows_by_assignment(structured_report)
    xwam_rows = _rows_by_assignment(xwam_report)
    minimum_failures = 3
    retained: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []
    reserves_by_task = {
        str(task): sorted({int(seed) for seed in seeds})
        for task, seeds in reserve_audit["eligible_reserves_by_task"].items()
    }
    blocked: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for source_row in source["development_assignments"]:
        assignment = deepcopy(source_row)
        task = str(assignment["task"])
        seed = int(assignment["seed"])
        key = (task, seed)
        if key not in structured_rows or key not in xwam_rows:
            raise ValueError(f"Collection aggregates lack original assignment {key}")
        structured_row = structured_rows[key]
        xwam_row = xwam_rows[key]
        structured_ok = structured_row.get("selected_run_dir") is not None
        xwam_ok = xwam_row.get("selected_run_dir") is not None
        failure_counts = {
            "structured": _clean_expert_failure_count(structured_row),
            "xwam": _clean_expert_failure_count(xwam_row),
        }
        evidence = {
            **assignment,
            "structured_accepted": structured_ok,
            "xwam_accepted": xwam_ok,
            "clean_expert_failure_counts": failure_counts,
        }
        if structured_ok and xwam_ok:
            retained.append(
                {
                    **assignment,
                    "structured_selected_run_dir": structured_row["selected_run_dir"],
                    "xwam_selected_run_dir": xwam_row["selected_run_dir"],
                }
            )
            evidence_rows.append({**evidence, "retained": True})
            continue
        exclusion_allowed = max(failure_counts.values()) >= minimum_failures
        if not exclusion_allowed:
            blocked.append(evidence)
            continue
        evidence_rows.append({**evidence, "retained": False})
    if blocked:
        raise ValueError(
            "Eligibility amendment is blocked by assignments without sufficient "
            f"label-blind evidence: {blocked}"
        )

    expected_tasks = [str(row["task"]) for row in source["development_assignments"]]
    replacement_by_original: dict[tuple[str, int], dict[str, Any]] = {}
    for task in dict.fromkeys(expected_tasks):
        task_evidence = [row for row in evidence_rows if row["task"] == task]
        retained_rows = [row for row in task_evidence if row["retained"]]
        missing_rows = [row for row in task_evidence if not row["retained"]]
        remaining = list(missing_rows)
        final_splits = {str(row["dataset_split"]) for row in retained_rows}
        eligible_reserves = reserves_by_task.get(task, [])
        selected_for_task = 0
        for rank, reserve_seed in enumerate(eligible_reserves, start=1):
            if not remaining or len(retained_rows) + selected_for_task >= 3:
                break
            absent_splits = {"train", "validation"} - final_splits
            selected = next(
                (row for row in remaining if str(row["dataset_split"]) in absent_splits),
                remaining[0],
            )
            remaining.remove(selected)
            replacement = {
                "task": task,
                "seed": reserve_seed,
                "dataset_split": selected["dataset_split"],
            }
            key = (task, int(selected["seed"]))
            replacement_by_original[key] = replacement
            replacements.append(
                {
                    **replacement,
                    "replaces_seed": int(selected["seed"]),
                    "selection_rank_within_task": rank,
                }
            )
            selected_for_task += 1
            final_splits.add(str(selected["dataset_split"]))
        final_count = len(retained_rows) + selected_for_task
        if final_count < 2 or final_splits != {"train", "validation"}:
            raise ValueError(
                f"Task {task!r} cannot satisfy the hard two-assignment train/validation minimum"
            )
        for missing in missing_rows:
            replacement = replacement_by_original.get((task, int(missing["seed"])))
            exclusions.append(
                {
                    **{name: value for name, value in missing.items() if name != "retained"},
                    "minimum_required_clean_expert_failures": minimum_failures,
                    "replacement_seed": replacement["seed"] if replacement else None,
                    "omitted_under_hard_minimum": replacement is None,
                }
            )

    final_assignments: list[dict[str, Any]] = []
    for source_row in source["development_assignments"]:
        key = (str(source_row["task"]), int(source_row["seed"]))
        evidence = next(row for row in evidence_rows if (str(row["task"]), int(row["seed"])) == key)
        if evidence["retained"]:
            final_assignments.append(deepcopy(source_row))
        elif key in replacement_by_original:
            final_assignments.append(replacement_by_original[key])

    payload = deepcopy(source)
    payload["schema_version"] = "0.3.0-eligibility-amendment"
    payload["development_assignments"] = final_assignments
    payload["expected_state_counts"] = {
        **source["expected_state_counts"],
        "development": 4 * len(final_assignments),
        "total_after_unlock": 4 * (len(final_assignments) + len(source["heldout_assignments"])),
    }
    payload["eligibility_amendment"] = {
        "amendment_id": "Learned-CoWAM-v0.3.1-paired-collection-eligibility-v0.3",
        "authority": "project/pre_scale_gap_closure_plan_v10.md",
        "source_collection_config": str(paths["source_collection"]),
        "source_collection_config_sha256": _sha256(paths["source_collection"]),
        "structured_attempt_aggregate": str(paths["structured_aggregate"]),
        "structured_attempt_aggregate_sha256": _sha256(paths["structured_aggregate"]),
        "xwam_attempt_aggregate": str(paths["xwam_aggregate"]),
        "xwam_attempt_aggregate_sha256": _sha256(paths["xwam_aggregate"]),
        "reserve_feasibility_audit": str(paths["reserve_audit"]),
        "reserve_feasibility_audit_sha256": _sha256(paths["reserve_audit"]),
        "selection_frozen_before_replacement_collection": True,
        "method_evidence_used_for_selection": False,
        "heldout_accessed": False,
        "minimum_clean_expert_failures_for_exclusion": minimum_failures,
        "replacement_selection": (
            "ascending_registered_feasible_seed_order_with_split_preserving_hard_minimum"
        ),
        "retained_original_assignments": retained,
        "excluded_original_assignments": exclusions,
        "replacement_assignments": replacements,
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-collection", type=Path, required=True)
    parser.add_argument("--structured-aggregate", type=Path, required=True)
    parser.add_argument("--xwam-aggregate", type=Path, required=True)
    parser.add_argument("--reserve-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite eligibility amendment: {output}")
    payload = materialize_eligibility_amendment(
        source_collection_path=args.source_collection,
        structured_aggregate_path=args.structured_aggregate,
        xwam_aggregate_path=args.xwam_aggregate,
        reserve_audit_path=args.reserve_audit,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["eligibility_amendment"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
