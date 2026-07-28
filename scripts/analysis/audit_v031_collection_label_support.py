#!/usr/bin/env python3
"""Audit label diversity and reranking opportunities in curated v0.3.1 data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

EVENTS = (
    "collision",
    "synchronization",
    "object_consistency",
    "role_compatibility",
    "irrecoverable",
    "no_progress",
    "coordination_invalid",
    "task_success",
)


def _event_values(label: dict[str, Any]) -> dict[str, bool]:
    return {
        "collision": not bool(label["collision_free"]),
        "synchronization": not bool(label["synchronized"]),
        "object_consistency": not bool(label["object_consistent"]),
        "role_compatibility": not bool(label["role_compatible"]),
        "irrecoverable": not bool(label["recoverable"]),
        "no_progress": not bool(label["progress_made"]),
        "coordination_invalid": not bool(label["coordination_valid"]),
        "task_success": bool(label["task_success"]),
    }


def _source_audit(root: Path, *, expected_candidates: int) -> dict[str, Any]:
    root = root.expanduser().resolve()
    assignments = sorted(
        path for path in root.glob("*__seed-*") if path.is_dir()
    )
    event_counts = Counter()
    failure_modes = Counter()
    task_states = Counter()
    task_candidates = Counter()
    opportunities = Counter()
    errors = []
    state_count = 0
    candidate_count = 0
    for assignment in assignments:
        task = assignment.name.split("__seed-", 1)[0]
        state_paths = sorted(
            (assignment / "artifacts" / "states").glob("decision-*/labels.json")
        )
        if len(state_paths) != 4:
            errors.append(
                f"{assignment.name}: expected four registered states, got {len(state_paths)}"
            )
        for path in state_paths:
            labels = json.loads(path.read_text(encoding="utf-8"))
            if len(labels) != expected_candidates:
                errors.append(
                    f"{path}: expected {expected_candidates} candidates, got {len(labels)}"
                )
                continue
            candidate_ids = [str(label["candidate_id"]) for label in labels]
            if len(candidate_ids) != len(set(candidate_ids)):
                errors.append(f"{path}: duplicate candidate IDs")
                continue
            values = [_event_values(label) for label in labels]
            baseline = values[0]
            state_count += 1
            candidate_count += len(labels)
            task_states[task] += 1
            task_candidates[task] += len(labels)
            for label, row in zip(labels, values, strict=True):
                event_counts.update(name for name, present in row.items() if present)
                failure_modes.update(str(mode) for mode in label["failure_modes"])
            opportunities["coordination_rescue"] += int(
                baseline["coordination_invalid"]
                and any(not row["coordination_invalid"] for row in values)
            )
            opportunities["task_success_rescue"] += int(
                not baseline["task_success"]
                and any(row["task_success"] for row in values)
            )
            opportunities["progress_rescue"] += int(
                baseline["no_progress"]
                and any(not row["no_progress"] for row in values)
            )
            opportunities["coordination_diversity"] += int(
                len({row["coordination_invalid"] for row in values}) > 1
            )
            opportunities["task_success_diversity"] += int(
                len({row["task_success"] for row in values}) > 1
            )
            opportunities["event_diversity"] += int(
                any(len({row[name] for row in values}) > 1 for name in EVENTS)
            )
    return {
        "root": str(root),
        "expected_candidates_per_state": expected_candidates,
        "accepted_assignment_count": len(assignments),
        "state_count": state_count,
        "candidate_count": candidate_count,
        "event_positive_counts": {
            name: int(event_counts[name]) for name in EVENTS
        },
        "failure_mode_counts": dict(sorted(failure_modes.items())),
        "opportunity_state_counts": dict(sorted(opportunities.items())),
        "task_state_counts": dict(sorted(task_states.items())),
        "task_candidate_counts": dict(sorted(task_candidates.items())),
        "errors": errors,
        "ok": not errors and state_count == 4 * len(assignments),
    }


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# v0.3.1 Live Label Support Audit",
        "",
        "| Source | Assignments | States | Candidates | Coord invalid | "
        "Task success | Coord rescue | Success rescue | Event-diverse states |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source in ("structured", "xwam"):
        row = payload[source]
        events = row["event_positive_counts"]
        opportunities = row["opportunity_state_counts"]
        lines.append(
            f"| {source} | {row['accepted_assignment_count']} | "
            f"{row['state_count']} | {row['candidate_count']} | "
            f"{events['coordination_invalid']} | {events['task_success']} | "
            f"{opportunities.get('coordination_rescue', 0)} | "
            f"{opportunities.get('task_success_rescue', 0)} | "
            f"{opportunities.get('event_diversity', 0)} |"
        )
    lines.extend(
        (
            "",
            "This is a live coverage/diversity audit, not a learned-method result. "
            "All accepted assignments are included; failed attempts remain in the "
            "collection aggregation reports.",
            "",
        )
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structured-root", type=Path, required=True)
    parser.add_argument("--xwam-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "v031-live-label-support-audit",
        "structured": _source_audit(args.structured_root, expected_candidates=16),
        "xwam": _source_audit(args.xwam_root, expected_candidates=4),
    }
    payload["ok"] = payload["structured"]["ok"] and payload["xwam"]["ok"]
    report = args.report.expanduser().resolve()
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        markdown = args.markdown.expanduser().resolve()
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
