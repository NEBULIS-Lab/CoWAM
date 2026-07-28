#!/usr/bin/env python3
"""Aggregate the frozen v0.3 reserve screen without outcome cherry-picking."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

RESULT_PATTERN = re.compile(
    r"^(?P<status>PASS|FAIL|SKIP)\s+(?P<task>\S+)\s+(?P<seed>\d+)"
    r"(?:\s+(?P<detail>.*))?$"
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _expected_assignments(registry: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (str(row["task"]), int(seed))
        for row in registry["tasks"]
        for seed in row["seeds"]
    ]


def _worker_outcomes(paths: list[Path]) -> dict[tuple[str, int], str]:
    outcomes: dict[tuple[str, int], str] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            match = RESULT_PATTERN.match(line)
            if match is None:
                continue
            status = match.group("status").lower()
            detail = match.group("detail") or ""
            if status == "skip":
                status = "pass" if detail == "complete" else "fail"
            key = (match.group("task"), int(match.group("seed")))
            previous = outcomes.get(key)
            if previous is not None and previous != status:
                raise ValueError(f"Conflicting worker outcomes for {key}: {previous}/{status}")
            outcomes[key] = status
    return outcomes


def _report_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    report = _load_json(path)
    checks = report.get("checks", {})
    return {
        "report_path": str(path.resolve()),
        "ok": report.get("ok") is True,
        "planner_success": report.get("planner_success") is True,
        "expert_success": checks.get("expert_success") is True,
        "both_arms_moved": checks.get("both_arms_moved") is True,
        "four_camera_media": (
            checks.get("native_camera_shapes") is True
            and checks.get("media_qa") is True
            and len(report.get("camera_shapes", {})) == 4
        ),
        "snapshot_restored": (
            checks.get("snapshot_state_restored") is True
            and checks.get("snapshot_cameras_restored") is True
        ),
        "expert_error_type": (report.get("expert_error") or {}).get("type"),
        "wall_seconds": report.get("wall_seconds"),
    }


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# CoWAM v0.3 Reserve Promotion Audit",
        "",
        f"- Screen ID: `{payload['screen_id']}`",
        f"- Expected attempts: {payload['expected_attempt_count']}",
        f"- Completed outcomes: {payload['completed_outcome_count']}",
        f"- Written reports: {payload['report_count']}",
        f"- Automated prequalified tasks: {payload['prequalified_count']}",
        f"- Required replacements: {payload['required_replacements']}",
        f"- Screen sufficient: `{str(payload['screen_sufficient']).lower()}`",
        "",
        "| Order | Task | Expert success | Reports | Both arms on success | "
        "Four-camera QA | Prequalified |",
        "|---:|---|---:|---:|---|---|---|",
    ]
    for row in payload["tasks"]:
        lines.append(
            f"| {row['reserve_order']} | `{row['task']}` | "
            f"{row['expert_success_count']}/{row['expected_attempt_count']} | "
            f"{row['report_count']} | "
            f"{str(row['successful_attempts_have_dual_arm_motion']).lower()} | "
            f"{str(row['successful_attempts_have_four_camera_media']).lower()} | "
            f"{str(row['automated_prequalified']).lower()} |"
        )
    lines.extend(("", "## Frozen-order prequalification", ""))
    if payload["prequalified_tasks"]:
        for index, task in enumerate(payload["prequalified_tasks"], start=1):
            lines.append(f"{index}. `{task}`")
    else:
        lines.append("No task has prequalified yet.")
    lines.extend(
        (
            "",
            "Automated prequalification is not final promotion. Final promotion also requires "
            "the preregistered visual dual-arm-role audit and a versioned "
            "progress/coordination contract.",
            "",
        )
    )
    return "\n".join(lines)


def aggregate(
    registry_path: Path,
    run_root: Path,
    worker_logs: list[Path],
) -> dict[str, Any]:
    registry = _load_json(registry_path)
    expected = _expected_assignments(registry)
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise ValueError("Reserve registry contains duplicate task/seed assignments")

    outcomes = _worker_outcomes(worker_logs)
    extra_outcomes = sorted(set(outcomes) - expected_set)
    if extra_outcomes:
        raise ValueError(f"Worker logs contain unregistered outcomes: {extra_outcomes}")

    assignment_rows: list[dict[str, Any]] = []
    for task, seed in expected:
        report_path = run_root / f"{task}__seed-{seed}" / "metrics.json"
        assignment_rows.append(
            {
                "task": task,
                "seed": seed,
                "worker_outcome": outcomes.get((task, seed)),
                "report": _report_summary(report_path),
            }
        )

    rule = registry["promotion_rule"]
    required_attempts = int(rule["required_attempts_per_task"])
    minimum_successes = int(rule["minimum_expert_successes"])
    task_rows: list[dict[str, Any]] = []
    for task_spec in registry["tasks"]:
        task = str(task_spec["task"])
        selected = [row for row in assignment_rows if row["task"] == task]
        reports = [row["report"] for row in selected if row["report"] is not None]
        successful = [report for report in reports if report["expert_success"]]
        valid_successful = [
            report
            for report in successful
            if report["both_arms_moved"]
            and report["four_camera_media"]
            and report["snapshot_restored"]
        ]
        complete = len(selected) == required_attempts and all(
            row["worker_outcome"] in {"pass", "fail"} and row["report"] is not None
            for row in selected
        )
        dual_arm_ok = any(report["both_arms_moved"] for report in successful)
        media_ok = any(report["four_camera_media"] for report in successful)
        snapshot_ok = all(report["snapshot_restored"] for report in reports)
        prequalified = (
            complete
            and len(valid_successful) >= minimum_successes
        )
        task_rows.append(
            {
                "reserve_order": int(task_spec["reserve_order"]),
                "task": task,
                "family": task_spec["family"],
                "expected_attempt_count": len(selected),
                "completed_outcome_count": sum(
                    row["worker_outcome"] in {"pass", "fail"} for row in selected
                ),
                "report_count": len(reports),
                "expert_success_count": len(successful),
                "valid_success_count": len(valid_successful),
                "successful_attempts_have_dual_arm_motion": dual_arm_ok,
                "successful_attempts_have_four_camera_media": media_ok,
                "all_reports_restore_snapshot": snapshot_ok,
                "automated_prequalified": prequalified,
            }
        )

    task_rows.sort(key=lambda row: row["reserve_order"])
    required_replacements = int(rule["required_replacements"])
    all_prequalified = [row["task"] for row in task_rows if row["automated_prequalified"]]
    prequalified = all_prequalified[:required_replacements]
    return {
        "schema_version": "0.1.0",
        "screen_id": registry["screen_id"],
        "registry_path": str(registry_path.resolve()),
        "run_root": str(run_root.resolve()),
        "selection_frozen_before_outcomes": registry.get(
            "selection_frozen_before_outcomes"
        )
        is True,
        "required_replacements": required_replacements,
        "expected_attempt_count": len(expected),
        "completed_outcome_count": len(outcomes),
        "report_count": sum(row["report"] is not None for row in assignment_rows),
        "missing_outcomes": [
            {"task": task, "seed": seed}
            for task, seed in expected
            if (task, seed) not in outcomes
        ],
        "missing_reports": [
            {"task": row["task"], "seed": row["seed"]}
            for row in assignment_rows
            if row["report"] is None
        ],
        "prequalified_count": len(all_prequalified),
        "prequalified_tasks": prequalified,
        "all_prequalified_tasks": all_prequalified,
        "screen_sufficient": len(prequalified) == required_replacements,
        "tasks": task_rows,
        "assignments": assignment_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve-config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--worker-log", type=Path, nargs="+", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    payload = aggregate(args.reserve_config, args.run_root, args.worker_log)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0 if not payload["missing_outcomes"] and not payload["missing_reports"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
