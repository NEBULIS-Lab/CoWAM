#!/usr/bin/env python3
"""Audit all frozen v0.3.1 collection-feasibility reserve screens."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

FORBIDDEN_PATH_TOKENS = (
    "candidate",
    "coordination_label",
    "cowam_score",
    "learned_cowam",
    "oracle_opportunity",
    "predicted_future",
)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_exit_code(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return -1


def _report_checks(report: dict[str, Any]) -> tuple[bool, bool]:
    checks = report.get("checks", {})
    infrastructure_ok = all(
        checks.get(name) is True
        for name in (
            "tracked_fields_present",
            "initial_progress_available",
            "final_progress_available",
            "snapshot_state_restored",
            "snapshot_cameras_restored",
            "native_camera_shapes",
            "media_qa",
            "global_camera_workspace_coverage",
        )
    )
    feasible = infrastructure_ok and checks.get("expert_success") is True
    return infrastructure_ok, feasible


def _forbidden_paths(run_root: Path) -> list[str]:
    if not run_root.exists():
        return []
    return sorted(
        str(path.resolve())
        for path in run_root.rglob("*")
        if path.is_file()
        and any(token in path.name.lower() for token in FORBIDDEN_PATH_TOKENS)
    )


def aggregate(
    *,
    registry_path: Path,
    protocol_path: Path,
    run_root: Path,
) -> dict[str, Any]:
    registry_path = registry_path.expanduser().resolve()
    protocol_path = protocol_path.expanduser().resolve()
    run_root = run_root.expanduser().resolve()
    registry = _load_json(registry_path)
    protocol = _load_json(protocol_path)
    screen = protocol.get("feasibility_screen", {})
    if screen.get("registry_sha256") != _sha256(registry_path):
        raise ValueError("Screen protocol does not bind the current reserve registry")
    if screen.get("method_evidence_eligible") is not False:
        raise ValueError("Reserve screen must be ineligible for method evidence")
    if screen.get("heldout_accessed") is not False:
        raise ValueError("Reserve screen must not access held-out tasks")

    protocol_digest = _sha256(protocol_path)
    assignments: list[dict[str, Any]] = []
    expected_keys: set[tuple[str, int]] = set()
    for task_row in registry["development_tasks"]:
        task = str(task_row["task"])
        for seed_value in task_row["reserve_seeds"]:
            seed = int(seed_value)
            key = (task, seed)
            if key in expected_keys:
                raise ValueError(f"Duplicate reserve assignment: {key}")
            expected_keys.add(key)
            run_dir = run_root / f"{task}__seed-{seed}"
            report_path = run_dir / "metrics.json"
            exit_code = _read_exit_code(run_dir / "exit_code")
            report: dict[str, Any] | None = None
            report_error: str | None = None
            if report_path.is_file():
                try:
                    report = _load_json(report_path)
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    report_error = f"{type(error).__name__}: {error}"

            identity_ok = bool(
                report is not None
                and report.get("task") == task
                and int(report.get("seed", -1)) == seed
                and report.get("protocol_sha256") == protocol_digest
                and report.get("model_independent") is True
                and report.get("official_expert") is True
            )
            infrastructure_ok = False
            feasible = False
            if identity_ok and report is not None:
                infrastructure_ok, feasible = _report_checks(report)
            if exit_code is None:
                status = "pending"
            elif feasible and exit_code == 0 and report is not None and report.get("ok") is True:
                status = "feasible_success"
            elif identity_ok and infrastructure_ok:
                status = "expert_failure"
            else:
                status = "infrastructure_failure"
            assignments.append(
                {
                    "task": task,
                    "seed": seed,
                    "status": status,
                    "exit_code": exit_code,
                    "report_path": str(report_path) if report_path.is_file() else None,
                    "report_error": report_error,
                    "identity_ok": identity_ok,
                    "infrastructure_checks_ok": infrastructure_ok,
                    "expert_error": report.get("expert_error") if report else None,
                    "wall_seconds": report.get("wall_seconds") if report else None,
                }
            )

    extra_dirs: list[str] = []
    if run_root.exists():
        expected_names = {f"{task}__seed-{seed}" for task, seed in expected_keys}
        extra_dirs = sorted(
            path.name
            for path in run_root.iterdir()
            if path.is_dir() and path.name not in expected_names
        )
    task_rows: list[dict[str, Any]] = []
    eligible_reserves: dict[str, list[int]] = {}
    for task_row in registry["development_tasks"]:
        task = str(task_row["task"])
        rows = [item for item in assignments if item["task"] == task]
        eligible = sorted(
            int(item["seed"])
            for item in rows
            if item["status"] == "feasible_success"
        )
        eligible_reserves[task] = eligible
        task_rows.append(
            {
                "task": task,
                "expected_count": len(rows),
                "completed_count": sum(item["status"] != "pending" for item in rows),
                "feasible_success_count": len(eligible),
                "expert_failure_count": sum(
                    item["status"] == "expert_failure" for item in rows
                ),
                "infrastructure_failure_count": sum(
                    item["status"] == "infrastructure_failure" for item in rows
                ),
                "eligible_reserve_seeds_ascending": eligible,
            }
        )

    forbidden_paths = _forbidden_paths(run_root)
    complete = all(item["status"] != "pending" for item in assignments)
    return {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-v0.3.1-collection-feasibility-audit-v0.1",
        "registry_path": str(registry_path),
        "registry_sha256": _sha256(registry_path),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_digest,
        "run_root": str(run_root),
        "method_evidence_eligible": False,
        "heldout_accessed": False,
        "selection_rule": registry["execution_contract"]["replacement_selection"],
        "expected_assignment_count": len(assignments),
        "completed_assignment_count": sum(
            item["status"] != "pending" for item in assignments
        ),
        "screen_complete": complete,
        "screen_valid": complete and not extra_dirs and not forbidden_paths,
        "extra_run_directories": extra_dirs,
        "forbidden_artifact_paths": forbidden_paths,
        "eligible_reserves_by_task": eligible_reserves,
        "tasks": task_rows,
        "assignments": assignments,
    }


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Learned-CoWAM v0.3.1 Collection Feasibility Audit",
        "",
        f"- Complete: `{str(payload['screen_complete']).lower()}`",
        f"- Valid: `{str(payload['screen_valid']).lower()}`",
        "- Completed: "
        f"{payload['completed_assignment_count']}/{payload['expected_assignment_count']}",
        "- Method evidence eligible: `false`",
        "- Held-out accessed: `false`",
        "",
        "| Task | Complete | Feasible | Expert failure | Infrastructure failure | Eligible seeds |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in payload["tasks"]:
        seeds = ", ".join(str(seed) for seed in row["eligible_reserve_seeds_ascending"])
        lines.append(
            f"| `{row['task']}` | {row['completed_count']}/{row['expected_count']} | "
            f"{row['feasible_success_count']} | {row['expert_failure_count']} | "
            f"{row['infrastructure_failure_count']} | {seeds or '-'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    payload = aggregate(
        registry_path=args.registry,
        protocol_path=args.protocol,
        run_root=args.run_root,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0 if payload["screen_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
