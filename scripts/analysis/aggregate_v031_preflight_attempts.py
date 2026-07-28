#!/usr/bin/env python3
"""Curate complete v0.3.1 preflight attempts before scientific aggregation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cowam.protocol import assignments, load_protocol, protocol_digest
from scripts.analysis.aggregate_v031_preflight import (
    REPORT_SCHEMA_VERSION,
    aggregate_v031_preflight_reports,
    render_markdown,
)


def _attempt_payload(run_dir: Path) -> dict[str, Any]:
    report_path = run_dir / "metrics.json"
    log_path = run_dir / "run.log"
    exit_path = run_dir / "exit_code"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else None
    )
    log_tail = (
        log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
        if log_path.is_file()
        else ""
    )
    if report is not None and report.get("ok") is True:
        status = "candidate_complete"
    elif "OutOfMemoryError" in log_tail or "CUDA out of memory" in log_tail:
        status = "infrastructure_oom"
    elif report is not None:
        status = "framework_failure"
    elif exit_path.is_file():
        status = "interrupted_without_report"
    elif run_dir.exists():
        status = "incomplete_or_running"
    else:
        status = "not_started"
    return {
        "run_dir": str(run_dir),
        "report": str(report_path) if report_path.is_file() else None,
        "exit_code": (
            int(exit_path.read_text(encoding="utf-8").strip())
            if exit_path.is_file()
            else None
        ),
        "status": status,
        "report_payload": report,
    }


def _eligible(
    attempt: dict[str, Any],
    *,
    task: str,
    seed: int,
    expected_digest: str,
    expected_branches: tuple[str, ...],
) -> bool:
    report = attempt["report_payload"]
    return bool(
        attempt["status"] == "candidate_complete"
        and report.get("schema_version") == REPORT_SCHEMA_VERSION
        and report.get("protocol_sha256") == expected_digest
        and report.get("split_role") == "smoke"
        and report.get("task") == task
        and int(report.get("seed", -1)) == seed
        and report.get("full_protocol_executed") is True
        and tuple(report.get("branch_protocol", ())) == expected_branches
        and set(report.get("branches", {})) == set(expected_branches)
        and report.get("framework_acceptance", {}).get("passed") is True
    )


def _link_success(success_root: Path, name: str, source: Path) -> None:
    destination = success_root / name
    target = source.resolve()
    if destination.is_symlink():
        if destination.resolve() == target:
            return
        destination.unlink()
    elif destination.exists():
        raise FileExistsError(f"Refusing to replace preflight success path: {destination}")
    destination.symlink_to(target, target_is_directory=True)


def aggregate_v031_preflight_attempts(
    *,
    protocol_path: Path,
    attempt_roots: list[Path],
    success_root: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    protocol_path = protocol_path.expanduser().resolve()
    attempt_roots = [path.expanduser().resolve() for path in attempt_roots]
    success_root = success_root.expanduser().resolve()
    success_root.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(protocol_path)
    digest = protocol_digest(protocol_path)
    expected_branches = tuple(protocol["branches"])
    rows = []
    selected_reports = []
    missing = []
    status_counts: dict[str, int] = {}
    for assignment in assignments(protocol, "smoke"):
        task = str(assignment.task)
        seed = int(assignment.seed)
        name = f"{task}__seed-{seed}"
        attempts = [_attempt_payload(root / name) for root in attempt_roots]
        selected = next(
            (
                attempt
                for attempt in attempts
                if _eligible(
                    attempt,
                    task=task,
                    seed=seed,
                    expected_digest=digest,
                    expected_branches=expected_branches,
                )
            ),
            None,
        )
        selected_report = selected["report_payload"] if selected is not None else None
        for attempt in attempts:
            if attempt["status"] == "candidate_complete" and not _eligible(
                attempt,
                task=task,
                seed=seed,
                expected_digest=digest,
                expected_branches=expected_branches,
            ):
                attempt["status"] = "incompatible_complete"
            status = str(attempt["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
            attempt.pop("report_payload", None)
        if selected is None:
            missing.append({"task": task, "seed": seed})
        else:
            _link_success(success_root, name, Path(selected["run_dir"]))
            selected_reports.append(selected_report)
        rows.append(
            {
                "task": task,
                "seed": seed,
                "attempts": attempts,
                "selected_run_dir": selected["run_dir"] if selected else None,
            }
        )
    complete = not missing
    scientific = (
        aggregate_v031_preflight_reports(
            selected_reports,
            protocol,
            split_role="smoke",
            expected_protocol_digest=digest,
        )
        if complete
        else None
    )
    payload = {
        "schema_version": "0.3.1",
        "experiment_id": "Learned-CoWAM-v031-preflight-attempt-aggregation",
        "protocol_config": str(protocol_path),
        "protocol_sha256": digest,
        "attempt_roots": [str(path) for path in attempt_roots],
        "success_root": str(success_root),
        "assignment_count": len(rows),
        "accepted_assignment_count": len(rows) - len(missing),
        "missing_assignments": missing,
        "attempt_status_counts": dict(sorted(status_counts.items())),
        "rows": rows,
        "complete": complete,
        "scientific_aggregate_available": scientific is not None,
        "ok": complete,
    }
    return payload, scientific


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--attempt-root", type=Path, action="append", required=True)
    parser.add_argument("--success-root", type=Path, required=True)
    parser.add_argument("--attempt-report", type=Path, required=True)
    parser.add_argument("--aggregate-json", type=Path, required=True)
    parser.add_argument("--aggregate-markdown", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-evidence-gate", action="store_true")
    args = parser.parse_args()
    payload, scientific = aggregate_v031_preflight_attempts(
        protocol_path=args.protocol_config,
        attempt_roots=args.attempt_root,
        success_root=args.success_root,
    )
    args.attempt_report.parent.mkdir(parents=True, exist_ok=True)
    args.attempt_report.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    if scientific is not None:
        args.aggregate_json.parent.mkdir(parents=True, exist_ok=True)
        args.aggregate_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.aggregate_json.write_text(
            json.dumps(scientific, indent=2) + "\n", encoding="utf-8"
        )
        args.aggregate_markdown.write_text(
            render_markdown(scientific), encoding="utf-8"
        )
    print(json.dumps(payload, indent=2))
    if args.require_complete and not payload["complete"]:
        return 1
    if scientific is not None and not scientific["framework_acceptance"]["passed"]:
        return 1
    if (
        args.require_evidence_gate
        and scientific is not None
        and not scientific["pre_scale_evidence_gate"]["passed"]
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
