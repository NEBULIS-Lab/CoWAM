#!/usr/bin/env python3
"""Aggregate the preregistered v0.3 model-independent task screen."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.protocol import assignments, load_protocol, protocol_digest  # noqa: E402

RESULT_PATTERN = re.compile(r"^(PASS|FAIL)\s+(\S+)\s+(\d+)(?:\s+.*)?$")


def _load_reports(run_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    reports = {}
    for path in sorted(run_root.glob("*__seed-*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["report_path"] = str(path)
        reports[(str(payload["task"]), int(payload["seed"]))] = payload
    return reports


def _load_worker_outcomes(paths: list[Path]) -> dict[tuple[str, int], str]:
    outcomes = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            match = RESULT_PATTERN.match(line)
            if match is None:
                continue
            status, task, seed = match.groups()
            key = (task, int(seed))
            if key in outcomes:
                raise ValueError(f"Duplicate screen outcome for {key}")
            outcomes[key] = status.lower()
    return outcomes


def _failure_excerpt(run_root: Path, task: str, seed: int) -> list[str]:
    path = run_root / f"{task}__seed-{seed}" / "run.log"
    if not path.is_file():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    return lines[-8:]


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# CoWAM v0.3 Model-independent Task Screen",
        "",
        f"- Protocol SHA-256: `{payload['protocol_sha256']}`",
        f"- Attempts: {payload['attempt_count']}",
        f"- Passed: {payload['pass_count']}",
        f"- Failed: {payload['fail_count']}",
        f"- Missing reports: {payload['missing_report_count']}",
        "",
        "| Task | Pass | Fail | Replacement trigger | Media QA reports |",
        "|---|---:|---:|---|---:|",
    ]
    for row in payload["tasks"]:
        lines.append(
            f"| `{row['task']}` | {row['pass_count']} | {row['fail_count']} | "
            f"{str(row['replacement_triggered']).lower()} | {row['media_qa_pass_count']} |"
        )
    lines.extend(
        (
            "",
            "Replacement is triggered only by three model-independent expert failures; "
            "method outcomes were not inspected.",
            "",
        )
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--worker-log", type=Path, nargs="+", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol_config)
    expected = assignments(protocol, "screen")
    reports = _load_reports(args.run_root)
    outcomes = _load_worker_outcomes(args.worker_log)
    expected_keys = {(item.task, item.seed) for item in expected}
    if set(outcomes) != expected_keys:
        missing = sorted(expected_keys - set(outcomes))
        extra = sorted(set(outcomes) - expected_keys)
        raise ValueError(f"Worker outcomes mismatch: missing={missing}, extra={extra}")

    rows = []
    for item in expected:
        key = (item.task, item.seed)
        report = reports.get(key)
        rows.append(
            {
                "task": item.task,
                "seed": item.seed,
                "status": outcomes[key],
                "report_path": report.get("report_path") if report else None,
                "planner_success": report.get("planner_success") if report else None,
                "final_progress": report.get("final_progress") if report else None,
                "media_qa": report.get("checks", {}).get("media_qa") if report else None,
                "failure_excerpt": (
                    _failure_excerpt(args.run_root, item.task, item.seed)
                    if outcomes[key] == "fail"
                    else []
                ),
            }
        )

    task_rows = []
    for task in protocol["tasks"]:
        selected = [row for row in rows if row["task"] == task]
        counts = Counter(row["status"] for row in selected)
        task_rows.append(
            {
                "task": task,
                "pass_count": counts["pass"],
                "fail_count": counts["fail"],
                "replacement_triggered": counts["fail"] == 3,
                "report_count": sum(row["report_path"] is not None for row in selected),
                "media_qa_pass_count": sum(row["media_qa"] is True for row in selected),
            }
        )

    payload = {
        "schema_version": "0.1.0",
        "protocol_config": str(args.protocol_config.resolve()),
        "protocol_sha256": protocol_digest(args.protocol_config),
        "run_root": str(args.run_root.resolve()),
        "attempt_count": len(rows),
        "pass_count": sum(row["status"] == "pass" for row in rows),
        "fail_count": sum(row["status"] == "fail" for row in rows),
        "missing_report_count": sum(row["report_path"] is None for row in rows),
        "all_reported_media_qa_passed": all(
            row["media_qa"] is True for row in rows if row["report_path"] is not None
        ),
        "replacement_tasks": [
            row["task"] for row in task_rows if row["replacement_triggered"]
        ],
        "tasks": task_rows,
        "assignments": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
