#!/usr/bin/env python3
"""Aggregate bounded same-pool OC-CoWAM confirmation cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


BRANCHES = (
    "xwam_top1",
    "xwam_static_collision",
    "xwam_current_action",
    "xwam_future_consensus",
    "xwam_cowam",
    "xwam_oc_cowam",
    "xwam_oracle",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--failures-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--latex", type=Path, required=True)
    args = parser.parse_args()

    matrix_path = args.matrix.expanduser().resolve()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    expected = {
        (str(row["task"]), int(row["seed"])): str(row["role"])
        for row in matrix["assignments"]
    }
    runs_root = args.runs_root.expanduser().resolve()
    reports = []
    for report_path in sorted(runs_root.glob("*/confirmation.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        key = (str(report["task"]), int(report["seed"]))
        if key not in expected:
            raise ValueError(f"Unexpected confirmation report: {key}")
        reports.append(
            {
                "task": key[0],
                "seed": key[1],
                "role": expected[key],
                "report": str(report_path),
                "report_sha256": _sha256(report_path),
                "ok": bool(report["ok"]),
                "oracle_seconds": float(report["oracle_seconds"]),
                "oracle_action_steps": int(
                    report["oracle_simulator_action_steps_evaluated"]
                ),
                "oracle_execution_failures": int(
                    report["oracle_candidate_execution_failure_count"]
                ),
                "oracle_batch_count": int(report["oracle_batch_count"]),
                "heldout_accessed": bool(report["heldout_accessed"]),
                "rows": report["rows"],
            }
        )
    observed = {(row["task"], row["seed"]) for row in reports}
    missing = [
        {"task": task, "seed": seed, "role": role}
        for (task, seed), role in expected.items()
        if (task, seed) not in observed
    ]
    failures = [
        {"file": str(path), "line": line}
        for path in sorted(args.failures_root.expanduser().resolve().glob("*.tsv"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]

    branch_summary: dict[str, dict[str, Any]] = {}
    for branch in BRANCHES:
        rows = [
            item
            for report in reports
            if report["ok"]
            for item in report["rows"]
            if item["branch"] == branch
        ]
        branch_summary[branch] = {
            "case_count": len(rows),
            "interventions": sum(bool(row["intervention"]) for row in rows),
            "fallbacks": sum(bool(row["fallback_used"]) for row in rows),
            "coordination_valid": sum(
                row["coordination_valid"] is True for row in rows
            ),
            "task_success_in_horizon": sum(
                row["task_success_in_horizon"] is True for row in rows
            ),
            "coordination_harm": sum(bool(row["coordination_harm"]) for row in rows),
            "task_success_harm": sum(bool(row["task_success_harm"]) for row in rows),
        }

    opportunity_counts: Counter[str] = Counter()
    oc_rescue = Counter()
    for report in reports:
        if not report["ok"]:
            continue
        rows = {row["branch"]: row for row in report["rows"]}
        top1_audit = rows["xwam_top1"]["post_selection_oracle_audit"]
        coordination_opportunity = bool(top1_audit["coordination_rescue_opportunity"])
        task_opportunity = bool(top1_audit["task_success_rescue_opportunity"])
        opportunity_counts["coordination"] += coordination_opportunity
        opportunity_counts["task_success"] += task_opportunity
        oc_audit = rows["xwam_oc_cowam"]["post_selection_oracle_audit"]
        oc_rescue["coordination_retained"] += bool(
            oc_audit["coordination_rescue_retained"]
        )
        oc_rescue["task_success_retained"] += bool(
            oc_audit["task_success_rescue_retained"]
        )

    checks = {
        "all_matrix_cases_complete": (
            not missing and len(reports) == len(expected)
        ),
        "all_reports_ok": bool(reports) and all(row["ok"] for row in reports),
        "no_worker_failures": not failures,
        "one_oracle_batch_per_case": bool(reports)
        and all(row["oracle_batch_count"] == 1 for row in reports),
        "seven_selectors_per_case": bool(reports)
        and all(len(row["rows"]) == len(BRANCHES) for row in reports),
        "zero_heldout_access": bool(reports)
        and not any(row["heldout_accessed"] for row in reports),
    }
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-paper-first-same-pool-confirmation-aggregate-v0.2",
        "matrix": str(matrix_path),
        "matrix_sha256": _sha256(matrix_path),
        "expected_case_count": len(expected),
        "complete_case_count": len(reports),
        "missing_cases": missing,
        "worker_failures": failures,
        "branch_summary": branch_summary,
        "baseline_opportunity_count": dict(opportunity_counts),
        "oc_cowam_rescue_retention_count": dict(oc_rescue),
        "checks": checks,
        "development_only": True,
        "heldout_accessed": False,
        "rows": reports,
        "ok": all(checks.values()),
    }
    output = args.output.expanduser().resolve()
    _write(output, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "# OC-CoWAM Same-Pool Confirmation",
        "",
        f"- Complete: `{len(reports)}/{len(expected)}`",
        f"- Worker failures/timeouts: `{len(failures)}`",
        f"- Coordination opportunities: `{opportunity_counts['coordination']}`",
        f"- Task-success opportunities: `{opportunity_counts['task_success']}`",
        "- Oracle batches: one per completed candidate pool",
        "- Heldout accessed: `false`",
        "",
        "| Selector | Cases | Interventions | Coord. valid | Horizon success | Coord. harm | Task harm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for branch in BRANCHES:
        row = branch_summary[branch]
        lines.append(
            f"| `{branch}` | {row['case_count']} | {row['interventions']} | "
            f"{row['coordination_valid']} | {row['task_success_in_horizon']} | "
            f"{row['coordination_harm']} | {row['task_success_harm']} |"
        )
    _write(args.markdown.expanduser().resolve(), "\n".join(lines) + "\n")

    latex = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Selector & Cases & Int. & Coord. & Success & Harm \\",
        r"\midrule",
    ]
    for branch in BRANCHES:
        row = branch_summary[branch]
        display = branch.replace("_", r"\_")
        harm = row["coordination_harm"] + row["task_success_harm"]
        latex.append(
            f"{display} & {row['case_count']} & {row['interventions']} & "
            f"{row['coordination_valid']} & {row['task_success_in_horizon']} & "
            f"{harm} \\\\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    _write(args.latex.expanduser().resolve(), "\n".join(latex) + "\n")
    print(
        json.dumps(
            {
                "complete": len(reports),
                "expected": len(expected),
                "failures": len(failures),
                "ok": payload["ok"],
            },
            indent=2,
        )
    )
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
