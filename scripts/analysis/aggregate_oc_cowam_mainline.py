#!/usr/bin/env python3
"""Aggregate native OC-CoWAM development and matched closed-loop runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--latex", type=Path, required=True)
    args = parser.parse_args()

    runs_root = args.runs_root.expanduser().resolve()
    reports = sorted(runs_root.glob("*/metrics.json"))
    runs = []
    branch_totals: dict[str, dict[str, int | float]] = defaultdict(
        lambda: defaultdict(int)
    )
    positive_assignments = set()
    failed_cases = []
    for report_path in reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        task = str(report["task"])
        seed = int(report["seed"])
        run_tag = report_path.parent.name.split("__")[-1]
        if report.get("ok") is not True:
            failed_cases.append(str(report_path.parent))
        branch_rows = {}
        for name, branch in report["branches"].items():
            opportunities = int(
                branch.get("oracle_task_success_rescue_opportunity_count", 0)
            )
            coordination_opportunities = int(
                branch.get("oracle_coordination_rescue_opportunity_count", 0)
            )
            if name == "xwam_oc_cowam" and (
                opportunities > 0 or coordination_opportunities > 0
            ):
                positive_assignments.add((task, seed))
            row = {
                "ok": bool(branch.get("ok")),
                "task_success": bool(branch.get("task_success")),
                "interventions": int(branch.get("intervention_count", 0)),
                "task_opportunities": opportunities,
                "coordination_opportunities": coordination_opportunities,
                "task_rescues": int(
                    branch.get("task_success_rescue_retained_count", 0)
                ),
                "coordination_rescues": int(
                    branch.get("coordination_rescue_retained_count", 0)
                ),
                "harms": int(branch.get("harm_count", 0)),
                "selected_invalid": int(branch.get("selected_invalid_count", 0)),
                "replans": int(branch.get("replan_count", 0)),
                "video": branch.get("video"),
                "endpoint_frames": branch.get("endpoint_frames"),
                "media_manifest": branch.get("media_manifest"),
            }
            branch_rows[name] = row
            totals = branch_totals[name]
            totals["run_count"] += 1
            totals["ok_count"] += int(row["ok"])
            totals["task_success_count"] += int(row["task_success"])
            for key in (
                "interventions",
                "task_opportunities",
                "coordination_opportunities",
                "task_rescues",
                "coordination_rescues",
                "harms",
                "selected_invalid",
                "replans",
            ):
                totals[key] += int(row[key])
        runs.append(
            {
                "run_dir": str(report_path.parent),
                "report": str(report_path),
                "report_sha256": _sha256(report_path),
                "task": task,
                "seed": seed,
                "run_tag": run_tag,
                "ok": bool(report.get("ok")),
                "branches": branch_rows,
            }
        )

    totals_payload = {
        name: dict(values) for name, values in sorted(branch_totals.items())
    }
    payload: dict[str, Any] = {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-OC-mainline-development-aggregate-v0.1",
        "runs_root": str(runs_root),
        "report_count": len(reports),
        "complete_run_count": sum(run["ok"] for run in runs),
        "failed_cases": failed_cases,
        "positive_assignments": [
            {"task": task, "seed": seed}
            for task, seed in sorted(positive_assignments)
        ],
        "branch_totals": totals_payload,
        "runs": runs,
        "development_only": True,
        "heldout_accessed": False,
        "ok": bool(reports) and not failed_cases,
    }
    output = args.output.expanduser().resolve()
    _write(output, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "# OC-CoWAM Mainline Development Aggregate",
        "",
        f"- Reports: `{len(reports)}`",
        f"- Complete: `{payload['complete_run_count']}`",
        f"- Positive task-seed opportunities: `{len(positive_assignments)}`",
        "- Held-out accessed: `false`",
        "",
        (
            "| Branch | Runs | Success | Interventions | Task opp. | "
            "Task rescue | Coord. opp. | Coord. rescue | Harm |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in totals_payload.items():
        lines.append(
            f"| `{name}` | {values['run_count']} | "
            f"{values['task_success_count']} | {values['interventions']} | "
            f"{values['task_opportunities']} | {values['task_rescues']} | "
            f"{values['coordination_opportunities']} | "
            f"{values['coordination_rescues']} | {values['harms']} |"
        )
    _write(args.markdown.expanduser().resolve(), "\n".join(lines) + "\n")

    latex = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Method & Runs & Success & Interventions & Rescues & Harms \\",
        r"\midrule",
    ]
    for name, values in totals_payload.items():
        display = name.replace("_", r"\_")
        rescues = max(values["task_rescues"], values["coordination_rescues"])
        latex.append(
            f"{display} & {values['run_count']} & "
            f"{values['task_success_count']} & {values['interventions']} & "
            f"{rescues} & {values['harms']} \\\\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    _write(args.latex.expanduser().resolve(), "\n".join(latex) + "\n")
    summary_keys = (
        "report_count",
        "complete_run_count",
        "positive_assignments",
        "ok",
    )
    print(json.dumps({key: payload[key] for key in summary_keys}, indent=2))
    return 0 if reports else 1


if __name__ == "__main__":
    raise SystemExit(main())
