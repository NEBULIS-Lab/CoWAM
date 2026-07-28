#!/usr/bin/env python3
"""Aggregate the bounded OC-CoWAM intervention-trigger screen."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--failures-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--latex", type=Path, required=True)
    parser.add_argument("--triggers", type=Path, required=True)
    args = parser.parse_args()

    protocol_path = args.protocol.expanduser().resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    authority = protocol["paper_first_screen"]
    development = tuple(authority["development_tasks"])
    split = protocol["seed_protocol"]["discovery"]
    expected = [
        (task, int(split["seed_start_by_task"][task]) + offset)
        for task in development
        for offset in range(int(split["count_per_task"]))
    ]
    runs_root = args.runs_root.expanduser().resolve()
    rows = []
    reasons: Counter[str] = Counter()
    for report_path in sorted(runs_root.glob("*/screen.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        task_seed = (str(report["task"]), int(report["seed"]))
        if task_seed not in expected:
            raise ValueError(f"Unexpected screen report: {task_seed}")
        reason = str(report["selection"]["reason"])
        reasons[reason] += 1
        rows.append(
            {
                "task": task_seed[0],
                "seed": task_seed[1],
                "report": str(report_path),
                "report_sha256": _sha256(report_path),
                "ok": bool(report["ok"]),
                "candidate_count": int(report["candidate_count"]),
                "baseline_candidate_id": report["baseline_candidate_id"],
                "selected_candidate_id": report["selected_candidate_id"],
                "selected_index": int(report["selection"]["selected_index"]),
                "intervention": bool(report["intervention"]),
                "reason": reason,
                "score_margin": float(report["selection"]["score_margin"]),
                "simulator_actions_executed": int(
                    report["simulator_actions_executed"]
                ),
                "oracle_accessed": bool(report["oracle_accessed"]),
                "heldout_accessed": bool(report["heldout_accessed"]),
                "wall_seconds": float(report["wall_seconds"]),
            }
        )
    observed = {(row["task"], row["seed"]) for row in rows}
    missing = [
        {"task": task, "seed": seed}
        for task, seed in expected
        if (task, seed) not in observed
    ]
    failure_rows = [
        {"file": str(path), "line": line}
        for path in sorted(args.failures_root.expanduser().resolve().glob("*.tsv"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    triggers = [
        {"task": row["task"], "seed": row["seed"]}
        for row in rows
        if row["ok"] and row["intervention"]
    ]
    checks = {
        "all_expected_complete": not missing and len(rows) == len(expected),
        "all_reports_ok": bool(rows) and all(row["ok"] for row in rows),
        "all_candidate_counts_four": bool(rows)
        and all(row["candidate_count"] == 4 for row in rows),
        "zero_simulator_actions": bool(rows)
        and all(row["simulator_actions_executed"] == 0 for row in rows),
        "zero_oracle_access": bool(rows)
        and not any(row["oracle_accessed"] for row in rows),
        "zero_heldout_access": bool(rows)
        and not any(row["heldout_accessed"] for row in rows),
        "no_worker_failures": not failure_rows,
    }
    payload: dict[str, Any] = {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-paper-first-intervention-screen-aggregate-v0.1",
        "protocol": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "expected_assignment_count": len(expected),
        "complete_assignment_count": len(rows),
        "intervention_count": len(triggers),
        "intervention_rate": len(triggers) / len(rows) if rows else None,
        "selection_reason_counts": dict(sorted(reasons.items())),
        "triggered_assignments": triggers,
        "missing_assignments": missing,
        "worker_failures": failure_rows,
        "checks": checks,
        "development_only": True,
        "oracle_accessed": False,
        "heldout_accessed": False,
        "rows": rows,
        "ok": all(checks.values()),
    }
    output = args.output.expanduser().resolve()
    _write(output, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _write(
        args.triggers.expanduser().resolve(),
        "".join(f"{row['task']}\t{row['seed']}\n" for row in triggers),
    )

    lines = [
        "# OC-CoWAM Paper-First Intervention Screen",
        "",
        f"- Complete: `{len(rows)}/{len(expected)}`",
        f"- Intervention triggers: `{len(triggers)}`",
        "- Simulator actions: `0`",
        "- Oracle accessed: `false`",
        "- Heldout accessed: `false`",
        "",
        "| Task | Seed | Selected | Intervention | Reason | Margin | Wall (s) |",
        "|---|---:|---:|:---:|---|---:|---:|",
    ]
    for row in sorted(rows, key=lambda value: (value["task"], value["seed"])):
        lines.append(
            f"| `{row['task']}` | {row['seed']} | {row['selected_index']} | "
            f"{'yes' if row['intervention'] else 'no'} | "
            f"`{row['reason']}` | {row['score_margin']:.4f} | "
            f"{row['wall_seconds']:.1f} |"
        )
    _write(args.markdown.expanduser().resolve(), "\n".join(lines) + "\n")

    latex = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Task & Seeds & Triggers & Trigger rate & Failures \\",
        r"\midrule",
    ]
    for task in development:
        task_rows = [row for row in rows if row["task"] == task]
        task_triggers = sum(row["intervention"] for row in task_rows)
        rate = task_triggers / len(task_rows) if task_rows else 0.0
        display_task = task.replace("_", r"\_")
        latex.append(
            f"{display_task} & {len(task_rows)} & "
            f"{task_triggers} & {rate:.2f} & "
            f"{sum(not row['ok'] for row in task_rows)} \\\\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    _write(args.latex.expanduser().resolve(), "\n".join(latex) + "\n")
    print(
        json.dumps(
            {
                "complete": len(rows),
                "expected": len(expected),
                "triggers": len(triggers),
                "ok": payload["ok"],
            },
            indent=2,
        )
    )
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
