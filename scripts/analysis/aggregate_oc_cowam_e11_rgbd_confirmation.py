#!/usr/bin/env python3
"""Aggregate the frozen prospective E11 RGB-D secondary confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _exact_two_sided_p_value(method_only: int, baseline_only: int) -> float:
    discordant = method_only + baseline_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(method_only, baseline_only) + 1)
    )
    return min(1.0, 2.0 * tail / (2**discordant))


def _rescue_retention(method_rescues: int, baseline_rescues: int) -> float:
    if baseline_rescues == 0:
        return 1.0
    return method_rescues / baseline_rescues


def _row(
    report: dict[str, Any],
    *,
    method: str,
    stratum: str,
) -> dict[str, Any]:
    rows = [
        row
        for row in report["full_evaluation"]["rows"]
        if row["method"] == method and row["stratum"] == stratum
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one {method}/{stratum} row for "
            f"{report['task']}/{report['seed']}, observed {len(rows)}"
        )
    return rows[0]


def _method_summary(cases: list[dict[str, Any]], method: str) -> dict[str, Any]:
    rows = [
        case["rows"][method][stratum]
        for case in cases
        for stratum in ("opportunity_positive", "opportunity_negative")
    ]
    positive_rows = [
        case["rows"][method]["opportunity_positive"]
        for case in cases
        if case["positive_opportunity"]
    ]
    interventions = sum(bool(row["intervention"]) for row in rows)
    harms = sum(bool(row["harmful_intervention"]) for row in rows)
    return {
        "method": method,
        "positive_opportunity_count": len(positive_rows),
        "rescue_count": sum(bool(row["rescue"]) for row in positive_rows),
        "false_intervention_count": sum(
            bool(row["false_intervention"]) for row in rows
        ),
        "harmful_intervention_count": harms,
        "intervention_count": interventions,
        "harmful_intervention_rate": harms / interventions if interventions else 0.0,
    }


def _render_markdown(result: dict[str, Any]) -> str:
    rgbd = result["method_summary"]["rgb_depth"]
    future = result["method_summary"]["future_consensus"]
    lines = [
        "# E11 RGB-D Prospective Secondary Confirmation",
        "",
        f"- Decision: **{result['release_decision']}**",
        f"- Complete confirmation clusters: {result['complete_case_count']}/"
        f"{result['confirmation_assignment_count']}",
        f"- Tasks: {', '.join(result['tasks']) or 'none'}",
        f"- Positive opportunities: {result['positive_opportunity_count']}",
        "",
        "| Method | Rescues | False interventions | Harm | Interventions |",
        "|---|---:|---:|---:|---:|",
        f"| RGB-D | {rgbd['rescue_count']} | "
        f"{rgbd['false_intervention_count']} | "
        f"{rgbd['harmful_intervention_count']} | "
        f"{rgbd['intervention_count']} |",
        f"| Future-Consensus | {future['rescue_count']} | "
        f"{future['false_intervention_count']} | "
        f"{future['harmful_intervention_count']} | "
        f"{future['intervention_count']} |",
        "",
        "## Gates",
        "",
    ]
    for name, gate in result["release_gates"].items():
        lines.append(
            f"- `{name}`: **{'pass' if gate['passed'] else 'fail'}** "
            f"(value={gate['value']}, threshold={gate['threshold']})"
        )
    lines.extend(
        (
            "",
            "This is a prospective secondary confirmation of a predeclared "
            "ablation, not the original E11 primary result, a heldout result, "
            "or a task-success claim.",
            "",
        )
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    authority_path = args.authority.expanduser().resolve()
    matrix_path = args.matrix.expanduser().resolve()
    runs_root = args.runs_root.expanduser().resolve()
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    if _digest(matrix_path) != authority["source_matrix_sha256"]:
        raise ValueError("RGB-D confirmation matrix hash drift")
    if authority["promoted_candidate"] != "rgb_depth":
        raise ValueError("RGB-D confirmation authority names another candidate")

    matrix_assignments = {
        (item["task"], int(item["seed"])): int(item["assignment_index"])
        for item in matrix["assignments"]
    }
    confirmation = [
        (item["task"], int(item["seed"]), int(item["assignment_index"]))
        for item in authority["confirmation_assignments"]
    ]
    if any(
        matrix_assignments.get((task, seed)) != index
        for task, seed, index in confirmation
    ):
        raise ValueError("RGB-D confirmation assignment drift")

    cases = []
    missing = []
    for task, seed, assignment_index in confirmation:
        report_path = runs_root / f"{task}__seed-{seed}" / "metrics.json"
        if not report_path.exists():
            missing.append(
                {"assignment_index": assignment_index, "task": task, "seed": seed}
            )
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        full = report.get("full_evaluation")
        if not report.get("ok") or not full or not full.get("ok"):
            missing.append(
                {"assignment_index": assignment_index, "task": task, "seed": seed}
            )
            continue
        cases.append(
            {
                "assignment_index": assignment_index,
                "task": task,
                "seed": seed,
                "positive_opportunity": bool(full["positive_opportunity"]),
                "negative_baseline_valid": bool(full["negative_baseline_valid"]),
                "rows": {
                    method: {
                        stratum: _row(
                            report,
                            method=method,
                            stratum=stratum,
                        )
                        for stratum in (
                            "opportunity_positive",
                            "opportunity_negative",
                        )
                    }
                    for method in ("rgb_depth", "future_consensus")
                },
            }
        )

    method_summary = {
        method: _method_summary(cases, method)
        for method in ("rgb_depth", "future_consensus")
    }
    rgbd = method_summary["rgb_depth"]
    future = method_summary["future_consensus"]
    future_rescues = int(future["rescue_count"])
    rescue_retention = _rescue_retention(
        int(rgbd["rescue_count"]),
        future_rescues,
    )
    future_false = int(future["false_intervention_count"])
    false_reduction = (
        (future_false - int(rgbd["false_intervention_count"])) / future_false
        if future_false
        else 0.0
    )
    rgbd_only_false = 0
    future_only_false = 0
    for case in cases:
        rgbd_false = any(
            bool(case["rows"]["rgb_depth"][stratum]["false_intervention"])
            for stratum in ("opportunity_positive", "opportunity_negative")
        )
        future_false_case = any(
            bool(case["rows"]["future_consensus"][stratum]["false_intervention"])
            for stratum in ("opportunity_positive", "opportunity_negative")
        )
        rgbd_only_false += int(rgbd_false and not future_false_case)
        future_only_false += int(future_false_case and not rgbd_false)
    false_p = _exact_two_sided_p_value(
        rgbd_only_false,
        future_only_false,
    )

    tasks = sorted({case["task"] for case in cases})
    positive_cases = [case for case in cases if case["positive_opportunity"]]
    positive_tasks = sorted({case["task"] for case in positive_cases})
    thresholds = authority["gates"]
    gates = {
        "engineering_complete": {
            "value": len(cases),
            "threshold": int(
                thresholds["engineering_complete"]["minimum_complete_clusters"]
            ),
            "passed": (
                len(cases)
                >= int(
                    thresholds["engineering_complete"][
                        "minimum_complete_clusters"
                    ]
                )
                and len(tasks)
                >= int(thresholds["engineering_complete"]["minimum_tasks"])
            ),
        },
        "opportunity_support": {
            "value": len(positive_cases),
            "threshold": int(
                thresholds["opportunity_support"]["minimum_positive_clusters"]
            ),
            "passed": (
                len(positive_cases)
                >= int(
                    thresholds["opportunity_support"][
                        "minimum_positive_clusters"
                    ]
                )
                and len(positive_tasks)
                >= int(thresholds["opportunity_support"]["minimum_positive_tasks"])
            ),
        },
        "rescue_retention_vs_future_consensus": {
            "value": rescue_retention,
            "threshold": float(
                thresholds["rescue_retention_vs_future_consensus"][
                    "minimum_ratio"
                ]
            ),
            "passed": rescue_retention
            >= float(
                thresholds["rescue_retention_vs_future_consensus"][
                    "minimum_ratio"
                ]
            ),
        },
        "false_intervention_reduction_vs_future_consensus": {
            "value": false_reduction,
            "threshold": float(
                thresholds["false_intervention_reduction_vs_future_consensus"][
                    "minimum_relative_reduction"
                ]
            ),
            "exact_two_sided_p_value": false_p,
            "passed": (
                false_reduction
                >= float(
                    thresholds[
                        "false_intervention_reduction_vs_future_consensus"
                    ]["minimum_relative_reduction"]
                )
                and future_only_false > rgbd_only_false
                and false_p
                <= float(
                    thresholds[
                        "false_intervention_reduction_vs_future_consensus"
                    ]["exact_paired_alpha"]
                )
            ),
        },
        "harmful_intervention_rate": {
            "value": float(rgbd["harmful_intervention_rate"]),
            "threshold": float(
                thresholds["maximum_harmful_intervention_rate"]
            ),
            "passed": float(rgbd["harmful_intervention_rate"])
            <= float(thresholds["maximum_harmful_intervention_rate"]),
        },
    }
    result = {
        "schema_version": "0.1.0",
        "role": authority["role"],
        "authority": str(authority_path),
        "authority_sha256": _digest(authority_path),
        "matrix": str(matrix_path),
        "matrix_sha256": _digest(matrix_path),
        "runs_root": str(runs_root),
        "confirmation_assignment_count": len(confirmation),
        "complete_case_count": len(cases),
        "missing_or_invalid_assignments": missing,
        "tasks": tasks,
        "positive_opportunity_count": len(positive_cases),
        "positive_tasks": positive_tasks,
        "cases": cases,
        "method_summary": method_summary,
        "rescue_retention_vs_future_consensus": rescue_retention,
        "false_intervention_relative_reduction_vs_future_consensus": (
            false_reduction
        ),
        "false_intervention_cluster_paired_test": {
            "rgbd_only_false": rgbd_only_false,
            "future_consensus_only_false": future_only_false,
            "exact_two_sided_p_value": false_p,
        },
        "release_gates": gates,
        "release_decision": (
            "RGBD-secondary-confirmed"
            if gates and all(gate["passed"] for gate in gates.values())
            else "RGBD-secondary-not-confirmed"
        ),
        "claim_boundary": authority["claim_boundary"],
    }
    _write(args.output.expanduser().resolve(), json.dumps(result, indent=2) + "\n")
    _write(args.markdown.expanduser().resolve(), _render_markdown(result))
    print(
        json.dumps(
            {
                "complete_case_count": result["complete_case_count"],
                "missing_count": len(missing),
                "release_decision": result["release_decision"],
                "release_gates": result["release_gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
