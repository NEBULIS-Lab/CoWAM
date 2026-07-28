#!/usr/bin/env python3
"""Aggregate E9-A common-carrier phase-map reports and apply the release gate."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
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


def _rate(count: int, total: int) -> dict[str, int | float | None]:
    return {"count": count, "total": total, "rate": count / total if total else None}


def _two_sided_exact_binomial_p_value(positive: int, negative: int) -> float | None:
    total = positive + negative
    if not total:
        return None
    tail = min(positive, negative)
    probability = 2.0 * sum(
        math.comb(total, count) * (0.5**total) for count in range(tail + 1)
    )
    return min(1.0, probability)


def _row_effect(row: dict[str, Any]) -> tuple[bool, bool, bool]:
    intervention = bool(row["intervention"])
    audit = row["post_selection_oracle_audit"]
    beneficial = bool(
        intervention
        and (
            audit["coordination_rescue_retained"]
            or audit["task_success_rescue_retained"]
        )
    )
    harmful = bool(
        intervention
        and (row["coordination_harm"] or row["task_success_harm"])
    )
    no_effect = intervention and not beneficial and not harmful
    return beneficial, no_effect, harmful


def _branch_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    interventions = sum(bool(row["intervention"]) for row in rows)
    effects = [_row_effect(row) for row in rows]
    beneficial = sum(item[0] for item in effects)
    no_effect = sum(item[1] for item in effects)
    harmful = sum(item[2] for item in effects)
    opportunities = sum(
        bool(row["post_selection_oracle_audit"]["coordination_rescue_opportunity"])
        or bool(row["post_selection_oracle_audit"]["task_success_rescue_opportunity"])
        for row in rows
    )
    rescues = sum(
        bool(row["post_selection_oracle_audit"]["coordination_rescue_retained"])
        or bool(row["post_selection_oracle_audit"]["task_success_rescue_retained"])
        for row in rows
    )
    return {
        "decision_count": len(rows),
        "intervention": _rate(interventions, len(rows)),
        "beneficial_intervention": _rate(beneficial, interventions),
        "no_effect_intervention": _rate(no_effect, interventions),
        "harmful_intervention": _rate(harmful, interventions),
        "horizon_task_success": _rate(
            sum(row["task_success_in_horizon"] is True for row in rows),
            len(rows),
        ),
        "coordination_valid": _rate(
            sum(row["coordination_valid"] is True for row in rows),
            len(rows),
        ),
        "union_rescue_recall": _rate(rescues, opportunities),
    }


def _select_tasks(
    *,
    task_headroom: dict[str, dict[str, int]],
    tie_break_order: list[str],
    selected_count: int,
) -> list[str]:
    order = {task: index for index, task in enumerate(tie_break_order)}
    ranked = sorted(
        task_headroom,
        key=lambda task: (
            -task_headroom[task]["union_opportunity_count"],
            -task_headroom[task]["opportunity_cluster_count"],
            -task_headroom[task]["task_success_rescue_opportunity_count"],
            order[task],
        ),
    )
    return ranked[:selected_count]


def aggregate_phase_map_reports(
    *,
    matrix: dict[str, Any],
    reports: list[dict[str, Any]],
    failures: list[dict[str, Any]],
) -> dict[str, Any]:
    expected = {
        (str(row["task"]), int(row["seed"])) for row in matrix["assignments"]
    }
    report_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    duplicates = []
    for report in reports:
        key = (str(report["task"]), int(report["seed"]))
        if key in report_by_key:
            duplicates.append(key)
        report_by_key[key] = report
    observed = set(report_by_key)
    unexpected = sorted(observed - expected)
    missing = sorted(expected - observed)
    complete_reports = [
        report_by_key[key]
        for key in sorted(expected & observed)
        if report_by_key[key].get("ok")
    ]
    heldout_accessed = any(
        report.get("heldout_accessed") is not False for report in reports
    )
    all_rows: list[dict[str, Any]] = []
    task_stage_rows: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    stage_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    trajectory_interventions: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    opportunity_clusters: set[tuple[str, int]] = set()
    opportunity_tasks: set[str] = set()
    task_headroom = {
        task: {
            "union_opportunity_count": 0,
            "opportunity_cluster_count": 0,
            "task_success_rescue_opportunity_count": 0,
            "coordination_rescue_opportunity_count": 0,
            "observed_decision_count": 0,
        }
        for task in matrix["task_selection"]["tie_break_order"]
    }
    task_opportunity_clusters: dict[str, set[tuple[str, int]]] = defaultdict(set)
    total_rollouts = 0
    total_candidate_failures = 0
    for report in complete_reports:
        task = str(report["task"])
        seed = int(report["seed"])
        total_rollouts += int(report["oracle_candidate_rollout_count"])
        total_candidate_failures += int(
            report["oracle_candidate_execution_failure_count"]
        )
        for replan in report["replans"]:
            stage = int(replan["decision_stage"])
            opportunity = replan["opportunity"]
            task_headroom[task]["observed_decision_count"] += 1
            if opportunity["union"]:
                task_headroom[task]["union_opportunity_count"] += 1
                opportunity_clusters.add((task, seed))
                opportunity_tasks.add(task)
                task_opportunity_clusters[task].add((task, seed))
            if opportunity["task_success"]:
                task_headroom[task]["task_success_rescue_opportunity_count"] += 1
            if opportunity["coordination"]:
                task_headroom[task]["coordination_rescue_opportunity_count"] += 1
            for row in replan["rows"]:
                enriched = {
                    **row,
                    "task": task,
                    "seed": seed,
                    "decision_stage": stage,
                }
                all_rows.append(enriched)
                task_stage_rows[(task, stage)].append(enriched)
                stage_rows[stage].append(enriched)
                if row["intervention"]:
                    trajectory_interventions[(task, seed)][row["branch"]] += 1
    for task, clusters in task_opportunity_clusters.items():
        task_headroom[task]["opportunity_cluster_count"] = len(clusters)

    rows_by_branch = {
        branch: [row for row in all_rows if row["branch"] == branch]
        for branch in BRANCHES
    }
    branch_summaries = {
        branch: _branch_summary(rows) for branch, rows in rows_by_branch.items()
    }
    directions = {"positive": 0, "negative": 0, "tie": 0}
    for key in sorted(expected):
        difference = (
            trajectory_interventions[key]["xwam_future_consensus"]
            - trajectory_interventions[key]["xwam_oc_cowam"]
        )
        directions[
            "positive" if difference > 0 else "negative" if difference < 0 else "tie"
        ] += 1
    directions["exact_two_sided_p"] = _two_sided_exact_binomial_p_value(
        directions["positive"], directions["negative"]
    )
    for task in task_headroom:
        task_headroom[task]["engineering_complete_trajectory_count"] = sum(
            str(report["task"]) == task for report in complete_reports
        )

    gates = matrix["release_gates"]
    candidate_failure_rate = (
        total_candidate_failures / total_rollouts if total_rollouts else None
    )
    engineering_complete = bool(
        not missing
        and not unexpected
        and not duplicates
        and not failures
        and len(complete_reports) == len(expected)
        and not heldout_accessed
    )
    gate_checks = {
        "all_30_trajectories_complete": engineering_complete,
        "candidate_execution_failure_rate": bool(
            candidate_failure_rate is not None
            and candidate_failure_rate
            <= float(gates["maximum_candidate_execution_failure_rate"])
        ),
        "minimum_union_rescue_opportunities": (
            sum(row["union_opportunity_count"] for row in task_headroom.values())
            >= int(gates["minimum_union_rescue_opportunities"])
        ),
        "minimum_opportunity_tasks": len(opportunity_tasks)
        >= int(gates["minimum_opportunity_tasks"]),
        "minimum_opportunity_task_seed_clusters": len(opportunity_clusters)
        >= int(gates["minimum_opportunity_task_seed_clusters"]),
    }
    selected_tasks = _select_tasks(
        task_headroom=task_headroom,
        tie_break_order=list(matrix["task_selection"]["tie_break_order"]),
        selected_count=int(matrix["task_selection"]["selected_task_count"]),
    )
    return {
        "schema_version": "0.1.0",
        "experiment_id": matrix["experiment_id"],
        "stage": matrix["stage"],
        "matrix_assignment_count": len(expected),
        "report_count": len(reports),
        "complete_report_count": len(complete_reports),
        "missing": [list(item) for item in missing],
        "unexpected": [list(item) for item in unexpected],
        "duplicates": [list(item) for item in duplicates],
        "failures": failures,
        "heldout_accessed": heldout_accessed,
        "engineering_complete": engineering_complete,
        "trajectory_count": len(complete_reports),
        "decision_count": sum(
            int(report["replan_count"]) for report in complete_reports
        ),
        "oracle_candidate_rollout_count": total_rollouts,
        "oracle_candidate_execution_failure_count": total_candidate_failures,
        "candidate_execution_failure_rate": candidate_failure_rate,
        "opportunities": {
            "union_count": sum(
                row["union_opportunity_count"] for row in task_headroom.values()
            ),
            "task_success_count": sum(
                row["task_success_rescue_opportunity_count"]
                for row in task_headroom.values()
            ),
            "coordination_count": sum(
                row["coordination_rescue_opportunity_count"]
                for row in task_headroom.values()
            ),
            "task_count": len(opportunity_tasks),
            "cluster_count": len(opportunity_clusters),
            "tasks": sorted(opportunity_tasks),
        },
        "task_headroom": task_headroom,
        "selected_confirmation_tasks": selected_tasks,
        "task_selection_inputs": [
            "union_opportunity_count",
            "opportunity_cluster_count",
            "task_success_rescue_opportunity_count",
            "engineering_completeness",
        ],
        "branches": branch_summaries,
        "intervention_cluster_direction": directions,
        "by_stage": {
            str(stage): {
                branch: _branch_summary(
                    [row for row in rows if row["branch"] == branch]
                )
                for branch in BRANCHES
            }
            for stage, rows in sorted(stage_rows.items())
        },
        "by_task_stage": {
            f"{task}::stage-{stage}": {
                branch: _branch_summary(
                    [row for row in rows if row["branch"] == branch]
                )
                for branch in BRANCHES
            }
            for (task, stage), rows in sorted(task_stage_rows.items())
        },
        "release_gate": {
            "checks": gate_checks,
            "thresholds": gates,
            "passed": all(gate_checks.values()),
        },
        "development_only": True,
        "claim_boundary": (
            "E9-A may select E9-B tasks from Oracle headroom only; "
            "it is not independent closed-loop evidence."
        ),
        "ok": engineering_complete,
    }


def render_markdown(report: dict[str, Any]) -> str:
    opportunities = report["opportunities"]
    lines = [
        "# E9-A Common-Carrier Phase Map",
        "",
        f"- Engineering complete: **{report['engineering_complete']}**",
        f"- Trajectories: {report['complete_report_count']}/{report['matrix_assignment_count']}",
        f"- Observed decisions: {report['decision_count']}",
        "- Union opportunities: "
        f"{opportunities['union_count']} across {opportunities['task_count']} tasks "
        f"and {opportunities['cluster_count']} trajectory clusters",
        f"- E9-B release gate: **{report['release_gate']['passed']}**",
        "- Deterministically selected tasks: "
        + ", ".join(f"`{task}`" for task in report["selected_confirmation_tasks"]),
        "",
        "## Task headroom",
        "",
        "| Task | Decisions | Union opp. | Opp. clusters | Task-success opp. | Coordination opp. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, row in report["task_headroom"].items():
        lines.append(
            f"| {task} | {row['observed_decision_count']} | "
            f"{row['union_opportunity_count']} | {row['opportunity_cluster_count']} | "
            f"{row['task_success_rescue_opportunity_count']} | "
            f"{row['coordination_rescue_opportunity_count']} |"
        )
    lines.extend(
        (
            "",
            "## Selector summary",
            "",
            "| Selector | Interventions | Beneficial | No-effect | Harmful | Rescue recall |",
            "|---|---:|---:|---:|---:|---:|",
        )
    )
    for branch, row in report["branches"].items():
        recall = row["union_rescue_recall"]["rate"]
        lines.append(
            f"| {branch} | {row['intervention']['count']} | "
            f"{row['beneficial_intervention']['count']} | "
            f"{row['no_effect_intervention']['count']} | "
            f"{row['harmful_intervention']['count']} | "
            f"{'n/a' if recall is None else f'{recall:.3f}'} |"
        )
    lines.extend(
        (
            "",
            "> Task selection uses only Oracle headroom and engineering completeness. "
            "Selector performance is excluded from selection.",
            "",
        )
    )
    return "\n".join(lines)


def _load_failures(path: Path) -> list[dict[str, Any]]:
    failures = []
    if not path.exists():
        return failures
    for failure_file in sorted(path.glob("*.tsv")):
        for line in failure_file.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) >= 2:
                failures.append(
                    {
                        "task": fields[0],
                        "seed": int(fields[1]),
                        "gpu": fields[2] if len(fields) > 2 else None,
                        "source": str(failure_file),
                    }
                )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--failures-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.runs_root.glob("*__seed-*/phase_map.json"))
    ]
    result = aggregate_phase_map_reports(
        matrix=matrix,
        reports=reports,
        failures=_load_failures(args.failures_root),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["engineering_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
