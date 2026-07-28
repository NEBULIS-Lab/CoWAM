#!/usr/bin/env python3
"""Aggregate E10-A guided K4/K8 common-carrier reports and apply gates."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.analysis.aggregate_oc_cowam_phase_map import (
    _branch_summary,
    _two_sided_exact_binomial_p_value,
)

BRANCHES = (
    "xwam_top1",
    "xwam_static_collision",
    "xwam_current_action",
    "xwam_future_consensus",
    "xwam_cowam",
    "xwam_oc_cowam",
    "xwam_oc_cowam_guided",
    "xwam_oracle",
)
CANDIDATE_COUNTS = (4, 8)


def aggregate_guided_headroom_reports(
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

    all_rows_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    stage_rows_by_k: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    trajectory_interventions: dict[
        tuple[str, int, int], Counter[str]
    ] = defaultdict(Counter)
    task_order = []
    for row in matrix["assignments"]:
        task = str(row["task"])
        if task not in task_order:
            task_order.append(task)
    task_headroom = {
        task: {
            "observed_decision_count": 0,
            "k4_union_opportunity_count": 0,
            "k8_union_opportunity_count": 0,
            "guidance_added_union_opportunity_count": 0,
            "guidance_added_task_success_opportunity_count": 0,
            "guidance_added_coordination_opportunity_count": 0,
            "guidance_added_material_progress_count": 0,
            "guidance_added_opportunity_cluster_count": 0,
        }
        for task in task_order
    }
    added_clusters: set[tuple[str, int]] = set()
    added_tasks: set[str] = set()
    task_added_clusters: dict[str, set[tuple[str, int]]] = defaultdict(set)
    total_rollouts = 0
    total_candidate_failures = 0
    total_guided_rollouts = 0
    total_guided_failures = 0
    for report in complete_reports:
        task = str(report["task"])
        seed = int(report["seed"])
        total_rollouts += int(report["oracle_candidate_rollout_count"])
        total_candidate_failures += int(
            report["oracle_candidate_execution_failure_count"]
        )
        total_guided_rollouts += int(report["guided_candidate_rollout_count"])
        total_guided_failures += int(
            report["guided_candidate_execution_failure_count"]
        )
        for replan in report["replans"]:
            stage = int(replan["decision_stage"])
            task_headroom[task]["observed_decision_count"] += 1
            if replan["opportunity_by_k"]["4"]["union"]:
                task_headroom[task]["k4_union_opportunity_count"] += 1
            if replan["opportunity_by_k"]["8"]["union"]:
                task_headroom[task]["k8_union_opportunity_count"] += 1
            added = replan["guidance_added"]
            if added["union"]:
                task_headroom[task][
                    "guidance_added_union_opportunity_count"
                ] += 1
                added_clusters.add((task, seed))
                added_tasks.add(task)
                task_added_clusters[task].add((task, seed))
            if added["task_success"]:
                task_headroom[task][
                    "guidance_added_task_success_opportunity_count"
                ] += 1
            if added["coordination"]:
                task_headroom[task][
                    "guidance_added_coordination_opportunity_count"
                ] += 1
            if added["material_progress"]:
                task_headroom[task][
                    "guidance_added_material_progress_count"
                ] += 1
            for count in CANDIDATE_COUNTS:
                for row in replan["rows_by_k"][str(count)]:
                    enriched = {
                        **row,
                        "task": task,
                        "seed": seed,
                        "decision_stage": stage,
                        "candidate_count": count,
                    }
                    all_rows_by_k[count].append(enriched)
                    stage_rows_by_k[(count, stage)].append(enriched)
                    if row["intervention"]:
                        trajectory_interventions[(task, seed, count)][
                            row["branch"]
                        ] += 1
    for task, clusters in task_added_clusters.items():
        task_headroom[task][
            "guidance_added_opportunity_cluster_count"
        ] = len(clusters)
    for task in task_headroom:
        task_headroom[task]["engineering_complete_trajectory_count"] = sum(
            str(report["task"]) == task for report in complete_reports
        )

    branches_by_k = {
        str(count): {
            branch: _branch_summary(
                [
                    row
                    for row in all_rows_by_k[count]
                    if row["branch"] == branch
                ]
            )
            for branch in BRANCHES
        }
        for count in CANDIDATE_COUNTS
    }
    directions = {"positive": 0, "negative": 0, "tie": 0}
    for task, seed in sorted(expected):
        difference = (
            trajectory_interventions[(task, seed, 8)]["xwam_future_consensus"]
            - trajectory_interventions[(task, seed, 8)][
                "xwam_oc_cowam_guided"
            ]
        )
        directions[
            "positive"
            if difference > 0
            else "negative"
            if difference < 0
            else "tie"
        ] += 1
    directions["exact_two_sided_p"] = _two_sided_exact_binomial_p_value(
        directions["positive"], directions["negative"]
    )

    candidate_failure_rate = (
        total_candidate_failures / total_rollouts if total_rollouts else None
    )
    guided_success_rate = (
        1.0 - total_guided_failures / total_guided_rollouts
        if total_guided_rollouts
        else None
    )
    engineering_complete = bool(
        not missing
        and not unexpected
        and not duplicates
        and not failures
        and len(complete_reports) == len(expected)
        and not heldout_accessed
    )
    gates = matrix["release_gates"]
    added_count = sum(
        row["guidance_added_union_opportunity_count"]
        for row in task_headroom.values()
    )
    gate_checks = {
        "all_12_trajectories_complete": engineering_complete,
        "candidate_execution_failure_rate": bool(
            candidate_failure_rate is not None
            and candidate_failure_rate
            <= float(gates["maximum_candidate_execution_failure_rate"])
        ),
        "minimum_guidance_added_union_rescue_opportunities": (
            added_count
            >= int(gates["minimum_guidance_added_union_rescue_opportunities"])
        ),
        "minimum_guidance_added_opportunity_tasks": (
            len(added_tasks)
            >= int(gates["minimum_guidance_added_opportunity_tasks"])
        ),
        "minimum_guidance_added_opportunity_task_seed_clusters": (
            len(added_clusters)
            >= int(
                gates[
                    "minimum_guidance_added_opportunity_task_seed_clusters"
                ]
            )
        ),
        "minimum_guided_candidate_execution_success_rate": bool(
            guided_success_rate is not None
            and guided_success_rate
            >= float(gates["minimum_guided_candidate_execution_success_rate"])
        ),
    }
    ranked_tasks = sorted(
        task_order,
        key=lambda task: (
            -task_headroom[task][
                "guidance_added_union_opportunity_count"
            ],
            -task_headroom[task][
                "guidance_added_opportunity_cluster_count"
            ],
            task_order.index(task),
        ),
    )
    selected_tasks = ranked_tasks[
        : int(
            matrix.get("selected_task_count", 3)
        )
    ]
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
        "guided_candidate_rollout_count": total_guided_rollouts,
        "guided_candidate_execution_failure_count": total_guided_failures,
        "guided_candidate_execution_success_rate": guided_success_rate,
        "guidance_added_opportunities": {
            "union_count": added_count,
            "task_success_count": sum(
                row["guidance_added_task_success_opportunity_count"]
                for row in task_headroom.values()
            ),
            "coordination_count": sum(
                row["guidance_added_coordination_opportunity_count"]
                for row in task_headroom.values()
            ),
            "material_progress_count": sum(
                row["guidance_added_material_progress_count"]
                for row in task_headroom.values()
            ),
            "task_count": len(added_tasks),
            "cluster_count": len(added_clusters),
            "tasks": sorted(added_tasks),
        },
        "task_headroom": task_headroom,
        "selected_confirmation_tasks": (
            selected_tasks if all(gate_checks.values()) else []
        ),
        "task_selection_inputs": [
            "guidance_added_union_opportunity_count",
            "guidance_added_opportunity_cluster_count",
            "engineering_completeness",
        ],
        "branches_by_k": branches_by_k,
        "intervention_cluster_direction_k8": directions,
        "by_stage_and_k": {
            f"k{count}::stage-{stage}": {
                branch: _branch_summary(
                    [row for row in rows if row["branch"] == branch]
                )
                for branch in BRANCHES
            }
            for (count, stage), rows in sorted(stage_rows_by_k.items())
        },
        "release_gate": {
            "checks": gate_checks,
            "thresholds": gates,
            "passed": all(gate_checks.values()),
        },
        "development_only": True,
        "claim_boundary": (
            "E10-A diagnoses guidance-expanded proposal headroom. "
            "Independent closed-loop evidence requires a released E10-B."
        ),
        "ok": engineering_complete,
    }


def render_markdown(report: dict[str, Any]) -> str:
    added = report["guidance_added_opportunities"]
    lines = [
        "# E10-A Guidance-Expanded Headroom",
        "",
        f"- Engineering complete: **{report['engineering_complete']}**",
        f"- Trajectories: {report['complete_report_count']}/{report['matrix_assignment_count']}",
        f"- Observed decisions: {report['decision_count']}",
        "- Guidance-added union opportunities: "
        f"{added['union_count']} across {added['task_count']} tasks and "
        f"{added['cluster_count']} trajectory clusters",
        "- Guided candidate execution success: "
        f"{report['guided_candidate_execution_success_rate']}",
        f"- E10-B release gate: **{report['release_gate']['passed']}**",
        "",
        "## Task headroom",
        "",
        "| Task | Decisions | K4 opp. | K8 opp. | Added union | Added clusters | Added progress |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, row in report["task_headroom"].items():
        lines.append(
            f"| {task} | {row['observed_decision_count']} | "
            f"{row['k4_union_opportunity_count']} | "
            f"{row['k8_union_opportunity_count']} | "
            f"{row['guidance_added_union_opportunity_count']} | "
            f"{row['guidance_added_opportunity_cluster_count']} | "
            f"{row['guidance_added_material_progress_count']} |"
        )
    lines.extend(
        (
            "",
            "## K8 selector summary",
            "",
            "| Selector | Interventions | Beneficial | No-effect | Harmful | Rescue recall |",
            "|---|---:|---:|---:|---:|---:|",
        )
    )
    for branch, row in report["branches_by_k"]["8"].items():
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
            "> Progress at delta >= 0.01 is auxiliary and cannot release E10-B.",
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
        for path in sorted(args.runs_root.glob("*__seed-*/guided_headroom.json"))
    ]
    result = aggregate_guided_headroom_reports(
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
