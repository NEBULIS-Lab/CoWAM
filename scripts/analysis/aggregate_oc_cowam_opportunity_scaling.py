#!/usr/bin/env python3
"""Aggregate the frozen OC-CoWAM K=4/8/16 opportunity-scaling round."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from cowam.evaluation.paired_stats import (
    binary_pair_counts,
    exact_mcnemar_p_value,
    paired_risk_difference_interval,
)

BRANCHES = (
    "xwam_top1",
    "xwam_static_collision",
    "xwam_current_action",
    "xwam_future_consensus",
    "xwam_cowam",
    "xwam_oc_cowam",
    "xwam_oracle",
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exact_two_sided_sign_p_value(positive: int, negative: int) -> float:
    trials = positive + negative
    if trials == 0:
        return 1.0
    tail = min(positive, negative)
    probability = sum(math.comb(trials, index) for index in range(tail + 1))
    return min(1.0, 2.0 * probability / (2.0**trials))


def _intervention_taxonomy(row: dict[str, Any], baseline: dict[str, Any]) -> str:
    if not row["intervention"]:
        return "abstention"
    selected = (
        bool(row["coordination_valid"]),
        bool(row["task_success_in_horizon"]),
    )
    reference = (
        bool(baseline["coordination_valid"]),
        bool(baseline["task_success_in_horizon"]),
    )
    improvements = sum(lhs and not rhs for lhs, rhs in zip(selected, reference))
    harms = sum(rhs and not lhs for lhs, rhs in zip(selected, reference))
    if harms:
        return "harmful"
    if improvements:
        return "beneficial"
    return "no_effect"


def aggregate_scaling_reports(
    *,
    matrix: dict[str, Any],
    reports: list[dict[str, Any]],
    failures: list[dict[str, str]],
) -> dict[str, Any]:
    expected = {
        (str(row["task"]), int(row["seed"])) for row in matrix["assignments"]
    }
    observed = {(str(row["task"]), int(row["seed"])) for row in reports}
    missing = [
        {"task": task, "seed": seed}
        for task, seed in sorted(expected - observed)
    ]
    unexpected = sorted(observed - expected)
    if unexpected:
        raise ValueError(f"Unexpected opportunity-scaling reports: {unexpected}")
    candidate_counts = tuple(int(value) for value in matrix["candidate_counts"])
    primary_count = int(matrix["primary_candidate_count"])
    scaling: dict[str, Any] = {}
    for count in candidate_counts:
        branch_summary: dict[str, Any] = {}
        opportunity_tasks: set[str] = set()
        opportunity_clusters: set[str] = set()
        opportunity_counts: Counter[str] = Counter()
        oc_retained = Counter()
        for branch in BRANCHES:
            branch_rows = [
                row
                for report in reports
                if report["ok"]
                for row in report["rows_by_k"][str(count)]
                if row["branch"] == branch
            ]
            taxonomy = Counter()
            for report in reports:
                if not report["ok"]:
                    continue
                rows = {
                    row["branch"]: row
                    for row in report["rows_by_k"][str(count)]
                }
                taxonomy[
                    _intervention_taxonomy(rows[branch], rows["xwam_top1"])
                ] += 1
            branch_summary[branch] = {
                "case_count": len(branch_rows),
                "interventions": sum(bool(row["intervention"]) for row in branch_rows),
                "beneficial_interventions": taxonomy["beneficial"],
                "no_effect_interventions": taxonomy["no_effect"],
                "harmful_interventions": taxonomy["harmful"],
                "abstentions": taxonomy["abstention"],
                "coordination_valid": sum(
                    row["coordination_valid"] is True for row in branch_rows
                ),
                "task_success_in_horizon": sum(
                    row["task_success_in_horizon"] is True for row in branch_rows
                ),
                "coordination_harm": sum(
                    bool(row["coordination_harm"]) for row in branch_rows
                ),
                "task_success_harm": sum(
                    bool(row["task_success_harm"]) for row in branch_rows
                ),
            }
            interventions = branch_summary[branch]["interventions"]
            branch_summary[branch]["intervention_precision"] = (
                branch_summary[branch]["beneficial_interventions"] / interventions
                if interventions
                else None
            )
        for report in reports:
            if not report["ok"]:
                continue
            rows = {
                row["branch"]: row
                for row in report["rows_by_k"][str(count)]
            }
            top1_audit = rows["xwam_top1"]["post_selection_oracle_audit"]
            coordination = bool(top1_audit["coordination_rescue_opportunity"])
            task_success = bool(top1_audit["task_success_rescue_opportunity"])
            union = coordination or task_success
            opportunity_counts["coordination"] += coordination
            opportunity_counts["task_success"] += task_success
            opportunity_counts["union"] += union
            if union:
                opportunity_tasks.add(str(report["task"]))
                opportunity_clusters.add(f"{report['task']}/{report['seed']}")
            oc_audit = rows["xwam_oc_cowam"]["post_selection_oracle_audit"]
            coordination_retained = bool(
                coordination and oc_audit["coordination_rescue_retained"]
            )
            task_retained = bool(
                task_success and oc_audit["task_success_rescue_retained"]
            )
            oc_retained["coordination"] += coordination_retained
            oc_retained["task_success"] += task_retained
            oc_retained["union"] += bool(coordination_retained or task_retained)

        fc = branch_summary["xwam_future_consensus"]
        oc = branch_summary["xwam_oc_cowam"]
        no_effect_reduction = (
            1.0 - oc["no_effect_interventions"] / fc["no_effect_interventions"]
            if fc["no_effect_interventions"]
            else (1.0 if oc["no_effect_interventions"] == 0 else None)
        )
        success_baseline = [
            bool(
                next(
                    row
                    for row in report["rows_by_k"][str(count)]
                    if row["branch"] == "xwam_future_consensus"
                )["task_success_in_horizon"]
            )
            for report in reports
            if report["ok"]
        ]
        success_method = [
            bool(
                next(
                    row
                    for row in report["rows_by_k"][str(count)]
                    if row["branch"] == "xwam_oc_cowam"
                )["task_success_in_horizon"]
            )
            for report in reports
            if report["ok"]
        ]
        paired = None
        if success_baseline:
            pair_counts = binary_pair_counts(success_baseline, success_method)
            paired = {
                "counts": pair_counts.to_dict(),
                "exact_mcnemar_p_value": exact_mcnemar_p_value(pair_counts),
                "risk_difference_interval": paired_risk_difference_interval(
                    success_baseline,
                    success_method,
                    confidence_level=0.95,
                    bootstrap_samples=20000,
                    seed=20260725 + count,
                ),
            }
        intervention_differences = []
        for report in reports:
            if not report["ok"]:
                continue
            rows = {
                row["branch"]: row
                for row in report["rows_by_k"][str(count)]
            }
            intervention_differences.append(
                int(rows["xwam_future_consensus"]["intervention"])
                - int(rows["xwam_oc_cowam"]["intervention"])
            )
        positive = sum(value > 0 for value in intervention_differences)
        negative = sum(value < 0 for value in intervention_differences)
        scaling[str(count)] = {
            "branch_summary": branch_summary,
            "opportunities": dict(opportunity_counts),
            "opportunity_tasks": sorted(opportunity_tasks),
            "opportunity_task_seed_clusters": sorted(opportunity_clusters),
            "oc_rescues_retained": dict(oc_retained),
            "oc_union_rescue_recall": (
                oc_retained["union"] / opportunity_counts["union"]
                if opportunity_counts["union"]
                else None
            ),
            "future_consensus_no_effect_reduction": no_effect_reduction,
            "oc_minus_future_consensus_success_rate": (
                (
                    oc["task_success_in_horizon"]
                    - fc["task_success_in_horizon"]
                )
                / len(success_baseline)
                if success_baseline
                else None
            ),
            "paired_success": paired,
            "intervention_cluster_sign_test": {
                "future_consensus_minus_oc_positive": positive,
                "future_consensus_minus_oc_negative": negative,
                "ties": len(intervention_differences) - positive - negative,
                "exact_two_sided_p_value": _exact_two_sided_sign_p_value(
                    positive,
                    negative,
                ),
            },
        }

    total_rollouts = sum(
        int(report["oracle_candidate_rollout_count"])
        for report in reports
        if report["ok"]
    )
    failed_rollouts = sum(
        int(report["oracle_candidate_execution_failure_count"])
        for report in reports
        if report["ok"]
    )
    failure_rate = failed_rollouts / total_rollouts if total_rollouts else None
    primary = scaling[str(primary_count)]
    gates_config = matrix["primary_gates"]
    gates = {
        "all_30_cases_complete": (
            not missing
            and not failures
            and len(reports) == len(expected)
            and all(report["ok"] for report in reports)
        ),
        "candidate_execution_failure_rate": (
            failure_rate is not None
            and failure_rate
            <= float(gates_config["maximum_candidate_execution_failure_rate"])
        ),
        "minimum_union_rescue_opportunities": (
            primary["opportunities"].get("union", 0)
            >= int(gates_config["minimum_union_rescue_opportunities"])
        ),
        "minimum_opportunity_tasks": (
            len(primary["opportunity_tasks"])
            >= int(gates_config["minimum_opportunity_tasks"])
        ),
        "minimum_opportunity_task_seed_clusters": (
            len(primary["opportunity_task_seed_clusters"])
            >= int(gates_config["minimum_opportunity_task_seed_clusters"])
        ),
        "minimum_oc_union_rescue_recall": (
            primary["oc_union_rescue_recall"] is not None
            and primary["oc_union_rescue_recall"]
            >= float(gates_config["minimum_oc_union_rescue_recall"])
        ),
        "minimum_future_consensus_no_effect_reduction": (
            primary["future_consensus_no_effect_reduction"] is not None
            and primary["future_consensus_no_effect_reduction"]
            >= float(
                gates_config["minimum_future_consensus_no_effect_reduction"]
            )
        ),
        "minimum_oc_minus_future_consensus_success_rate": (
            primary["oc_minus_future_consensus_success_rate"] is not None
            and primary["oc_minus_future_consensus_success_rate"]
            >= float(
                gates_config[
                    "minimum_oc_minus_future_consensus_success_rate"
                ]
            )
        ),
    }
    monotonic_opportunities = all(
        scaling[str(left)]["opportunities"].get("union", 0)
        <= scaling[str(right)]["opportunities"].get("union", 0)
        for left, right in zip(candidate_counts, candidate_counts[1:])
    )
    engineering_checks = {
        "no_unexpected_reports": True,
        "all_reports_use_one_oracle_batch": bool(reports)
        and all(int(report["oracle_batch_count"]) == 1 for report in reports),
        "all_reports_have_exact_prefixes": bool(reports)
        and all(
            report["checks"]["nested_prefixes_exact"] is True for report in reports
        ),
        "zero_heldout_access": bool(reports)
        and not any(bool(report["heldout_accessed"]) for report in reports),
        "opportunity_prevalence_monotonic": monotonic_opportunities,
    }
    return {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-opportunity-scaling-aggregate-v0.1",
        "expected_case_count": len(expected),
        "complete_case_count": len(reports),
        "missing_cases": missing,
        "worker_failures": failures,
        "candidate_counts": list(candidate_counts),
        "primary_candidate_count": primary_count,
        "scaling": scaling,
        "oracle_candidate_rollout_count": total_rollouts,
        "oracle_candidate_execution_failure_count": failed_rollouts,
        "oracle_candidate_execution_failure_rate": failure_rate,
        "primary_gates": gates,
        "primary_gate_pass": all(gates.values()),
        "engineering_checks": engineering_checks,
        "engineering_complete": (
            gates["all_30_cases_complete"] and all(engineering_checks.values())
        ),
        "development_only": True,
        "heldout_accessed": False,
        "rows": reports,
    }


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
    protocol = json.loads(Path(matrix["protocol"]).read_text(encoding="utf-8"))
    matrix["primary_gates"] = protocol["opportunity_scaling"]["primary_gates"]
    expected = {
        (str(row["task"]), int(row["seed"])) for row in matrix["assignments"]
    }
    reports = []
    for report_path in sorted(
        args.runs_root.expanduser().resolve().glob("*/scaling.json")
    ):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        key = (str(report["task"]), int(report["seed"]))
        if key not in expected:
            raise ValueError(f"Unexpected scaling report: {key}")
        report["report"] = str(report_path)
        report["report_sha256"] = _sha256(report_path)
        reports.append(report)
    failures = [
        {"file": str(path), "line": line}
        for path in sorted(
            args.failures_root.expanduser().resolve().glob("*.tsv")
        )
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    payload = aggregate_scaling_reports(
        matrix=matrix,
        reports=reports,
        failures=failures,
    )
    payload["matrix"] = str(matrix_path)
    payload["matrix_sha256"] = _sha256(matrix_path)
    _write(
        args.output.expanduser().resolve(),
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )

    lines = [
        "# OC-CoWAM Opportunity Scaling",
        "",
        f"- Complete: `{payload['complete_case_count']}/{payload['expected_case_count']}`",
        f"- Engineering complete: `{str(payload['engineering_complete']).lower()}`",
        f"- Primary gate pass: `{str(payload['primary_gate_pass']).lower()}`",
        (
            "- Oracle candidate execution failure rate: "
            f"`{payload['oracle_candidate_execution_failure_rate']}`"
        ),
        "",
        "| K | Union opportunities | Opportunity tasks | FC interventions | OC interventions | FC no-effect | OC no-effect | FC success | OC success | OC rescue recall |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for count in payload["candidate_counts"]:
        row = payload["scaling"][str(count)]
        fc = row["branch_summary"]["xwam_future_consensus"]
        oc = row["branch_summary"]["xwam_oc_cowam"]
        recall = row["oc_union_rescue_recall"]
        lines.append(
            f"| {count} | {row['opportunities'].get('union', 0)} | "
            f"{len(row['opportunity_tasks'])} | {fc['interventions']} | "
            f"{oc['interventions']} | {fc['no_effect_interventions']} | "
            f"{oc['no_effect_interventions']} | "
            f"{fc['task_success_in_horizon']} | "
            f"{oc['task_success_in_horizon']} | "
            f"{'n/a' if recall is None else f'{recall:.3f}'} |"
        )
    lines.extend(("", "## Primary Gates", ""))
    for name, passed in payload["primary_gates"].items():
        lines.append(f"- `{name}`: `{str(passed).lower()}`")
    _write(args.markdown.expanduser().resolve(), "\n".join(lines) + "\n")

    latex = [
        r"\begin{tabular}{rrrrrrrr}",
        r"\toprule",
        r"$K$ & Opp. & FC Int. & OC Int. & FC N/E & OC N/E & FC Succ. & OC Succ. \\",
        r"\midrule",
    ]
    for count in payload["candidate_counts"]:
        row = payload["scaling"][str(count)]
        fc = row["branch_summary"]["xwam_future_consensus"]
        oc = row["branch_summary"]["xwam_oc_cowam"]
        latex.append(
            f"{count} & {row['opportunities'].get('union', 0)} & "
            f"{fc['interventions']} & {oc['interventions']} & "
            f"{fc['no_effect_interventions']} & {oc['no_effect_interventions']} & "
            f"{fc['task_success_in_horizon']} & "
            f"{oc['task_success_in_horizon']} \\\\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    _write(args.latex.expanduser().resolve(), "\n".join(latex) + "\n")
    print(
        json.dumps(
            {
                "complete": payload["complete_case_count"],
                "expected": payload["expected_case_count"],
                "engineering_complete": payload["engineering_complete"],
                "primary_gate_pass": payload["primary_gate_pass"],
            },
            indent=2,
        )
    )
    return 0 if payload["engineering_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
