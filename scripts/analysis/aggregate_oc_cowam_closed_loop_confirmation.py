#!/usr/bin/env python3
"""Aggregate E9-B paired new-seed closed-loop reports."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

BRANCHES = (
    "xwam_top1",
    "xwam_future_consensus",
    "xwam_oc_cowam",
)


def _rate(count: int, total: int) -> dict[str, int | float | None]:
    return {"count": count, "total": total, "rate": count / total if total else None}


def _two_sided_exact_binomial_p_value(positive: int, negative: int) -> float | None:
    total = positive + negative
    if not total:
        return None
    tail = min(positive, negative)
    return min(
        1.0,
        2.0
        * sum(
            math.comb(total, count) * (0.5**total)
            for count in range(tail + 1)
        ),
    )


def _branch_effects(branch: dict[str, Any]) -> dict[str, Any]:
    interventions = 0
    beneficial = 0
    no_effect = 0
    harmful = 0
    opportunities = 0
    rescues = 0
    candidate_failures = 0
    for replan in branch["replans"]:
        intervention = replan["selected_candidate_id"] not in {
            None,
            replan["baseline_candidate_id"],
        }
        audit = replan["post_selection_oracle_audit"]
        opportunity = bool(
            audit["coordination_rescue_opportunity"]
            or audit["task_success_rescue_opportunity"]
        )
        rescue = bool(
            audit["coordination_rescue_retained"]
            or audit["task_success_rescue_retained"]
        )
        harm = bool(
            intervention
            and (
                (
                    replan["baseline_coordination_valid"]
                    and replan["selected_coordination_valid"] is False
                )
                or (
                    replan["baseline_task_success_in_horizon"]
                    and replan["selected_task_success_in_horizon"] is False
                )
            )
        )
        interventions += intervention
        opportunities += opportunity
        rescues += rescue
        beneficial += intervention and rescue
        harmful += harm
        no_effect += intervention and not rescue and not harm
        candidate_failures += int(replan["candidate_execution_failure_count"])
    return {
        "task_success": bool(branch["task_success"]),
        "replan_count": int(branch["replan_count"]),
        "intervention_count": interventions,
        "beneficial_intervention_count": beneficial,
        "no_effect_intervention_count": no_effect,
        "harmful_intervention_count": harmful,
        "union_opportunity_count": opportunities,
        "union_rescue_count": rescues,
        "candidate_execution_failure_count": candidate_failures,
    }


def _branch_summary(
    effects: list[dict[str, Any]],
) -> dict[str, Any]:
    episodes = len(effects)
    replans = sum(row["replan_count"] for row in effects)
    interventions = sum(row["intervention_count"] for row in effects)
    opportunities = sum(row["union_opportunity_count"] for row in effects)
    return {
        "episode_count": episodes,
        "task_success": _rate(
            sum(row["task_success"] for row in effects),
            episodes,
        ),
        "replan_count": replans,
        "intervention": _rate(interventions, replans),
        "beneficial_intervention": _rate(
            sum(row["beneficial_intervention_count"] for row in effects),
            interventions,
        ),
        "no_effect_intervention": _rate(
            sum(row["no_effect_intervention_count"] for row in effects),
            interventions,
        ),
        "harmful_intervention": _rate(
            sum(row["harmful_intervention_count"] for row in effects),
            interventions,
        ),
        "union_rescue_recall": _rate(
            sum(row["union_rescue_count"] for row in effects),
            opportunities,
        ),
        "candidate_execution_failure_count": sum(
            row["candidate_execution_failure_count"] for row in effects
        ),
    }


def _paired_success(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> dict[str, Any]:
    left_only = sum(
        left_row["task_success"] and not right_row["task_success"]
        for left_row, right_row in zip(left, right, strict=True)
    )
    right_only = sum(
        right_row["task_success"] and not left_row["task_success"]
        for left_row, right_row in zip(left, right, strict=True)
    )
    return {
        "left_only_success": left_only,
        "right_only_success": right_only,
        "exact_two_sided_p": _two_sided_exact_binomial_p_value(
            left_only, right_only
        ),
    }


def aggregate_confirmation_reports(
    *,
    matrix: dict[str, Any],
    reports: list[dict[str, Any]],
    failures: list[dict[str, Any]],
) -> dict[str, Any]:
    expected = {
        (str(row["task"]), int(row["seed"])) for row in matrix["assignments"]
    }
    report_by_key = {}
    duplicates = []
    for report in reports:
        key = (str(report["task"]), int(report["seed"]))
        if key in report_by_key:
            duplicates.append(key)
        report_by_key[key] = report
    observed = set(report_by_key)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    ordered_keys = sorted(expected & observed)
    complete = [
        report_by_key[key]
        for key in ordered_keys
        if report_by_key[key].get("ok")
        and set(report_by_key[key].get("branches", {})) == set(BRANCHES)
    ]
    heldout = set(matrix["selected_tasks"]) - {
        "lift_pot",
        "pick_dual_bottles",
        "stack_bowls_two",
        "place_can_basket",
        "put_bottles_dustbin",
        "stack_bowls_three",
    }
    engineering_complete = bool(
        not missing
        and not unexpected
        and not duplicates
        and not failures
        and len(complete) == len(expected)
        and not heldout
        and all(report["framework_acceptance"]["passed"] for report in complete)
    )
    effects_by_branch: dict[str, list[dict[str, Any]]] = {
        branch: [
            _branch_effects(report["branches"][branch]) for report in complete
        ]
        for branch in BRANCHES
    }
    summaries = {
        branch: _branch_summary(effects)
        for branch, effects in effects_by_branch.items()
    }
    oc_effects = effects_by_branch["xwam_oc_cowam"]
    fc_effects = effects_by_branch["xwam_future_consensus"]
    policy_effects = effects_by_branch["xwam_top1"]
    oc_vs_policy = _paired_success(oc_effects, policy_effects)
    oc_vs_fc = _paired_success(oc_effects, fc_effects)
    intervention_directions = {"positive": 0, "negative": 0, "tie": 0}
    for fc_row, oc_row in zip(fc_effects, oc_effects, strict=True):
        difference = (
            fc_row["intervention_count"] - oc_row["intervention_count"]
        )
        intervention_directions[
            "positive" if difference > 0 else "negative" if difference < 0 else "tie"
        ] += 1
    intervention_directions["exact_two_sided_p"] = (
        _two_sided_exact_binomial_p_value(
            intervention_directions["positive"],
            intervention_directions["negative"],
        )
    )
    fc_no_effect = summaries["xwam_future_consensus"][
        "no_effect_intervention"
    ]["count"]
    oc_no_effect = summaries["xwam_oc_cowam"]["no_effect_intervention"]["count"]
    no_effect_reduction = (
        (fc_no_effect - oc_no_effect) / fc_no_effect if fc_no_effect else None
    )
    oc_success_rate = summaries["xwam_oc_cowam"]["task_success"]["rate"]
    fc_success_rate = summaries["xwam_future_consensus"]["task_success"]["rate"]
    success_difference = (
        oc_success_rate - fc_success_rate
        if oc_success_rate is not None and fc_success_rate is not None
        else None
    )
    gates = matrix["positive_gates"]
    oc_recall = summaries["xwam_oc_cowam"]["union_rescue_recall"]["rate"]
    oc_precision = summaries["xwam_oc_cowam"]["beneficial_intervention"]["rate"]
    oc_harm_rate = summaries["xwam_oc_cowam"]["harmful_intervention"]["rate"]
    task_success_significant = bool(
        oc_vs_policy["exact_two_sided_p"] is not None
        and oc_vs_policy["exact_two_sided_p"] < float(gates["significance_alpha"])
        and oc_vs_policy["left_only_success"] > oc_vs_policy["right_only_success"]
    )
    intervention_significant = bool(
        intervention_directions["exact_two_sided_p"] is not None
        and intervention_directions["exact_two_sided_p"]
        < float(gates["significance_alpha"])
        and intervention_directions["positive"]
        > intervention_directions["negative"]
    )
    gate_checks = {
        "engineering_complete": engineering_complete,
        "minimum_oc_union_rescue_recall": bool(
            oc_recall is not None
            and oc_recall >= float(gates["minimum_oc_union_rescue_recall"])
        ),
        "minimum_oc_beneficial_intervention_precision": bool(
            oc_precision is not None
            and oc_precision
            >= float(gates["minimum_oc_beneficial_intervention_precision"])
        ),
        "minimum_future_consensus_no_effect_reduction": bool(
            no_effect_reduction is not None
            and no_effect_reduction
            >= float(gates["minimum_future_consensus_no_effect_reduction"])
        ),
        "minimum_oc_minus_future_consensus_success_rate": bool(
            success_difference is not None
            and success_difference
            >= float(gates["minimum_oc_minus_future_consensus_success_rate"])
        ),
        "maximum_oc_harmful_intervention_rate": bool(
            oc_harm_rate is not None
            and oc_harm_rate
            <= float(gates["maximum_oc_harmful_intervention_rate"])
        ),
        "significant_success_or_efficient_noninferiority": bool(
            task_success_significant
            or (
                intervention_significant
                and success_difference is not None
                and success_difference
                >= float(gates["minimum_oc_minus_future_consensus_success_rate"])
            )
        ),
    }

    case_rows = [
        (
            (str(report["task"]), int(report["seed"])),
            {
                branch: _branch_effects(report["branches"][branch])
                for branch in BRANCHES
            },
        )
        for report in complete
    ]
    rescue_cases = [
        key
        for key, rows in case_rows
        if not rows["xwam_top1"]["task_success"]
        and rows["xwam_oc_cowam"]["task_success"]
    ]
    efficiency_cases = [
        key
        for key, rows in case_rows
        if rows["xwam_future_consensus"]["no_effect_intervention_count"] > 0
        and rows["xwam_oc_cowam"]["intervention_count"] == 0
    ]
    shared_failure_cases = [
        key
        for key, rows in case_rows
        if not any(rows[branch]["task_success"] for branch in BRANCHES)
    ]
    return {
        "schema_version": "0.1.0",
        "experiment_id": matrix["experiment_id"],
        "stage": matrix["stage"],
        "matrix_assignment_count": len(expected),
        "report_count": len(reports),
        "complete_report_count": len(complete),
        "missing": [list(item) for item in missing],
        "unexpected": [list(item) for item in unexpected],
        "duplicates": [list(item) for item in duplicates],
        "failures": failures,
        "heldout_accessed": bool(heldout),
        "engineering_complete": engineering_complete,
        "branches": summaries,
        "paired_task_success": {
            "oc_vs_policy_top1": oc_vs_policy,
            "oc_vs_future_consensus": oc_vs_fc,
        },
        "intervention_cluster_direction": intervention_directions,
        "future_consensus_no_effect_reduction": no_effect_reduction,
        "oc_minus_future_consensus_success_rate": success_difference,
        "positive_gate": {
            "checks": gate_checks,
            "thresholds": gates,
            "passed": all(gate_checks.values()),
        },
        "visual_case_selection": {
            "rule": "lexicographically first complete case in each frozen category",
            "rescue": list(min(rescue_cases)) if rescue_cases else None,
            "efficiency": list(min(efficiency_cases)) if efficiency_cases else None,
            "shared_failure": (
                list(min(shared_failure_cases)) if shared_failure_cases else None
            ),
        },
        "development_only": True,
        "task_generalization_allowed": False,
        "ok": engineering_complete,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# E9-B New-Seed Closed-Loop Confirmation",
        "",
        f"- Engineering complete: **{report['engineering_complete']}**",
        f"- Cases: {report['complete_report_count']}/{report['matrix_assignment_count']}",
        f"- Positive gate: **{report['positive_gate']['passed']}**",
        "",
        "## Branch outcomes",
        "",
        "| Branch | Success | Replans | Interventions | Beneficial | No-effect | Harmful | Rescue recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for branch, row in report["branches"].items():
        recall = row["union_rescue_recall"]["rate"]
        lines.append(
            f"| {branch} | {row['task_success']['count']}/{row['episode_count']} | "
            f"{row['replan_count']} | {row['intervention']['count']} | "
            f"{row['beneficial_intervention']['count']} | "
            f"{row['no_effect_intervention']['count']} | "
            f"{row['harmful_intervention']['count']} | "
            f"{'n/a' if recall is None else f'{recall:.3f}'} |"
        )
    stats = report["paired_task_success"]["oc_vs_policy_top1"]
    directions = report["intervention_cluster_direction"]
    lines.extend(
        (
            "",
            "## Paired evidence",
            "",
            "- OC-only versus Policy-only successes: "
            f"{stats['left_only_success']} versus {stats['right_only_success']}; "
            f"exact two-sided p={stats['exact_two_sided_p']}.",
            "- FC-minus-OC intervention directions: "
            f"{directions['positive']} positive, {directions['negative']} negative, "
            f"{directions['tie']} ties; exact two-sided "
            f"p={directions['exact_two_sided_p']}.",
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
        for path in sorted(args.runs_root.glob("*__seed-*/closed_loop.json"))
    ]
    result = aggregate_confirmation_reports(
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
