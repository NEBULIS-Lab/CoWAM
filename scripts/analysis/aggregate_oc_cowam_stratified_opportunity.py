#!/usr/bin/env python3
"""Aggregate E11 opportunity-stratified controlled intervention evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import binomtest


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _paired_test(
    cases: list[dict[str, Any]],
    *,
    method: str,
    baseline: str,
    stratum: str,
) -> dict[str, Any]:
    index: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    for case in cases:
        for row in case["rows"]:
            if row["stratum"] != stratum or row["method"] not in {method, baseline}:
                continue
            selected = row["selected"]["coordination_valid"]
            if selected is not None:
                index[(case["task"], case["seed"])][row["method"]] = bool(selected)
    both = [
        values
        for values in index.values()
        if method in values and baseline in values
    ]
    method_only = sum(values[method] and not values[baseline] for values in both)
    baseline_only = sum(values[baseline] and not values[method] for values in both)
    discordant = method_only + baseline_only
    p_value = (
        float(binomtest(method_only, discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return {
        "cluster_count": len(both),
        "method_only_success": method_only,
        "baseline_only_success": baseline_only,
        "discordant_count": discordant,
        "exact_two_sided_p_value": p_value,
    }


def _intervention_direction_test(
    cases: list[dict[str, Any]],
    *,
    method: str,
    baseline: str,
) -> dict[str, Any]:
    method_favored = 0
    baseline_favored = 0
    ties = 0
    for case in cases:
        adverse = {}
        for name in (method, baseline):
            rows = [row for row in case["rows"] if row["method"] == name]
            adverse[name] = sum(
                bool(row["intervention"])
                and not bool(row["beneficial_intervention"])
                for row in rows
            )
        if adverse[method] < adverse[baseline]:
            method_favored += 1
        elif adverse[baseline] < adverse[method]:
            baseline_favored += 1
        else:
            ties += 1
    discordant = method_favored + baseline_favored
    return {
        "cluster_count": len(cases),
        "method_favored": method_favored,
        "baseline_favored": baseline_favored,
        "ties": ties,
        "discordant_count": discordant,
        "exact_two_sided_p_value": (
            float(binomtest(method_favored, discordant, 0.5).pvalue)
            if discordant
            else 1.0
        ),
        "adverse_definition": "intervention and not beneficial_intervention",
    }


def _binomial_estimate(
    numerator: int,
    denominator: int,
    *,
    confidence_level: float,
) -> dict[str, Any]:
    if denominator <= 0:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "rate": None,
            "confidence_level": confidence_level,
            "exact_interval": [None, None],
        }
    interval = binomtest(numerator, denominator).proportion_ci(
        confidence_level=confidence_level,
        method="exact",
    )
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator,
        "confidence_level": confidence_level,
        "exact_interval": [float(interval.low), float(interval.high)],
    }


def _method_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        for row in case["rows"]:
            groups[(row["stratum"], row["method"])].append(row)
    summary = {}
    for (stratum, method), rows in sorted(groups.items()):
        interventions = sum(row["intervention"] for row in rows)
        selected_known = [
            row
            for row in rows
            if row["selected"]["coordination_valid"] is not None
        ]
        opportunities = sum(row["recoverable_opportunity"] for row in rows)
        rescues = sum(row["rescue"] for row in rows)
        key = f"{stratum}/{method}"
        summary[key] = {
            "stratum": stratum,
            "method": method,
            "cluster_count": len(rows),
            "intervention_count": interventions,
            "intervention_rate": _rate(interventions, len(rows)),
            "selected_coordination_valid_count": sum(
                row["selected"]["coordination_valid"] for row in selected_known
            ),
            "selected_coordination_valid_rate": _rate(
                sum(row["selected"]["coordination_valid"] for row in selected_known),
                len(selected_known),
            ),
            "recoverable_opportunity_count": opportunities,
            "rescue_count": rescues,
            "rescue_recall": _rate(rescues, opportunities),
            "false_intervention_count": sum(
                row["false_intervention"] for row in rows
            ),
            "harmful_intervention_count": sum(
                row["harmful_intervention"] for row in rows
            ),
            "beneficial_intervention_count": sum(
                row["beneficial_intervention"] for row in rows
            ),
            "no_effect_intervention_count": sum(
                row["no_effect_intervention"] for row in rows
            ),
        }
    return summary


def _render_markdown(aggregate: dict[str, Any]) -> str:
    lines = [
        "# E11 Opportunity-Stratified Aggregate",
        "",
        f"- Complete full-evaluation clusters: {aggregate['case_count']}",
        f"- Tasks: {', '.join(aggregate['tasks']) or 'none'}",
        (
            "- Controlled positive opportunities: "
            f"{aggregate['positive_opportunity_count']}/"
            f"{aggregate['case_count']}"
        ),
        (
            "- Natural top-1 valid controls: "
            f"{aggregate['negative_valid_count']}/{aggregate['case_count']}"
        ),
        f"- Release decision: **{aggregate['release_decision']}**",
        "",
        "## Gates",
        "",
        "| Gate | Value | Pass |",
        "|---|---:|:---:|",
    ]
    for name, gate in aggregate["release_gates"].items():
        lines.append(f"| {name} | {gate['value']} | {gate['passed']} |")
    lines.extend(
        [
            "",
            "## Methods",
            "",
            "| Stratum | Method | N | Interventions | Valid | Rescues | False | Harm | No effect |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in aggregate["method_summary"].values():
        lines.append(
            "| {stratum} | {method} | {cluster_count} | {intervention_count} | "
            "{selected_coordination_valid_count} | {rescue_count} | "
            "{false_intervention_count} | {harmful_intervention_count} | "
            "{no_effect_intervention_count} |".format(**item)
        )
    lines.extend(
        [
            "",
            "Controlled evidence is reported separately from natural X-WAM task-success",
            "results. Failed and incomplete cases remain in the run-root audit.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    runs_root = args.runs_root.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    matrix_path = args.matrix.expanduser().resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    protocol_sha256 = _digest(protocol_path)
    expected_assignments = {
        (str(item["task"]), int(item["seed"])): item
        for item in matrix["assignments"]
    }
    if len(expected_assignments) != len(matrix["assignments"]):
        raise ValueError("E11 formal matrix contains duplicate task-seed assignments")
    matrix_protocol_matches = matrix.get("protocol_sha256") == protocol_sha256
    reports = []
    incomplete = []
    for path in sorted(runs_root.glob("*__seed-*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        full = payload.get("full_evaluation")
        if isinstance(full, dict):
            reports.append((path, payload, full))
        else:
            incomplete.append(
                {
                    "path": str(path),
                    "task": payload.get("task"),
                    "seed": payload.get("seed"),
                    "expert_success": payload.get("expert_success"),
                    "target_boundary_reached": payload.get(
                        "target_boundary_reached"
                    ),
                }
            )
    cases = [
        {
            "path": str(path),
            "task": str(payload["task"]),
            "seed": int(payload["seed"]),
            "ok": bool(payload.get("ok")),
            "positive_opportunity": bool(full["positive_opportunity"]),
            "negative_baseline_valid": bool(full["negative_baseline_valid"]),
            "candidate_execution_failure_count": int(
                full["candidate_execution_failure_count"]
            ),
            "engineering_valid": bool(
                payload.get("ok")
                and payload.get("experiment_id") == protocol["experiment_id"]
                and full.get("experiment_id") == protocol["experiment_id"]
                and full.get("e11_config_sha256") == protocol_sha256
                and full.get("task") == payload.get("task")
                and int(full.get("seed", -1)) == int(payload["seed"])
                and int(full.get("decision_index", -1))
                == int(payload["decision_index"])
                and int(payload["decision_index"])
                == int(
                    expected_assignments.get(
                        (str(payload["task"]), int(payload["seed"])),
                        {},
                    ).get("decision_index", -1)
                )
                and all(bool(value) for value in full.get("checks", {}).values())
            ),
            "rows": full["rows"],
        }
        for path, payload, full in reports
    ]
    case_keys = [(case["task"], case["seed"]) for case in cases]
    case_key_set = set(case_keys)
    missing_assignments = sorted(
        (
            {"task": task, "seed": seed}
            for task, seed in expected_assignments.keys() - case_key_set
        ),
        key=lambda item: (item["task"], item["seed"]),
    )
    unexpected_assignments = sorted(
        (
            {"task": task, "seed": seed}
            for task, seed in case_key_set - expected_assignments.keys()
        ),
        key=lambda item: (item["task"], item["seed"]),
    )
    duplicate_assignments = [
        {"task": task, "seed": seed, "report_count": case_keys.count((task, seed))}
        for task, seed in sorted(case_key_set)
        if case_keys.count((task, seed)) > 1
    ]
    exact_frozen_matrix = bool(
        matrix_protocol_matches
        and not missing_assignments
        and not unexpected_assignments
        and not duplicate_assignments
        and len(cases) == len(expected_assignments)
        and all(case["engineering_valid"] for case in cases)
    )
    method_summary = _method_summary(cases)
    acceptance = protocol["acceptance"]
    positive_count = sum(case["positive_opportunity"] for case in cases)
    negative_valid_count = sum(case["negative_baseline_valid"] for case in cases)
    positive_tasks = sorted(
        {
            case["task"]
            for case in cases
            if case["positive_opportunity"]
        }
    )
    oc_positive = method_summary.get("opportunity_positive/oc_cowam", {})
    oc_negative = method_summary.get("opportunity_negative/oc_cowam", {})
    fc_no_effect = method_summary.get(
        "opportunity_positive/future_consensus", {}
    ).get("no_effect_intervention_count", 0) + method_summary.get(
        "opportunity_negative/future_consensus", {}
    ).get("no_effect_intervention_count", 0)
    oc_no_effect = oc_positive.get(
        "no_effect_intervention_count", 0
    ) + oc_negative.get("no_effect_intervention_count", 0)
    no_effect_reduction = (
        1.0 - oc_no_effect / fc_no_effect if fc_no_effect else 0.0
    )
    oc_interventions = oc_positive.get(
        "intervention_count", 0
    ) + oc_negative.get("intervention_count", 0)
    oc_harms = oc_positive.get(
        "harmful_intervention_count", 0
    ) + oc_negative.get("harmful_intervention_count", 0)
    harm_rate = _rate(oc_harms, oc_interventions) or 0.0
    false_rate = _rate(
        oc_negative.get("false_intervention_count", 0),
        negative_valid_count,
    )
    false_rate = false_rate if false_rate is not None else 1.0
    rescue_recall = oc_positive.get("rescue_recall")
    rescue_recall = rescue_recall if rescue_recall is not None else 0.0
    opportunity_rate = _rate(positive_count, len(cases)) or 0.0
    paired_tests = {
        f"{stratum}/oc_cowam_vs_{baseline}": _paired_test(
            cases,
            method="oc_cowam",
            baseline=baseline,
            stratum=stratum,
        )
        for stratum in ("opportunity_positive", "opportunity_negative")
        for baseline in ("always_abstain", "policy_top1", "future_consensus")
    }
    ablation_paired_tests = {
        f"{stratum}/oc_cowam_vs_{ablation}": _paired_test(
            cases,
            method="oc_cowam",
            baseline=ablation,
            stratum=stratum,
        )
        for stratum in ("opportunity_positive", "opportunity_negative")
        for ablation in protocol["ablations"]
    }
    primary_paired = paired_tests[
        "opportunity_positive/oc_cowam_vs_always_abstain"
    ]
    significance_alpha = float(acceptance["significance_alpha"])
    gates = {
        "exact_frozen_matrix": {
            "value": exact_frozen_matrix,
            "threshold": True,
            "passed": exact_frozen_matrix,
        },
        "complete_cluster_count": {
            "value": len(cases),
            "threshold": int(acceptance["minimum_complete_task_seed_clusters"]),
            "passed": len(cases)
            >= int(acceptance["minimum_complete_task_seed_clusters"]),
        },
        "task_count": {
            "value": len({case["task"] for case in cases}),
            "threshold": int(acceptance["minimum_tasks"]),
            "passed": len({case["task"] for case in cases})
            >= int(acceptance["minimum_tasks"]),
        },
        "positive_opportunity_rate": {
            "value": opportunity_rate,
            "threshold": float(acceptance["minimum_positive_opportunity_rate"]),
            "passed": opportunity_rate
            >= float(acceptance["minimum_positive_opportunity_rate"]),
        },
        "oc_positive_rescue_recall": {
            "value": rescue_recall,
            "threshold": float(acceptance["minimum_oc_positive_rescue_recall"]),
            "passed": rescue_recall
            >= float(acceptance["minimum_oc_positive_rescue_recall"]),
        },
        "oc_negative_false_intervention_rate": {
            "value": false_rate,
            "threshold": float(
                acceptance["maximum_oc_negative_false_intervention_rate"]
            ),
            "passed": false_rate
            <= float(
                acceptance["maximum_oc_negative_false_intervention_rate"]
            ),
        },
        "oc_harmful_intervention_rate": {
            "value": harm_rate,
            "threshold": float(acceptance["maximum_oc_harmful_intervention_rate"]),
            "passed": harm_rate
            <= float(acceptance["maximum_oc_harmful_intervention_rate"]),
        },
        "no_effect_reduction_vs_future_consensus": {
            "value": no_effect_reduction,
            "threshold": float(
                acceptance["minimum_no_effect_reduction_vs_future_consensus"]
            ),
            "passed": no_effect_reduction
            >= float(
                acceptance["minimum_no_effect_reduction_vs_future_consensus"]
            ),
        },
        "positive_task_count": {
            "value": len(positive_tasks),
            "threshold": int(acceptance["minimum_positive_tasks"]),
            "passed": len(positive_tasks)
            >= int(acceptance["minimum_positive_tasks"]),
        },
        "positive_cluster_count": {
            "value": positive_count,
            "threshold": int(acceptance["minimum_positive_clusters"]),
            "passed": positive_count >= int(acceptance["minimum_positive_clusters"]),
        },
        "positive_rescue_significance_vs_always_abstain": {
            "value": primary_paired["exact_two_sided_p_value"],
            "threshold": significance_alpha,
            "passed": bool(
                primary_paired["method_only_success"]
                > primary_paired["baseline_only_success"]
                and primary_paired["exact_two_sided_p_value"]
                <= significance_alpha
            ),
        },
    }
    confidence_level = float(protocol["statistics"]["confidence_level"])
    aggregate = {
        "schema_version": "0.2.0",
        "experiment_id": protocol["experiment_id"],
        "runs_root": str(runs_root),
        "protocol": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "formal_matrix": str(matrix_path),
        "formal_matrix_sha256": _digest(matrix_path),
        "matrix_protocol_matches": matrix_protocol_matches,
        "missing_assignments": missing_assignments,
        "unexpected_assignments": unexpected_assignments,
        "duplicate_assignments": duplicate_assignments,
        "engineering_complete": exact_frozen_matrix,
        "case_count": len(cases),
        "tasks": sorted({case["task"] for case in cases}),
        "positive_opportunity_count": positive_count,
        "negative_valid_count": negative_valid_count,
        "positive_tasks": positive_tasks,
        "incomplete_or_expert_only_cases": incomplete,
        "cases": cases,
        "method_summary": method_summary,
        "method_summary_by_task": {
            task: _method_summary(
                [case for case in cases if case["task"] == task]
            )
            for task in sorted({case["task"] for case in cases})
        },
        "binomial_estimates": {
            "positive_opportunity_rate": _binomial_estimate(
                positive_count,
                len(cases),
                confidence_level=confidence_level,
            ),
            "oc_positive_rescue_recall": _binomial_estimate(
                int(oc_positive.get("rescue_count", 0)),
                int(oc_positive.get("recoverable_opportunity_count", 0)),
                confidence_level=confidence_level,
            ),
            "oc_negative_false_intervention_rate": _binomial_estimate(
                int(oc_negative.get("false_intervention_count", 0)),
                negative_valid_count,
                confidence_level=confidence_level,
            ),
            "oc_harmful_intervention_rate": _binomial_estimate(
                oc_harms,
                oc_interventions,
                confidence_level=confidence_level,
            ),
        },
        "paired_tests": paired_tests,
        "ablation_paired_tests": ablation_paired_tests,
        "intervention_direction_test_vs_future_consensus": (
            _intervention_direction_test(
                cases,
                method="oc_cowam",
                baseline="future_consensus",
            )
        ),
        "release_gates": gates,
        "release_decision": (
            "E11-A-positive"
            if gates and all(gate["passed"] for gate in gates.values())
            else "E11-B-not-released"
        ),
    }
    args.output = args.output.expanduser().resolve()
    args.markdown = args.markdown.expanduser().resolve()
    _write(args.output, json.dumps(aggregate, indent=2) + "\n")
    _write(args.markdown, _render_markdown(aggregate))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "case_count": aggregate["case_count"],
                "tasks": aggregate["tasks"],
                "engineering_complete": aggregate["engineering_complete"],
                "release_decision": aggregate["release_decision"],
                "release_gates": aggregate["release_gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
