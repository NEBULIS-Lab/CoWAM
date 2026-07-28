#!/usr/bin/env python3
"""Aggregate v0.3.x dual-proposer closed-loop reports and frozen gates."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from cowam.evaluation.paired_stats import (
    binary_pair_counts,
    exact_mcnemar_p_value,
    holm_adjust,
    paired_risk_difference_interval,
)
from cowam.protocol import assignments, load_protocol, protocol_digest

AGGREGATE_SCHEMA_VERSION = "0.3.1"
REPORT_SCHEMA_VERSION = "0.3.1"
TERMINAL_REASONS = {
    "task_success",
    "step_limit",
    "safe_stop_repeated_fallback",
}


def _rate(count: int, total: int) -> dict[str, float | int | None]:
    return {"count": count, "total": total, "rate": count / total if total else None}


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def _paired_mean_interval(
    baseline: list[float],
    method: list[float],
    *,
    confidence_level: float,
    bootstrap_samples: int,
    seed: int,
    method_improvement_sign: float = 1.0,
) -> dict[str, float | int] | None:
    if not baseline:
        return None
    baseline_values = np.asarray(baseline, dtype=np.float64)
    method_values = np.asarray(method, dtype=np.float64)
    if baseline_values.shape != method_values.shape:
        raise ValueError("Paired continuous outcomes must have identical shapes")
    differences = method_improvement_sign * (method_values - baseline_values)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        differences.size,
        size=(bootstrap_samples, differences.size),
    )
    estimates = differences[indices].mean(axis=1)
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(estimates, (alpha / 2.0, 1.0 - alpha / 2.0))
    return {
        "pair_count": int(differences.size),
        "estimate": float(differences.mean()),
        "confidence_level": confidence_level,
        "lower": float(lower),
        "upper": float(upper),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
    }


def _expected_assignments(
    protocol: dict[str, Any], split_role: str
) -> tuple[tuple[str, int], ...]:
    return tuple(
        (assignment.task, int(assignment.seed))
        for assignment in assignments(protocol, split_role)
    )


def _terminal_execution_ok(branch: dict[str, Any]) -> bool:
    reason = str(branch.get("stop_reason"))
    if reason not in TERMINAL_REASONS:
        return False
    if reason == "task_success":
        return bool(branch.get("task_success"))
    if reason == "step_limit":
        return int(branch.get("final_step", -1)) >= int(
            branch.get("effective_step_limit", 0)
        )
    return not bool(branch.get("task_success"))


def _branch_summary(reports: list[dict[str, Any]], branch: str) -> dict[str, Any]:
    rows = [report["branches"][branch] for report in reports]
    replans = sum(int(row["replan_count"]) for row in rows)
    completion_steps = [
        float(row["completion_step"])
        for row in rows
        if row.get("completion_step") is not None
    ]
    stop_reasons = Counter(str(row["stop_reason"]) for row in rows)
    return {
        "candidate_source": str(rows[0].get("candidate_source", "unknown")),
        "episode_count": len(rows),
        "task_success": _rate(sum(bool(row["task_success"]) for row in rows), len(rows)),
        "mean_final_progress": _mean([float(row["final_progress"]) for row in rows]),
        "mean_completion_step_on_success": _mean(completion_steps),
        "replan_count": replans,
        "intervention": _rate(
            sum(int(row["intervention_count"]) for row in rows), replans
        ),
        "fallback": _rate(sum(int(row["fallback_count"]) for row in rows), replans),
        "rescue": _rate(sum(int(row["rescue_count"]) for row in rows), replans),
        "harm": _rate(sum(int(row["harm_count"]) for row in rows), replans),
        "selected_invalid": _rate(
            sum(int(row["selected_invalid_count"]) for row in rows), replans
        ),
        "candidate_execution_failure_count": sum(
            int(replan.get("candidate_execution_failure_count", 0))
            for row in rows
            for replan in row["replans"]
        ),
        "safe_stop": _rate(
            stop_reasons["safe_stop_repeated_fallback"], len(rows)
        ),
        "stop_reason_counts": dict(sorted(stop_reasons.items())),
        "mean_score_latency_ms": _mean(
            [float(row["mean_score_latency_ms"]) for row in rows]
        ),
        "max_restore_state_abs": max(
            (float(row["max_oracle_audit_restore_state_abs"]) for row in rows),
            default=0.0,
        ),
        "media_qa_passed": sum(
            bool((row.get("media_qa") or {}).get("passed")) for row in rows
        ),
        "terminal_execution_passed": sum(_terminal_execution_ok(row) for row in rows),
    }


def _opportunity_summary(
    reports: list[dict[str, Any]],
    protocol: dict[str, Any],
    branch: str,
) -> dict[str, Any]:
    replans: list[tuple[str, dict[str, Any]]] = []
    opportunity_families = set()
    for report in reports:
        task = str(report["task"])
        task_has_opportunity = False
        for replan in report["branches"][branch]["replans"]:
            replans.append((task, replan))
            audit = replan["post_selection_oracle_audit"]
            task_has_opportunity |= bool(
                audit["coordination_rescue_opportunity"]
                or audit["task_success_rescue_opportunity"]
            )
        if task_has_opportunity:
            opportunity_families.add(str(protocol["task_families"][task]))
    rows = [row for _, row in replans]
    opportunities = [
        bool(
            row["post_selection_oracle_audit"]["coordination_rescue_opportunity"]
            or row["post_selection_oracle_audit"]["task_success_rescue_opportunity"]
        )
        for row in rows
    ]
    return {
        "branch": branch,
        "candidate_source": (
            reports[0]["branches"][branch].get("candidate_source") if reports else None
        ),
        "replan_count": len(rows),
        "event_support": _rate(
            sum(bool(row["proposal_event_support_added"]) for row in rows), len(rows)
        ),
        "oracle_opportunity": _rate(sum(opportunities), len(rows)),
        "coordination_opportunity": _rate(
            sum(
                bool(
                    row["post_selection_oracle_audit"][
                        "coordination_rescue_opportunity"
                    ]
                )
                for row in rows
            ),
            len(rows),
        ),
        "task_success_opportunity": _rate(
            sum(
                bool(
                    row["post_selection_oracle_audit"][
                        "task_success_rescue_opportunity"
                    ]
                )
                for row in rows
            ),
            len(rows),
        ),
        "rescue": _rate(
            sum(
                row["selected_coordination_valid"] is True
                and not bool(row["baseline_coordination_valid"])
                for row in rows
            ),
            len(rows),
        ),
        "harm": _rate(
            sum(
                row["selected_coordination_valid"] is False
                and bool(row["baseline_coordination_valid"])
                for row in rows
            ),
            len(rows),
        ),
        "opportunity_coordination_families": sorted(opportunity_families),
    }


def _comparison_pairs(protocol: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    statistics = protocol["statistics"]
    pairs = [
        tuple(value) for value in statistics["primary_comparisons"].values()
    ] + [tuple(value) for value in statistics["confirmatory_comparisons"]]
    deduplicated = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"Invalid paired comparison: {pair}")
        if pair not in deduplicated:
            deduplicated.append(pair)
    return tuple(deduplicated)


def _paired_comparison(
    reports: list[dict[str, Any]],
    baseline: str,
    method: str,
    protocol: dict[str, Any],
    *,
    bootstrap_seed_offset: int,
) -> dict[str, Any]:
    ordered = sorted(reports, key=lambda item: (str(item["task"]), int(item["seed"])))
    baseline_rows = [report["branches"][baseline] for report in ordered]
    method_rows = [report["branches"][method] for report in ordered]
    baseline_success = [bool(row["task_success"]) for row in baseline_rows]
    method_success = [bool(row["task_success"]) for row in method_rows]
    counts = binary_pair_counts(baseline_success, method_success)
    statistics = protocol["statistics"]
    confidence = float(statistics["confidence_level"])
    bootstrap_samples = int(statistics["bootstrap_samples"])
    bootstrap_seed = int(statistics["bootstrap_seed"]) + bootstrap_seed_offset
    progress = _paired_mean_interval(
        [float(row["final_progress"]) for row in baseline_rows],
        [float(row["final_progress"]) for row in method_rows],
        confidence_level=confidence,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    completion_baseline = []
    completion_method = []
    for baseline_row, method_row in zip(baseline_rows, method_rows, strict=True):
        if (
            baseline_row.get("completion_step") is not None
            and method_row.get("completion_step") is not None
        ):
            completion_baseline.append(float(baseline_row["completion_step"]))
            completion_method.append(float(method_row["completion_step"]))
    completion = _paired_mean_interval(
        completion_baseline,
        completion_method,
        confidence_level=confidence,
        bootstrap_samples=bootstrap_samples,
        seed=bootstrap_seed + 10_000,
        method_improvement_sign=-1.0,
    )
    harm_ceiling = float(protocol["scale_gate"]["maximum_harm_rate"])
    clear_threshold = float(
        statistics["minimum_clear_advantage_risk_difference"]
    )
    descriptive_advantage = bool(
        counts.risk_difference >= clear_threshold
        or (progress is not None and float(progress["lower"]) > 0.0)
    )
    return {
        "baseline": baseline,
        "method": method,
        "pairs": counts.to_dict(),
        "exact_mcnemar_p_value": exact_mcnemar_p_value(counts),
        "success_risk_difference_interval": paired_risk_difference_interval(
            baseline_success,
            method_success,
            confidence_level=confidence,
            bootstrap_samples=bootstrap_samples,
            seed=bootstrap_seed,
        ),
        "progress_difference_interval": progress,
        "completion_speed_difference_on_joint_success": completion,
        "episode_rescue_rate": counts.method_only / counts.total,
        "episode_harm_rate": counts.baseline_only / counts.total,
        "non_harmful": counts.baseline_only / counts.total <= harm_ceiling,
        "descriptive_advantage": descriptive_advantage,
    }


def aggregate_v031_preflight_reports(
    reports: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    split_role: str,
    expected_protocol_digest: str | None = None,
) -> dict[str, Any]:
    """Validate and aggregate one complete v0.3.x evidence split."""
    if not reports:
        raise ValueError("At least one v0.3.1 report is required")
    if protocol.get("schema_version") != "0.3.0" or protocol.get("proposers", {}).get(
        "fastwam", {}
    ).get("protocol_version") != "0.3.1":
        raise ValueError("v0.3.1 preflight aggregation requires the frozen v0.3.1 protocol")
    expected = _expected_assignments(protocol, split_role)
    expected_set = set(expected)
    expected_branches = tuple(protocol["branches"])
    expected_branch_set = set(expected_branches)
    observed = []
    protocol_digests = set()
    for report in reports:
        if report.get("schema_version") != REPORT_SCHEMA_VERSION:
            raise ValueError("Unified report schema must be 0.3.0")
        if report.get("framework_id") != protocol["framework_id"]:
            raise ValueError("Report and protocol framework IDs differ")
        if report.get("split_role") != split_role:
            raise ValueError("Reports from different split roles cannot be pooled")
        assignment = (str(report["task"]), int(report["seed"]))
        if assignment not in expected_set:
            raise ValueError(f"Unexpected {split_role} assignment: {assignment}")
        if set(report["branches"]) != expected_branch_set:
            raise ValueError(f"Branch set differs for {assignment}")
        observed.append(assignment)
        protocol_digests.add(str(report["protocol_sha256"]))
    duplicates = sorted(
        assignment for assignment, count in Counter(observed).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"Duplicate task/seed reports: {duplicates}")

    observed_set = set(observed)
    missing = sorted(expected_set - observed_set)
    task_counts = Counter(task for task, _ in observed)
    branch_summaries = {
        branch: _branch_summary(reports, branch) for branch in expected_branches
    }
    learned_branches = {
        "fastwam": "learned_future",
        "xwam": "xwam_cowam",
    }
    opportunity_by_proposer = {
        proposer: _opportunity_summary(reports, protocol, branch)
        for proposer, branch in learned_branches.items()
    }
    all_opportunity_families = sorted(
        {
            family
            for summary in opportunity_by_proposer.values()
            for family in summary["opportunity_coordination_families"]
        }
    )

    comparisons = {}
    raw_p_values = {}
    for index, (baseline, method) in enumerate(_comparison_pairs(protocol)):
        name = f"{baseline}__vs__{method}"
        comparison = _paired_comparison(
            reports,
            baseline,
            method,
            protocol,
            bootstrap_seed_offset=index,
        )
        comparisons[name] = comparison
        raw_p_values[name] = float(comparison["exact_mcnemar_p_value"])
    adjusted = holm_adjust(raw_p_values)
    alpha = float(protocol["statistics"]["family_alpha"])
    for name, value in adjusted.items():
        comparisons[name]["holm_adjusted_p_value"] = value
        comparisons[name]["significant_advantage"] = bool(
            value <= alpha and comparisons[name]["pairs"]["risk_difference"] > 0.0
        )

    branch_rows = [
        branch
        for report in reports
        for branch in report["branches"].values()
    ]
    report_acceptance = all(
        bool(report.get("ok"))
        and bool(report.get("full_protocol_executed"))
        and bool(report.get("framework_acceptance", {}).get("passed"))
        for report in reports
    )
    expected_branch_episode_count = len(expected) * len(expected_branches)
    framework_checks = {
        "expected_matrix_complete": not missing and len(observed) == len(expected),
        "all_reports_accept": report_acceptance,
        "protocol_digest_exact": len(protocol_digests) == 1
        and (
            expected_protocol_digest is None
            or protocol_digests == {expected_protocol_digest}
        ),
        "all_tasks_observed": set(task_counts) == set(protocol["tasks"]),
        f"all_{expected_branch_episode_count}_branch_episodes_present": (
            len(branch_rows) == expected_branch_episode_count
        ),
        "all_branches_terminal_or_safe_stop": all(
            _terminal_execution_ok(row) for row in branch_rows
        ),
        "all_branches_ok": all(bool(row.get("ok")) for row in branch_rows),
        "all_media_qa_pass": all(
            bool((row.get("media_qa") or {}).get("passed")) for row in branch_rows
        ),
        "all_branch_starts_integrity_ok": all(
            all(bool(value.get("ok")) for value in report["branch_start_integrity"].values())
            for report in reports
        ),
        "all_learned_replans_non_oracle_first": all(
            bool(replan["non_oracle_leakage_ok"])
            for report in reports
            for branch in learned_branches.values()
            for replan in report["branches"][branch]["replans"]
        ),
        "all_selected_executed_action_identities_match": all(
            bool(replan.get("selected_executed_action_identity"))
            for report in reports
            for branch in report["branches"].values()
            for replan in branch["replans"]
        ),
    }

    primary_names = {
        proposer: f"{pair[0]}__vs__{pair[1]}"
        for proposer, pair in protocol["statistics"]["primary_comparisons"].items()
    }
    primary = {name: comparisons[key] for name, key in primary_names.items()}
    pre_scale_checks = {
        "framework_acceptance_passed": all(framework_checks.values()),
        "opportunity_support_in_both_proposers": all(
            int(summary["oracle_opportunity"]["count"]) > 0
            for summary in opportunity_by_proposer.values()
        ),
        "learned_intervention_in_both_proposers": all(
            int(branch_summaries[branch]["intervention"]["count"]) > 0
            for branch in learned_branches.values()
        ),
        "all_primary_comparisons_non_harmful": all(
            bool(comparison["non_harmful"]) for comparison in primary.values()
        ),
        "at_least_one_clear_primary_advantage": any(
            bool(comparison["descriptive_advantage"])
            for comparison in primary.values()
        ),
    }
    if split_role != "smoke":
        pre_scale_status = "not_evaluable_non_smoke_split"
    elif not framework_checks["expected_matrix_complete"]:
        pre_scale_status = "not_evaluable_incomplete_preflight"
    else:
        pre_scale_status = "pass" if all(pre_scale_checks.values()) else "fail"

    scale = protocol["scale_gate"]
    fast_opportunity = opportunity_by_proposer["fastwam"]
    combined_opportunity_count = sum(
        int(summary["oracle_opportunity"]["count"])
        for summary in opportunity_by_proposer.values()
    )
    combined_replan_count = sum(
        int(summary["replan_count"]) for summary in opportunity_by_proposer.values()
    )
    combined_opportunity_rate = (
        combined_opportunity_count / combined_replan_count
        if combined_replan_count
        else None
    )
    combined_harm_count = sum(
        int(summary["harm"]["count"]) for summary in opportunity_by_proposer.values()
    )
    combined_harm_rate = (
        combined_harm_count / combined_replan_count if combined_replan_count else None
    )
    discovery_sample_size = bool(
        split_role == "discovery"
        and len(task_counts) >= int(scale["minimum_task_count"])
        and all(
            task_counts[task] >= int(scale["minimum_discovery_seeds_per_task"])
            for task in protocol["tasks"]
        )
    )
    scale_checks = {
        "discovery_sample_size_met": discovery_sample_size,
        "fastwam_event_support_target_met": bool(
            fast_opportunity["event_support"]["rate"] is not None
            and fast_opportunity["event_support"]["rate"]
            >= float(scale["target_event_support_rate"])
        ),
        "oracle_opportunity_target_met": bool(
            combined_opportunity_count >= int(scale["minimum_oracle_opportunity_count"])
            or (
                combined_opportunity_rate is not None
                and combined_opportunity_rate
                >= float(scale["minimum_oracle_opportunity_rate"])
            )
        ),
        "coordination_family_target_met": len(all_opportunity_families)
        >= int(scale["minimum_opportunity_coordination_families"]),
        "harm_rate_within_limit": bool(
            combined_harm_rate is not None
            and combined_harm_rate <= float(scale["maximum_harm_rate"])
        ),
        "implementation_acceptance_passed": all(framework_checks.values()),
    }
    if split_role != "discovery":
        scale_status = "not_evaluable_non_discovery_split"
    elif not framework_checks["expected_matrix_complete"]:
        scale_status = "not_evaluable_incomplete_discovery_matrix"
    else:
        scale_status = "pass" if all(scale_checks.values()) else "fail"

    by_task = defaultdict(list)
    for report in reports:
        by_task[str(report["task"])].append(report)
    return {
        "schema_version": AGGREGATE_SCHEMA_VERSION,
        "framework_id": protocol["framework_id"],
        "split_role": split_role,
        "evidence_scope": "paired_natural_dual_proposer_pools",
        "report_count": len(reports),
        "branch_episode_count": len(branch_rows),
        "protocol_sha256_values": sorted(protocol_digests),
        "matrix": {
            "expected_report_count": len(expected),
            "expected_branch_episode_count": expected_branch_episode_count,
            "observed_report_count": len(observed),
            "observed_branch_episode_count": len(branch_rows),
            "missing": [list(item) for item in missing],
            "observed": [list(item) for item in sorted(observed)],
            "task_counts": dict(sorted(task_counts.items())),
        },
        "framework_acceptance": {
            "checks": framework_checks,
            "passed": all(framework_checks.values()),
        },
        "branches": branch_summaries,
        "deployment_opportunity_audit": {
            "by_proposer": opportunity_by_proposer,
            "combined_oracle_opportunity": _rate(
                combined_opportunity_count, combined_replan_count
            ),
            "combined_harm": _rate(combined_harm_count, combined_replan_count),
            "opportunity_coordination_families": all_opportunity_families,
        },
        "paired_comparisons": comparisons,
        "primary_comparison_keys": primary_names,
        "pre_scale_evidence_gate": {
            "status": pre_scale_status,
            "passed": pre_scale_status == "pass",
            "checks": pre_scale_checks,
            "note": (
                "Descriptive pre-scale evidence is not sealed statistical significance."
            ),
        },
        "scale_gate": {
            "status": scale_status,
            "passed": scale_status == "pass",
            "checks": scale_checks,
            "thresholds": scale,
        },
        "by_task": {
            task: {
                "report_count": len(task_reports),
                "branches": {
                    branch: _branch_summary(task_reports, branch)
                    for branch in expected_branches
                },
            }
            for task, task_reports in sorted(by_task.items())
        },
        "scientific_conclusion": {
            "significant_primary_advantage_count": sum(
                bool(value["significant_advantage"]) for value in primary.values()
            ),
            "sealed_significance_claim_eligible": split_role == "evaluation",
            "status": (
                "pre_scale_descriptive_only"
                if split_role == "smoke"
                else "requires_frozen_split_gate_interpretation"
            ),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Learned-CoWAM v0.3.x Preflight Aggregate",
        "",
        f"- Split: `{report['split_role']}`",
        f"- Reports / branch episodes: {report['report_count']} / {report['branch_episode_count']}",
        f"- Framework acceptance: **{report['framework_acceptance']['passed']}**",
        f"- Pre-scale evidence gate: **{report['pre_scale_evidence_gate']['status']}**",
        f"- Broad scale gate: **{report['scale_gate']['status']}**",
        "",
        "## Primary comparisons",
        "",
        "| Proposer | Baseline | Method | Success RD | 95% CI | McNemar p | Holm p | Harm |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for proposer, key in report["primary_comparison_keys"].items():
        row = report["paired_comparisons"][key]
        interval = row["success_risk_difference_interval"]
        lines.append(
            f"| {proposer} | `{row['baseline']}` | `{row['method']}` | "
            f"{row['pairs']['risk_difference']:.3f} | "
            f"[{interval['lower']:.3f}, {interval['upper']:.3f}] | "
            f"{row['exact_mcnemar_p_value']:.4f} | "
            f"{row['holm_adjusted_p_value']:.4f} | "
            f"{row['episode_harm_rate']:.3f} |"
        )
    lines.extend(("", "## Opportunity audit", ""))
    for proposer, row in report["deployment_opportunity_audit"]["by_proposer"].items():
        opportunity = row["oracle_opportunity"]
        lines.append(
            f"- `{proposer}`: {opportunity['count']}/{opportunity['total']} Oracle opportunities; "
            f"families={len(row['opportunity_coordination_families'])}."
        )
    lines.extend(
        (
            "",
            "> Smoke/preflight evidence is descriptive. It cannot be reported as sealed "
            "statistical significance.",
            "",
        )
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument(
        "--split-role",
        choices=("smoke", "discovery", "evaluation"),
        required=True,
    )
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    parser.add_argument("--require-evidence-gate", action="store_true")
    args = parser.parse_args()
    protocol = load_protocol(args.protocol_config)
    digest = protocol_digest(args.protocol_config)
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    aggregate = aggregate_v031_preflight_reports(
        reports,
        protocol,
        split_role=args.split_role,
        expected_protocol_digest=digest,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(aggregate), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    if not aggregate["framework_acceptance"]["passed"]:
        return 1
    if args.require_evidence_gate and not aggregate["pre_scale_evidence_gate"]["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
