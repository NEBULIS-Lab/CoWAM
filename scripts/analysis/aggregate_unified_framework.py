#!/usr/bin/env python3
"""Aggregate frozen v0.2 unified closed-loop reports and evaluate scale gates."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

AGGREGATE_SCHEMA_VERSION = "0.2.0"


def _rate(count: int, total: int) -> dict[str, float | int | None]:
    return {
        "count": count,
        "total": total,
        "rate": count / total if total else None,
    }


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def _expected_assignments(
    protocol: dict[str, Any], split_role: str
) -> tuple[tuple[str, int], ...]:
    tasks = tuple(protocol["tasks"])
    seed_protocol = protocol["seed_protocol"]
    if split_role == "smoke":
        return tuple(
            (task, int(seed))
            for task in tasks
            for seed in seed_protocol["smoke"]["seeds_by_task"][task]
        )
    if split_role not in {"discovery", "evaluation"}:
        raise ValueError(f"Unknown split role: {split_role}")
    split = seed_protocol[split_role]
    count = int(split["count_per_task"])
    return tuple(
        (task, seed)
        for task in tasks
        for start in (int(split["seed_start_by_task"][task]),)
        for seed in range(start, start + count)
    )


def _split_overlap(protocol: dict[str, Any]) -> dict[str, list[int]]:
    overlap = {}
    for task in protocol["tasks"]:
        role_seeds = {
            role: {
                seed
                for assignment_task, seed in _expected_assignments(protocol, role)
                if assignment_task == task
            }
            for role in ("smoke", "discovery", "evaluation")
        }
        duplicated = set()
        roles = tuple(role_seeds)
        for index, left in enumerate(roles):
            for right in roles[index + 1 :]:
                duplicated.update(role_seeds[left] & role_seeds[right])
        if duplicated:
            overlap[task] = sorted(duplicated)
    return overlap


def _branch_summary(reports: list[dict[str, Any]], branch: str) -> dict[str, Any]:
    rows = [report["branches"][branch] for report in reports]
    replans = sum(int(row["replan_count"]) for row in rows)
    return {
        "episode_count": len(rows),
        "task_success": _rate(sum(bool(row["task_success"]) for row in rows), len(rows)),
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
        "augmentation_selection": _rate(
            sum(int(row["augmentation_selection_count"]) for row in rows), replans
        ),
        "event_support": _rate(
            sum(int(row["event_support_replan_count"]) for row in rows), replans
        ),
        "mean_score_latency_ms": _mean(
            [float(row["mean_score_latency_ms"]) for row in rows]
        ),
        "max_restore_state_abs": max(
            (float(row["max_oracle_audit_restore_state_abs"]) for row in rows),
            default=0.0,
        ),
    }


def _deployment_opportunities(reports: list[dict[str, Any]]) -> dict[str, Any]:
    replans = [
        replan
        for report in reports
        for replan in report["branches"]["learned_future"]["replans"]
    ]
    opportunity_count = sum(
        bool(row["post_selection_oracle_audit"]["coordination_rescue_opportunity"])
        or bool(row["post_selection_oracle_audit"]["task_success_rescue_opportunity"])
        for row in replans
    )
    return {
        "scope": "learned_future_branch_replans_only",
        "replan_count": len(replans),
        "event_support": _rate(
            sum(bool(row["proposal_event_support_added"]) for row in replans),
            len(replans),
        ),
        "oracle_opportunity": _rate(opportunity_count, len(replans)),
        "coordination_opportunity": _rate(
            sum(
                bool(
                    row["post_selection_oracle_audit"][
                        "coordination_rescue_opportunity"
                    ]
                )
                for row in replans
            ),
            len(replans),
        ),
        "task_success_opportunity": _rate(
            sum(
                bool(
                    row["post_selection_oracle_audit"][
                        "task_success_rescue_opportunity"
                    ]
                )
                for row in replans
            ),
            len(replans),
        ),
        "harm": _rate(
            sum(
                row["selected_coordination_valid"] is False
                and bool(row["baseline_coordination_valid"])
                for row in replans
            ),
            len(replans),
        ),
    }


def aggregate_unified_reports(
    reports: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    split_role: str,
) -> dict[str, Any]:
    """Validate and aggregate one frozen split without crossing evidence roles."""
    if not reports:
        raise ValueError("At least one unified framework report is required")
    if protocol.get("schema_version") != "0.2.0":
        raise ValueError("Unified aggregation requires protocol schema 0.2.0")
    expected = _expected_assignments(protocol, split_role)
    expected_set = set(expected)
    observed = []
    protocol_digests = set()
    expected_branches = set(protocol["branches"])
    for report in reports:
        if report.get("schema_version") != "0.3.0":
            raise ValueError("Unified report schema must be 0.3.0")
        if report.get("framework_id") != protocol["framework_id"]:
            raise ValueError("Report and protocol framework IDs differ")
        if report.get("split_role") != split_role:
            raise ValueError("Reports from different split roles cannot be pooled")
        assignment = (str(report["task"]), int(report["seed"]))
        if assignment not in expected_set:
            raise ValueError(f"Unexpected {split_role} assignment: {assignment}")
        if set(report["branches"]) != expected_branches:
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
        branch: _branch_summary(reports, branch) for branch in protocol["branches"]
    }
    deployment = _deployment_opportunities(reports)
    overlap = _split_overlap(protocol)
    report_acceptance = all(
        bool(report["framework_acceptance"]["passed"]) and bool(report["ok"])
        for report in reports
    )
    minimum_smoke_replans = int(
        protocol["framework_acceptance"].get(
            "minimum_smoke_replans_per_branch", 1
        )
    )
    framework_checks = {
        "expected_matrix_complete": not missing and len(observed) == len(expected),
        "all_reports_accept": report_acceptance,
        "one_protocol_digest": len(protocol_digests) == 1,
        "zero_seed_overlap": not overlap,
        "all_tasks_observed": set(task_counts) == set(protocol["tasks"]),
        "minimum_smoke_replans_per_branch": bool(
            split_role != "smoke"
            or all(
                int(branch["replan_count"]) >= minimum_smoke_replans
                for report in reports
                for branch in report["branches"].values()
            )
        ),
    }

    thresholds = protocol["scale_gate"]
    sample_size_met = bool(
        split_role == "discovery"
        and len(task_counts) >= int(thresholds["minimum_task_count"])
        and all(
            task_counts[task] >= int(thresholds["minimum_discovery_seeds_per_task"])
            for task in protocol["tasks"]
        )
    )
    event_rate = deployment["event_support"]["rate"]
    opportunity_rate = deployment["oracle_opportunity"]["rate"]
    opportunity_count = int(deployment["oracle_opportunity"]["count"])
    harm_rate = deployment["harm"]["rate"]
    gate_checks = {
        "discovery_sample_size_met": sample_size_met,
        "event_support_target_met": bool(
            event_rate is not None
            and event_rate >= float(thresholds["target_event_support_rate"])
        ),
        "oracle_opportunity_target_met": bool(
            opportunity_count >= int(thresholds["minimum_oracle_opportunity_count"])
            or (
                opportunity_rate is not None
                and opportunity_rate
                >= float(thresholds["minimum_oracle_opportunity_rate"])
            )
        ),
        "harm_rate_within_limit": bool(
            harm_rate is not None
            and harm_rate <= float(thresholds["maximum_harm_rate"])
        ),
        "zero_split_overlap": not overlap,
        "implementation_acceptance_passed": all(framework_checks.values()),
    }
    if split_role != "discovery":
        gate_status = "not_evaluable_non_discovery_split"
    elif not framework_checks["expected_matrix_complete"]:
        gate_status = "not_evaluable_incomplete_discovery_matrix"
    else:
        gate_status = "pass" if all(gate_checks.values()) else "fail"

    by_task = defaultdict(list)
    for report in reports:
        by_task[str(report["task"])].append(report)
    return {
        "schema_version": AGGREGATE_SCHEMA_VERSION,
        "framework_id": protocol["framework_id"],
        "split_role": split_role,
        "evidence_scope": "policy_derived_event_augmentation",
        "report_count": len(reports),
        "protocol_sha256_values": sorted(protocol_digests),
        "matrix": {
            "expected_count": len(expected),
            "observed_count": len(observed),
            "missing": [list(item) for item in missing],
            "observed": [list(item) for item in sorted(observed)],
            "task_counts": dict(sorted(task_counts.items())),
            "seed_overlap": overlap,
        },
        "framework_acceptance": {
            "checks": framework_checks,
            "passed": all(framework_checks.values()),
        },
        "branches": branch_summaries,
        "deployment_opportunity_audit": deployment,
        "by_task": {
            task: {
                "episode_count": len(task_reports),
                "branches": {
                    branch: _branch_summary(task_reports, branch)
                    for branch in protocol["branches"]
                },
            }
            for task, task_reports in sorted(by_task.items())
        },
        "scale_gate": {
            "status": gate_status,
            "passed": gate_status == "pass",
            "checks": gate_checks,
            "thresholds": thresholds,
            "note": (
                "Smoke validates mechanics and artifacts only; scientific claims remain deferred."
                if split_role == "smoke"
                else "Gate uses only learned_future branch replans to avoid branch duplication."
            ),
        },
        "scientific_conclusion": {
            "supported": False,
            "status": "deferred_to_complete_discovery_and_held_out_evaluation",
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Unified Learned-CoWAM Framework Aggregate",
        "",
        f"- Split: `{report['split_role']}`",
        f"- Reports: {report['report_count']}",
        f"- Framework acceptance: **{report['framework_acceptance']['passed']}**",
        f"- Scale Gate: **{report['scale_gate']['status']}**",
        "- Scientific conclusion: deferred",
        "",
        "## Branch summary",
        "",
        "| Branch | Success | Replans | Intervention | Rescue | Harm | Fallback |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for branch, summary in report["branches"].items():
        lines.append(
            "| {branch} | {success}/{episodes} | {replans} | {interventions} | "
            "{rescues} | {harms} | {fallbacks} |".format(
                branch=branch,
                success=summary["task_success"]["count"],
                episodes=summary["task_success"]["total"],
                replans=summary["replan_count"],
                interventions=summary["intervention"]["count"],
                rescues=summary["rescue"]["count"],
                harms=summary["harm"]["count"],
                fallbacks=summary["fallback"]["count"],
            )
        )
    audit = report["deployment_opportunity_audit"]
    lines.extend(
        (
            "",
            "## Opportunity audit",
            "",
            f"- Scope: `{audit['scope']}`",
            f"- Event support: {audit['event_support']['count']}/{audit['event_support']['total']}",
            "- Oracle opportunities: "
            f"{audit['oracle_opportunity']['count']}/"
            f"{audit['oracle_opportunity']['total']}",
            f"- Harm: {audit['harm']['count']}/{audit['harm']['total']}",
            "",
            "> This aggregate validates the framework contract. It does not claim a natural "
            "performance gain before the complete discovery and held-out evaluation matrices.",
            "",
        )
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--split-role", choices=("smoke", "discovery", "evaluation"), required=True)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol_config.read_text(encoding="utf-8"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    aggregate = aggregate_unified_reports(reports, protocol, split_role=args.split_role)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(aggregate), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    return 0 if aggregate["framework_acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
