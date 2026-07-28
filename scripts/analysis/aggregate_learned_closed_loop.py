#!/usr/bin/env python3
"""Aggregate natural and controlled Learned-CoWAM closed-loop reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.analysis.aggregate_learned_cowam import (
    aggregate_values,
    exact_sign_flip_pvalue,
)


def _rate(successes: int, total: int) -> dict[str, float | int | None]:
    if total <= 0:
        return {"successes": successes, "total": total, "rate": None}
    return {"successes": successes, "total": total, "rate": successes / total}


def _optional_aggregate(values: list[float | int | None]) -> dict[str, Any]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {
            "count": 0,
            "mean": None,
            "standard_deviation": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    return aggregate_values(present)


def _paired(values: list[float | int]) -> dict[str, Any]:
    numeric = [float(value) for value in values]
    return {
        **aggregate_values(numeric),
        "exact_sign_flip_pvalue": exact_sign_flip_pvalue(numeric),
    }


def _natural_row(report: dict[str, Any]) -> dict[str, Any]:
    baseline = report["baseline"]
    learned = report["learned"]
    replan_count = int(learned["replan_count"])
    return {
        "seed": int(report["seed"]),
        "baseline_task_success": bool(baseline["task_success"]),
        "learned_task_success": bool(learned["task_success"]),
        "task_success_delta": int(learned["task_success"])
        - int(baseline["task_success"]),
        "baseline_completion_step": baseline["completion_step"],
        "learned_completion_step": learned["completion_step"],
        "completion_step_gain": report["completion_step_gain"],
        "final_progress_delta": float(learned["final_progress"] - baseline["final_progress"]),
        "learned_replan_count": replan_count,
        "learned_intervention_count": int(learned["intervention_count"]),
        "learned_fallback_count": int(learned["fallback_count"]),
        "learned_rescue_count": int(learned["rescue_count"]),
        "learned_harm_count": int(learned["harm_count"]),
        "learned_selected_invalid_count": int(learned["selected_invalid_count"]),
        "learned_latency_ms": float(learned["mean_learned_latency_ms"]),
        "mean_selected_uncertainty": learned.get("mean_selected_uncertainty"),
        "mean_selected_epistemic_uncertainty": learned.get(
            "mean_selected_epistemic_uncertainty"
        ),
        "mean_selected_aleatoric_uncertainty": learned.get(
            "mean_selected_aleatoric_uncertainty"
        ),
        "oracle_coordination_opportunity_count": int(
            learned.get("oracle_coordination_rescue_opportunity_count", 0)
        ),
        "oracle_task_success_opportunity_count": int(
            learned.get("oracle_task_success_rescue_opportunity_count", 0)
        ),
        "coordination_rescue_retained_count": int(
            learned.get("coordination_rescue_retained_count", 0)
        ),
        "task_success_rescue_retained_count": int(
            learned.get("task_success_rescue_retained_count", 0)
        ),
        "between_branch_restore_state_max_abs": float(
            report["between_branch_restore_state_max_abs"]
        ),
        "first_candidate_pool_equal": bool(report["first_candidate_pool_equal"]),
        "between_branch_all_cameras_equal": bool(
            report["between_branch_all_cameras_equal"]
        ),
        "integrity_ok": bool(report["ok"]),
    }


def _controlled_row(report: dict[str, Any], *, tolerance: float) -> dict[str, Any]:
    boundary = report.get("boundary")
    if not isinstance(boundary, dict):
        return {
            "seed": int(report["seed"]),
            "boundary_found": False,
            "integrity_ok": False,
            "learned_rescue": False,
        }
    stress = boundary["stress_prior"]
    learned = boundary.get("learned")
    audit = boundary.get("post_selection_oracle_audit", {})
    integrity_ok = bool(
        stress["ok"]
        and isinstance(learned, dict)
        and learned["ok"]
        and boundary["selection_finalized_before_oracle_audit"]
        and float(boundary["audit_restore_state_max_abs"]) <= tolerance
        and float(boundary["final_restore_state_max_abs"]) <= tolerance
        and report["expert_plan_success"]
        and report["expert_task_success"]
    )
    return {
        "seed": int(report["seed"]),
        "boundary_found": True,
        "stress_coordination_valid": bool(stress["selected_coordination_valid"]),
        "learned_coordination_valid": (
            bool(learned["selected_coordination_valid"])
            if isinstance(learned, dict)
            else None
        ),
        "learned_rescue": bool(boundary["learned_rescue"]),
        "learned_fallback": bool(boundary["learned_selection"]["fallback_used"]),
        "learned_latency_ms": float(boundary["learned_latency_ms"]),
        "selected_uncertainty": audit.get("selected_uncertainty"),
        "audit_restore_state_max_abs": float(boundary["audit_restore_state_max_abs"]),
        "final_restore_state_max_abs": float(boundary["final_restore_state_max_abs"]),
        "integrity_ok": integrity_ok,
        "predeclared_outcome_acceptance": bool(boundary["ok"]),
    }


def aggregate_closed_loop_reports(
    natural_reports: list[dict[str, Any]],
    controlled_reports: list[dict[str, Any]],
    *,
    expected_seeds: tuple[int, ...] | None = None,
    expected_natural_seeds: tuple[int, ...] | None = None,
    expected_controlled_seeds: tuple[int, ...] | None = None,
    state_tolerance: float = 1e-6,
) -> dict[str, Any]:
    if len(natural_reports) < 2 or len(controlled_reports) < 2:
        raise ValueError("At least two natural and two controlled reports are required")
    if expected_seeds is not None:
        if expected_natural_seeds is not None or expected_controlled_seeds is not None:
            raise ValueError(
                "expected_seeds cannot be combined with separate expected seed sets"
            )
        expected_natural_seeds = expected_seeds
        expected_controlled_seeds = expected_seeds
    if expected_natural_seeds is None or expected_controlled_seeds is None:
        raise ValueError("Both expected natural and controlled seed sets are required")
    natural_rows = sorted(
        (_natural_row(report) for report in natural_reports),
        key=lambda row: row["seed"],
    )
    controlled_rows = sorted(
        (_controlled_row(report, tolerance=state_tolerance) for report in controlled_reports),
        key=lambda row: row["seed"],
    )
    natural_seeds = tuple(row["seed"] for row in natural_rows)
    controlled_seeds = tuple(row["seed"] for row in controlled_rows)
    if len(set(natural_seeds)) != len(natural_seeds):
        raise ValueError("Natural report seeds must be unique")
    if len(set(controlled_seeds)) != len(controlled_seeds):
        raise ValueError("Controlled report seeds must be unique")

    learned_replans = sum(row["learned_replan_count"] for row in natural_rows)
    interventions = sum(row["learned_intervention_count"] for row in natural_rows)
    fallbacks = sum(row["learned_fallback_count"] for row in natural_rows)
    coordination_opportunities = sum(
        row["oracle_coordination_opportunity_count"] for row in natural_rows
    )
    task_opportunities = sum(
        row["oracle_task_success_opportunity_count"] for row in natural_rows
    )
    coordination_retained = sum(
        row["coordination_rescue_retained_count"] for row in natural_rows
    )
    task_retained = sum(
        row["task_success_rescue_retained_count"] for row in natural_rows
    )
    baseline_successes = sum(row["baseline_task_success"] for row in natural_rows)
    learned_successes = sum(row["learned_task_success"] for row in natural_rows)
    natural_summary = {
        "seed_count": len(natural_rows),
        "baseline_success": _rate(baseline_successes, len(natural_rows)),
        "learned_success": _rate(learned_successes, len(natural_rows)),
        "paired_task_success_delta": _paired(
            [row["task_success_delta"] for row in natural_rows]
        ),
        "paired_final_progress_delta": _paired(
            [row["final_progress_delta"] for row in natural_rows]
        ),
        "paired_completion_step_gain_when_both_succeed": _optional_aggregate(
            [row["completion_step_gain"] for row in natural_rows]
        ),
        "learned_latency_ms": aggregate_values(
            [row["learned_latency_ms"] for row in natural_rows]
        ),
        "selected_uncertainty": _optional_aggregate(
            [row["mean_selected_uncertainty"] for row in natural_rows]
        ),
        "selected_epistemic_uncertainty": _optional_aggregate(
            [row["mean_selected_epistemic_uncertainty"] for row in natural_rows]
        ),
        "selected_aleatoric_uncertainty": _optional_aggregate(
            [row["mean_selected_aleatoric_uncertainty"] for row in natural_rows]
        ),
        "learned_replan_count": learned_replans,
        "intervention": _rate(interventions, learned_replans),
        "fallback": _rate(fallbacks, learned_replans),
        "rescue_count": sum(row["learned_rescue_count"] for row in natural_rows),
        "harm_count": sum(row["learned_harm_count"] for row in natural_rows),
        "selected_invalid_count": sum(
            row["learned_selected_invalid_count"] for row in natural_rows
        ),
        "oracle_coordination_opportunities": coordination_opportunities,
        "oracle_task_success_opportunities": task_opportunities,
        "coordination_oracle_gain_retained": (
            coordination_retained / coordination_opportunities
            if coordination_opportunities
            else None
        ),
        "task_success_oracle_gain_retained": (
            task_retained / task_opportunities if task_opportunities else None
        ),
    }

    controlled_rescues = sum(row["learned_rescue"] for row in controlled_rows)
    controlled_summary = {
        "seed_count": len(controlled_rows),
        "learned_rescue": _rate(controlled_rescues, len(controlled_rows)),
        "paired_coordination_validity_delta": _paired(
            [
                int(bool(row.get("learned_coordination_valid")))
                - int(bool(row.get("stress_coordination_valid")))
                for row in controlled_rows
            ]
        ),
        "learned_fallback": _rate(
            sum(bool(row.get("learned_fallback")) for row in controlled_rows),
            len(controlled_rows),
        ),
        "learned_latency_ms": _optional_aggregate(
            [row.get("learned_latency_ms") for row in controlled_rows]
        ),
        "selected_uncertainty": _optional_aggregate(
            [row.get("selected_uncertainty") for row in controlled_rows]
        ),
        "all_predeclared_outcomes_pass": all(
            row.get("predeclared_outcome_acceptance", False)
            for row in controlled_rows
        ),
        "natural_gate_eligible": False,
    }

    expected_natural = tuple(sorted(expected_natural_seeds))
    expected_controlled = tuple(sorted(expected_controlled_seeds))
    natural_seeds_match = natural_seeds == expected_natural
    controlled_seeds_match = controlled_seeds == expected_controlled
    implementation_checks = {
        "expected_seed_matrix_complete": natural_seeds_match and controlled_seeds_match,
        "expected_natural_seed_matrix_complete": natural_seeds_match,
        "expected_controlled_seed_matrix_complete": controlled_seeds_match,
        "all_natural_runs_integrity_ok": all(row["integrity_ok"] for row in natural_rows),
        "all_controlled_runs_integrity_ok": all(
            row["integrity_ok"] for row in controlled_rows
        ),
        "no_natural_harm": natural_summary["harm_count"] == 0,
        "no_natural_selected_invalid": natural_summary["selected_invalid_count"] == 0,
        "selection_frozen_before_oracle_audit": all(
            report["selection_protocol"]["oracle_audit_timing"]
            == "after_selection_finalized"
            for report in natural_reports
        )
        and all(
            bool(report.get("boundary", {}).get("selection_finalized_before_oracle_audit"))
            for report in controlled_reports
        ),
    }
    implementation_complete = all(implementation_checks.values())
    natural_delta = natural_summary["paired_task_success_delta"]
    natural_claim_supported = bool(
        natural_delta["mean"] > 0.0
        and natural_delta["exact_sign_flip_pvalue"] < 0.05
        and natural_summary["harm_count"] == 0
    )
    return {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-multiseed-closed-loop-aggregate",
        "expected_natural_episode_seeds": list(expected_natural),
        "expected_controlled_episode_seeds": list(expected_controlled),
        "natural_episode_seeds": list(natural_seeds),
        "controlled_episode_seeds": list(controlled_seeds),
        "natural_per_seed": natural_rows,
        "controlled_per_seed": controlled_rows,
        "natural": natural_summary,
        "controlled_structured_stress": controlled_summary,
        "implementation_acceptance": {
            "checks": implementation_checks,
            "passed": implementation_complete,
        },
        "scientific_outcome": {
            "natural_success_improvement_supported": natural_claim_supported,
            "controlled_mechanism_rescue_observed": controlled_rescues > 0,
            "controlled_evidence_is_not_natural_gain": True,
            "offline_superiority_over_current_only_was_not_significant": True,
        },
        "statistical_note": (
            "Episode seeds are the independent unit. Exact two-sided paired sign-flip "
            "tests are reported; with four seeds, p<0.05 is unattainable, so this matrix "
            "is an engineering evaluation rather than definitive paper-level evidence."
        ),
    }


def _format(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.4f}"


def _seed_tuple(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(sorted(int(item.strip()) for item in value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers") from error
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("Seeds must be non-empty and unique")
    return seeds


def _markdown(report: dict[str, Any]) -> str:
    natural = report["natural"]
    controlled = report["controlled_structured_stress"]
    lines = [
        "# Learned-CoWAM Closed-loop Results",
        "",
        "## Natural FastWAM candidates",
        "",
        "| Seed | Baseline success | Learned success | Delta | Progress delta | "
        "Interventions | Fallbacks | Harm |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["natural_per_seed"]:
        lines.append(
            f"| {row['seed']} | {int(row['baseline_task_success'])} | "
            f"{int(row['learned_task_success'])} | {row['task_success_delta']} | "
            f"{row['final_progress_delta']:.4f} | {row['learned_intervention_count']} | "
            f"{row['learned_fallback_count']} | {row['learned_harm_count']} |"
        )
    lines.extend(
        [
            "",
            "Baseline success: "
            f"**{natural['baseline_success']['successes']}/"
            f"{natural['baseline_success']['total']}**; Learned success: "
            f"**{natural['learned_success']['successes']}/"
            f"{natural['learned_success']['total']}**.",
            f"Paired success delta mean: **{natural['paired_task_success_delta']['mean']:.4f}** "
            f"(exact p={natural['paired_task_success_delta']['exact_sign_flip_pvalue']:.4f}).",
            f"Fallback rate: **{_format(natural['fallback']['rate'])}**; harm "
            f"count: **{natural['harm_count']}**.",
            "Coordination Oracle gain retained: "
            f"**{_format(natural['coordination_oracle_gain_retained'])}**; "
            "task-success Oracle gain retained: "
            f"**{_format(natural['task_success_oracle_gain_retained'])}**.",
            "",
            "## Controlled structured stress",
            "",
            "| Seed | Stress valid | Learned valid | Rescue | Integrity |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["controlled_per_seed"]:
        lines.append(
            f"| {row['seed']} | {int(bool(row.get('stress_coordination_valid')))} | "
            f"{int(bool(row.get('learned_coordination_valid')))} | "
            f"{int(row['learned_rescue'])} | {int(row['integrity_ok'])} |"
        )
    lines.extend(
        [
            "",
            f"Controlled rescue rate: **{_format(controlled['learned_rescue']['rate'])}**. "
            "This evidence is structured synthetic stress and is not natural-gain evidence.",
            "",
            f"Implementation acceptance: **{report['implementation_acceptance']['passed']}**",
            "Natural success-improvement claim supported: "
            f"**{report['scientific_outcome']['natural_success_improvement_supported']}**",
            "",
            report["statistical_note"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--natural-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--controlled-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-seeds", type=_seed_tuple)
    parser.add_argument("--expected-natural-seeds", type=_seed_tuple)
    parser.add_argument("--expected-controlled-seeds", type=_seed_tuple)
    parser.add_argument("--state-tolerance", type=float, default=1e-6)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    if args.expected_seeds is not None:
        expected_natural_seeds = args.expected_seeds
        expected_controlled_seeds = expected_natural_seeds
    elif (
        args.expected_natural_seeds is not None
        or args.expected_controlled_seeds is not None
    ):
        if (
            args.expected_natural_seeds is None
            or args.expected_controlled_seeds is None
        ):
            parser.error(
                "--expected-natural-seeds and --expected-controlled-seeds must be used together"
            )
        expected_natural_seeds = args.expected_natural_seeds
        expected_controlled_seeds = args.expected_controlled_seeds
    else:
        expected_natural_seeds = (100005, 100006, 100007, 100008)
        expected_controlled_seeds = (100006, 100007, 100008, 100009)
    natural_reports = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.natural_reports
    ]
    controlled_reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.controlled_reports
    ]
    aggregate = aggregate_closed_loop_reports(
        natural_reports,
        controlled_reports,
        expected_natural_seeds=expected_natural_seeds,
        expected_controlled_seeds=expected_controlled_seeds,
        state_tolerance=args.state_tolerance,
    )
    aggregate["source_reports"] = {
        "natural": [str(path.resolve()) for path in args.natural_reports],
        "controlled": [str(path.resolve()) for path in args.controlled_reports],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(_markdown(aggregate), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    return 0 if aggregate["implementation_acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
