#!/usr/bin/env python3
"""Aggregate calibrated Learned-CoWAM reports across training seeds."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any

_T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


def _t_critical(degrees_of_freedom: int) -> float:
    if degrees_of_freedom in _T_975:
        return _T_975[degrees_of_freedom]
    lower = max((key for key in _T_975 if key < degrees_of_freedom), default=1)
    upper = min((key for key in _T_975 if key > degrees_of_freedom), default=30)
    if degrees_of_freedom > 30:
        return 1.96
    fraction = (degrees_of_freedom - lower) / (upper - lower)
    return _T_975[lower] + fraction * (_T_975[upper] - _T_975[lower])


def aggregate_values(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot aggregate an empty value list")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return {
            "count": 1,
            "mean": mean,
            "standard_deviation": 0.0,
            "ci95_low": mean,
            "ci95_high": mean,
        }
    standard_deviation = statistics.stdev(values)
    half_width = _t_critical(len(values) - 1) * standard_deviation / math.sqrt(len(values))
    return {
        "count": len(values),
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def exact_sign_flip_pvalue(differences: list[float]) -> float:
    """Two-sided exact paired randomization test over training seeds."""
    if not differences or all(value == 0.0 for value in differences):
        return 1.0
    observed = abs(statistics.fmean(differences))
    exceed = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted = abs(
            statistics.fmean(
                value * sign for value, sign in zip(differences, signs, strict=True)
            )
        )
        exceed += int(permuted >= observed - 1e-12)
        total += 1
    return exceed / total


def _coordination(report: dict[str, Any], model: str) -> dict[str, Any]:
    return report["candidate_metrics"][model]["events"]["coordination_failure"]


def _extract_metrics(report: dict[str, Any]) -> dict[str, float]:
    learned = report["candidate_metrics"]["learned_future"]
    coordination = learned["events"]["coordination_failure"]
    ivji = learned["coordination_on_ivji"]
    boundary = learned["boundary_pair_ranking"]
    return {
        "coordination_auprc": float(coordination["auprc"]),
        "coordination_auroc": float(coordination["auroc"]),
        "coordination_f1": float(coordination["f1"]),
        "coordination_brier": float(coordination["brier"]),
        "coordination_ece": float(coordination["ece"]),
        "ivji_recall": 1.0 - float(ivji["false_negative_rate"]),
        "boundary_pair_accuracy": float(boundary["accuracy"]),
        "boundary_mean_risk_margin": float(boundary["mean_risk_margin"]),
        "future_mse": float(report["future_mse"]),
        "future_shuffle_auprc_degradation": float(
            report["future_shuffle_auprc_degradation"]
        ),
        "latency_mean_ms": float(report["latency_ms"]["mean"]),
        "latency_p95_ms": float(report["latency_ms"]["p95"]),
    }


def _candidate_signature(report: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            record["group_id"],
            record["candidate_id"],
            record["ivji"],
            tuple(record["targets"].items()),
        )
        for record in report["prediction_records"]
    ]


def _paired_comparison(
    reports: list[dict[str, Any]],
    *,
    baseline: str,
) -> dict[str, Any]:
    auprc_delta = []
    brier_improvement = []
    boundary_margin_delta = []
    for report in reports:
        learned = _coordination(report, "learned_future")
        reference = _coordination(report, baseline)
        learned_boundary = report["candidate_metrics"]["learned_future"][
            "boundary_pair_ranking"
        ]
        reference_boundary = report["candidate_metrics"][baseline][
            "boundary_pair_ranking"
        ]
        auprc_delta.append(float(learned["auprc"] - reference["auprc"]))
        brier_improvement.append(float(reference["brier"] - learned["brier"]))
        boundary_margin_delta.append(
            float(
                learned_boundary["mean_risk_margin"]
                - reference_boundary["mean_risk_margin"]
            )
        )
    return {
        "baseline": baseline,
        "positive_direction": "learned_future_better",
        "auprc_delta": {
            **aggregate_values(auprc_delta),
            "exact_sign_flip_pvalue": exact_sign_flip_pvalue(auprc_delta),
        },
        "brier_improvement": {
            **aggregate_values(brier_improvement),
            "exact_sign_flip_pvalue": exact_sign_flip_pvalue(brier_improvement),
        },
        "boundary_margin_delta": {
            **aggregate_values(boundary_margin_delta),
            "exact_sign_flip_pvalue": exact_sign_flip_pvalue(boundary_margin_delta),
        },
    }


def aggregate_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if len(reports) < 2:
        raise ValueError("At least two seed reports are required")
    seeds = [int(report["training_seed"]) for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be unique")
    signature = _candidate_signature(reports[0])
    if any(_candidate_signature(report) != signature for report in reports[1:]):
        raise ValueError("Reports do not evaluate the identical candidate set")
    per_seed = [
        {"training_seed": seed, **_extract_metrics(report)}
        for seed, report in zip(seeds, reports, strict=True)
    ]
    metric_names = [key for key in per_seed[0] if key != "training_seed"]
    aggregate = {
        name: aggregate_values([float(row[name]) for row in per_seed])
        for name in metric_names
    }
    acceptance_by_seed = []
    for row in per_seed:
        checks = {
            "future_shuffle_degradation": row[
                "future_shuffle_auprc_degradation"
            ]
            >= 0.05,
            "boundary_pair_accuracy": row["boundary_pair_accuracy"] >= 0.75,
            "ivji_recall": row["ivji_recall"] >= 0.75,
            "finite_future_mse": math.isfinite(row["future_mse"]),
        }
        acceptance_by_seed.append(
            {
                "training_seed": row["training_seed"],
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    available_models = set(reports[0]["candidate_metrics"])
    comparison_models = [
        model
        for model in ("current_only", "action_only", "future_action", "oracle_future")
        if model in available_models
    ]
    return {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-multiseed-offline-aggregate",
        "training_seeds": seeds,
        "seed_count": len(seeds),
        "candidate_count_per_seed": len(signature),
        "identical_candidate_set": True,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "paired_comparisons": [
            _paired_comparison(reports, baseline=model) for model in comparison_models
        ],
        "acceptance_by_seed": acceptance_by_seed,
        "all_seeds_pass_acceptance": all(row["passed"] for row in acceptance_by_seed),
        "statistical_note": (
            "Confidence intervals and exact paired tests treat training seeds as the "
            "independent unit. The held-out set is small and shared across seeds; candidate "
            "records are retained for audit, not treated as independent replicates."
        ),
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Learned-CoWAM Multi-seed Offline Results",
        "",
        f"Seeds: {', '.join(str(seed) for seed in report['training_seeds'])}",
        "",
        "| Metric | Mean | Std | 95% CI |",
        "|---|---:|---:|---:|",
    ]
    for name, values in report["aggregate"].items():
        lines.append(
            f"| {name} | {values['mean']:.6f} | "
            f"{values['standard_deviation']:.6f} | "
            f"[{values['ci95_low']:.6f}, {values['ci95_high']:.6f}] |"
        )
    lines.extend(
        [
            "",
            "| Baseline | AUPRC delta | Brier improvement | Boundary-margin delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for comparison in report["paired_comparisons"]:
        lines.append(
            f"| {comparison['baseline']} | "
            f"{comparison['auprc_delta']['mean']:.6f} "
            f"(p={comparison['auprc_delta']['exact_sign_flip_pvalue']:.4f}) | "
            f"{comparison['brier_improvement']['mean']:.6f} "
            f"(p={comparison['brier_improvement']['exact_sign_flip_pvalue']:.4f}) | "
            f"{comparison['boundary_margin_delta']['mean']:.6f} "
            f"(p={comparison['boundary_margin_delta']['exact_sign_flip_pvalue']:.4f}) |"
        )
    lines.extend(
        [
            "",
            f"All seeds pass acceptance: **{report['all_seeds_pass_acceptance']}**",
            "",
            report["statistical_note"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    aggregate = aggregate_reports(reports)
    aggregate["source_reports"] = [str(path.resolve()) for path in args.reports]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(_markdown(aggregate), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    return 0 if aggregate["all_seeds_pass_acceptance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
