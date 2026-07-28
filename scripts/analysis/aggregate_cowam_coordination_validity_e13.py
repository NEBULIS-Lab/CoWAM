#!/usr/bin/env python3
"""Aggregate frozen E13 state-conditioned coordination-validity evidence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import binomtest


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    primary_method = str(protocol["primary_method"])
    rows = []
    missing = []
    for assignment in matrix["assignments"]:
        family = assignment["stress_family"]
        task = assignment["task"]
        seed = int(assignment["seed"])
        report_path = (
            args.runs_root / f"{family}__{task}__seed-{seed}" / "metrics.json"
        )
        if not report_path.is_file():
            missing.append(str(report_path))
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        evaluation = report.get("full_evaluation")
        if not evaluation:
            missing.append(str(report_path))
            continue
        positive = {
            row["method"]: row
            for row in evaluation["rows"]
            if row["stratum"] == "opportunity_positive"
        }
        negative = {
            row["method"]: row
            for row in evaluation["rows"]
            if row["stratum"] == "opportunity_negative"
        }
        target = assignment["target_failure_mode"]
        baseline_failures = positive["always_abstain"]["baseline"]["failure_modes"]
        rows.append(
            {
                **assignment,
                "report": str(report_path),
                "case_ok": bool(report.get("ok")),
                "target_failure_induced": target in baseline_failures,
                "stress_coordination_invalid": not bool(
                    positive["always_abstain"]["baseline"]["coordination_valid"]
                ),
                "recoverable_opportunity": bool(
                    positive["always_abstain"]["recoverable_opportunity"]
                ),
                "positive": positive,
                "negative": negative,
            }
        )

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[row["stress_family"]].append(row)
    family_summary = {}
    for family, family_rows in by_family.items():
        opportunities = [row for row in family_rows if row["recoverable_opportunity"]]
        rescues = sum(
            bool(row["positive"][primary_method]["rescue"]) for row in opportunities
        )
        family_summary[family] = {
            "complete": len(family_rows),
            "target_failure_induced": sum(
                row["target_failure_induced"] for row in family_rows
            ),
            "target_failure_induction_rate": sum(
                row["target_failure_induced"] for row in family_rows
            )
            / len(family_rows),
            "stress_invalid_rate": sum(
                row["stress_coordination_invalid"] for row in family_rows
            )
            / len(family_rows),
            "recoverable_opportunities": len(opportunities),
            "primary_rescues": rescues,
            "primary_rescue_recall": (
                rescues / len(opportunities) if opportunities else 0.0
            ),
        }

    methods = sorted(
        {
            method
            for row in rows
            for method in row["positive"]
            if method != "oracle"
        }
    )
    opportunity_rows = [row for row in rows if row["recoverable_opportunity"]]
    method_summary = {}
    for method in methods:
        valid_negative_rows = [
            row
            for row in rows
            if row["negative"][method]["baseline"]["coordination_valid"]
        ]
        rescues = sum(
            bool(row["positive"][method]["rescue"]) for row in opportunity_rows
        )
        false_interventions = sum(
            bool(row["negative"][method]["false_intervention"])
            for row in valid_negative_rows
        )
        harmful = sum(
            bool(row["negative"][method]["harmful_intervention"])
            for row in valid_negative_rows
        )
        method_summary[method] = {
            "opportunity_count": len(opportunity_rows),
            "positive_rescues": rescues,
            "positive_rescue_recall": (
                rescues / len(opportunity_rows) if opportunity_rows else 0.0
            ),
            "valid_negative_count": len(valid_negative_rows),
            "negative_false_interventions": false_interventions,
            "negative_false_intervention_rate": (
                false_interventions / len(valid_negative_rows)
                if valid_negative_rows
                else 0.0
            ),
            "negative_harmful_interventions": harmful,
            "negative_harmful_intervention_rate": (
                harmful / len(valid_negative_rows) if valid_negative_rows else 0.0
            ),
        }

    competitors = [
        method
        for method in methods
        if method not in {primary_method, "always_abstain"}
    ]
    strongest = max(
        competitors,
        key=lambda method: method_summary[method]["positive_rescue_recall"],
        default=None,
    )
    discordant_primary = discordant_baseline = 0
    if strongest is not None:
        for row in opportunity_rows:
            primary = bool(row["positive"][primary_method]["rescue"])
            baseline = bool(row["positive"][strongest]["rescue"])
            discordant_primary += primary and not baseline
            discordant_baseline += baseline and not primary
    discordant_total = discordant_primary + discordant_baseline
    pvalue = (
        float(
            binomtest(
                min(discordant_primary, discordant_baseline),
                discordant_total,
                0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant_total
        else 1.0
    )
    acceptance = protocol["acceptance"]
    primary_families = [
        family
        for family in protocol["stress_families"]
        if family != "collision_convergence"
    ]
    induced_primary = sum(
        family in family_summary
        and family_summary[family]["target_failure_induction_rate"]
        >= acceptance["minimum_target_failure_induction_rate_per_primary_family"]
        for family in primary_families
    )
    primary = method_summary.get(primary_method, {})
    best_rate = (
        method_summary[strongest]["positive_rescue_recall"] if strongest else 0.0
    )
    gates = {
        "minimum_complete": len(rows)
        >= acceptance["minimum_complete_task_seed_clusters"],
        "minimum_primary_families_induced": induced_primary
        >= acceptance["minimum_primary_families_induced"],
        "primary_rescue_recall": primary.get("positive_rescue_recall", 0.0)
        >= acceptance["minimum_primary_positive_rescue_recall"],
        "primary_false_intervention": primary.get(
            "negative_false_intervention_rate", 0.0
        )
        <= acceptance["maximum_primary_negative_false_intervention_rate"],
        "primary_harmful_intervention": primary.get(
            "negative_harmful_intervention_rate", 0.0
        )
        <= acceptance["maximum_primary_harmful_intervention_rate"],
        "gain_vs_strongest_baseline": primary.get(
            "positive_rescue_recall", 0.0
        )
        - best_rate
        >= acceptance["minimum_pairwise_gain_vs_best_non_oracle_baseline"],
        "paired_significance": pvalue <= acceptance["significance_alpha"],
    }
    result = {
        "schema_version": "0.2.0",
        "experiment_id": protocol["experiment_id"],
        "primary_method": primary_method,
        "expected_cases": matrix["assignment_count"],
        "complete_scientific_cases": len(rows),
        "missing_cases": missing,
        "family_summary": family_summary,
        "method_summary": method_summary,
        "strongest_non_oracle_baseline": strongest,
        "mcnemar": {
            "primary_only": discordant_primary,
            "baseline_only": discordant_baseline,
            "pvalue": pvalue,
        },
        "gates": gates,
        "claim_pass": all(gates.values()),
    }
    _write_json(args.output, result)
    lines = [
        "# E13 Coordination-Validity Aggregate",
        "",
        f"- Complete: {len(rows)}/{matrix['assignment_count']}",
        f"- Primary method: `{primary_method}`",
        f"- Claim pass: `{result['claim_pass']}`",
        f"- Strongest non-Oracle baseline: `{strongest}`",
        f"- Exact McNemar p: `{pvalue:.6g}`",
        "",
        "## Families",
        "",
        "| Family | Complete | Target induction | Stress invalid | Opportunities | Primary rescue |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family in protocol["stress_families"]:
        summary = family_summary.get(family)
        if summary is None:
            lines.append(f"| {family} | 0 | n/a | n/a | 0 | n/a |")
            continue
        lines.append(
            f"| {family} | {summary['complete']} | "
            f"{summary['target_failure_induction_rate']:.3f} | "
            f"{summary['stress_invalid_rate']:.3f} | "
            f"{summary['recoverable_opportunities']} | "
            f"{summary['primary_rescue_recall']:.3f} |"
        )
    lines.extend(["", "## Gates", ""])
    lines.extend(f"- `{name}`: `{passed}`" for name, passed in gates.items())
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
