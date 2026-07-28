#!/usr/bin/env python3
"""Apply E14 claim-family semantics to the generic coordination aggregate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    aggregate = json.loads(args.aggregate.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    acceptance = protocol["acceptance"]
    primary_families = [
        family
        for family, spec in protocol["stress_families"].items()
        if spec.get("claim_role") == "primary"
    ]
    induced = sum(
        aggregate["family_summary"].get(family, {}).get(
            "target_failure_induction_rate",
            0.0,
        )
        >= acceptance["minimum_target_failure_induction_rate_per_primary_family"]
        for family in primary_families
    )
    aggregate["primary_claim_families"] = primary_families
    aggregate["exploratory_families"] = [
        family
        for family, spec in protocol["stress_families"].items()
        if spec.get("claim_role") != "primary"
    ]
    aggregate["gates"]["minimum_primary_families_induced"] = (
        induced >= acceptance["minimum_primary_families_induced"]
    )
    aggregate["claim_pass"] = all(aggregate["gates"].values())
    args.aggregate.write_text(
        json.dumps(aggregate, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# E14 Event-Conditioned Coordination-Validity Aggregate",
        "",
        f"- Complete: {aggregate['complete_scientific_cases']}/{aggregate['expected_cases']}",
        f"- Primary method: `{aggregate['primary_method']}`",
        f"- Primary families: `{', '.join(primary_families)}`",
        f"- Claim pass: `{aggregate['claim_pass']}`",
        f"- Strongest non-Oracle baseline: `{aggregate['strongest_non_oracle_baseline']}`",
        f"- Exact McNemar p: `{aggregate['mcnemar']['pvalue']:.6g}`",
        "",
        "## Families",
        "",
        "| Family | Role | Complete | Target induction | Opportunities | Primary rescue |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for family, spec in protocol["stress_families"].items():
        summary = aggregate["family_summary"].get(family, {})
        lines.append(
            f"| {family} | {spec.get('claim_role', 'unspecified')} | "
            f"{summary.get('complete', 0)} | "
            f"{summary.get('target_failure_induction_rate', 0.0):.3f} | "
            f"{summary.get('recoverable_opportunities', 0)} | "
            f"{summary.get('primary_rescue_recall', 0.0):.3f} |"
        )
    lines.extend(["", "## Gates", ""])
    lines.extend(
        f"- `{name}`: `{passed}`" for name, passed in aggregate["gates"].items()
    )
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
