#!/usr/bin/env python3
"""Audit the frozen paired-success power assumptions in a v0.3 protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cowam.evaluation.paired_stats import (
    exact_mcnemar_power,
    minimum_pair_count_for_power,
)
from cowam.protocol import assignments, load_protocol, protocol_digest


def build_power_report(protocol_path: Path) -> dict[str, object]:
    protocol = load_protocol(protocol_path)
    power = protocol["power"]
    primary_count = int(power["primary_comparison_count"])
    conservative_alpha = float(power["familywise_alpha"]) / primary_count
    rescue_probability = float(power["assumed_rescue_probability"])
    harm_probability = float(power["assumed_harm_probability"])
    target_power = float(power["target_power"])
    minimum_pairs, achieved_power = minimum_pair_count_for_power(
        rescue_probability=rescue_probability,
        harm_probability=harm_probability,
        alpha=conservative_alpha,
        target_power=target_power,
    )
    split_power = {}
    for split_role in ("discovery", "evaluation"):
        pair_count = len(assignments(protocol, split_role))
        split_power[split_role] = {
            "pair_count": pair_count,
            "exact_power": exact_mcnemar_power(
                pair_count,
                rescue_probability=rescue_probability,
                harm_probability=harm_probability,
                alpha=conservative_alpha,
            ),
        }
    per_task_evaluation = len(assignments(protocol, "evaluation")) // len(
        protocol["tasks"]
    )
    return {
        "schema_version": "0.1.0",
        "protocol_path": str(protocol_path.expanduser().resolve()),
        "protocol_sha256": protocol_digest(protocol_path),
        "test": "exact_two_sided_mcnemar",
        "alpha_policy": "bonferroni_conservative_bound_for_holm_family",
        "conservative_alpha": conservative_alpha,
        "assumptions": power,
        "minimum_pairs_for_target_power": minimum_pairs,
        "power_at_minimum_pairs": achieved_power,
        "split_power": split_power,
        "per_task_evaluation": {
            "pair_count": per_task_evaluation,
            "exact_power": exact_mcnemar_power(
                per_task_evaluation,
                rescue_probability=rescue_probability,
                harm_probability=harm_probability,
                alpha=conservative_alpha,
            ),
            "scope": "descriptive_task_level_not_primary_pooled_test",
        },
        "passes": split_power["evaluation"]["exact_power"] >= target_power,
    }


def render_markdown(report: dict[str, object]) -> str:
    split_power = report["split_power"]
    per_task = report["per_task_evaluation"]
    assumptions = report["assumptions"]
    return "\n".join(
        [
            "# Learned-CoWAM v0.3 Paired-Success Power Audit",
            "",
            f"- Protocol SHA-256: `{report['protocol_sha256']}`",
            f"- Conservative per-comparison alpha: {report['conservative_alpha']:.4f}",
            "- Alternative: "
            f"rescue={assumptions['assumed_rescue_probability']:.3f}, "
            f"harm={assumptions['assumed_harm_probability']:.3f}, "
            f"risk difference={assumptions['minimum_effect_risk_difference']:.3f}",
            f"- Minimum pairs for target power: {report['minimum_pairs_for_target_power']}",
            f"- Discovery: {split_power['discovery']['pair_count']} pairs, "
            f"power={split_power['discovery']['exact_power']:.4f}",
            f"- Evaluation: {split_power['evaluation']['pair_count']} pairs, "
            f"power={split_power['evaluation']['exact_power']:.4f}",
            f"- Per-task evaluation: {per_task['pair_count']} pairs, "
            f"power={per_task['exact_power']:.4f} (descriptive only)",
            f"- Gate pass: **{report['passes']}**",
            "",
            "Power is conditional on the frozen discordant-pair assumptions. "
            "Observed discovery discordance must be reported before evaluation unlock.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()
    report = build_power_report(args.protocol_config)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
