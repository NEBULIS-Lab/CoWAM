#!/usr/bin/env python3
"""Aggregate the six-stage evidence-consolidation opportunity funnel."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cowam.evaluation.opportunity_funnel import summarize_candidate_pool
from cowam.evidence_consolidation import validate_finite_report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _artifact(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _source_ranking(ranking: Mapping[str, Any], source: str) -> dict[str, Any]:
    result = ranking["sources"][source]
    effects = result["effects"]
    return {
        "status": "measured",
        "task_seed_count": int(result["task_seed_count"]),
        "candidate_count": int(result["candidate_count"]),
        "positive_count": int(result["positive_count"]),
        "cowam_minus_current_action": effects["cowam_minus_current_action"],
        "cowam_minus_future_consensus": effects[
            "cowam_minus_future_consensus"
        ],
        "cowam_minus_no_future": effects["cowam_minus_no_future"],
        "cowam_minus_future_shuffled": effects[
            "cowam_minus_future_shuffled"
        ],
        "cowam_minus_action_future_mismatch": effects[
            "cowam_minus_action_future_mismatch"
        ],
        "g1_positive_effect": bool(result["g1_positive_effect"]),
        "g2_correspondence_pass": bool(result["g2_correspondence_pass"]),
    }


def _sealed_stage(ranking: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": "sealed_by_g1_g2",
        "authorized": False,
        "reason": (
            "EC-R3/R4 require both frozen G1 and G2; no threshold, method, "
            "task, or seed amendment is allowed after observing the result."
        ),
        "g1_passed": bool(ranking["gates"]["g1_passed"]),
        "g2_passed": bool(ranking["gates"]["g2_passed"]),
        "measured_count": 0,
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    feasibility = payload["stages"]["expert_environment_feasibility"]
    lines = [
        "# Evidence Consolidation Opportunity Funnel",
        "",
        "The independent unit is task-seed. Infeasible and infrastructure-failed "
        "assignments remain in the master denominator.",
        "",
        "## Master feasibility",
        "",
        f"- Assigned: **{feasibility['assigned_count']}**",
        f"- Eligible: **{feasibility['eligible_count']}**",
        f"- Expert/environment infeasible: "
        f"**{feasibility['expert_environment_infeasible_count']}**",
        f"- Infrastructure failure: "
        f"**{feasibility['infrastructure_failure_count']}**",
        "",
        "| Source | Eligible task-seeds | Candidate sufficient | "
        "Coordination Oracle headroom | Task-success Oracle headroom | "
        "G1 | G2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for source in ("structured", "xwam"):
        pool = payload["stages"]["candidate_and_oracle"][source]
        counts = pool["stage_counts"]["task_seed"]
        ranking = payload["stages"]["verifier_ranking"][source]
        lines.append(
            f"| {source} | {pool['task_seed_count']} | "
            f"{counts['coordination_candidate_sufficient_count']} | "
            f"{counts['coordination_oracle_headroom_count']} | "
            f"{counts['task_success_oracle_headroom_count']} | "
            f"{ranking['g1_positive_effect']} | "
            f"{ranking['g2_correspondence_pass']} |"
        )
    lines.extend(
        [
            "",
            f"- Closed-loop authorized: "
            f"**{payload['decision']['closed_loop_authorized']}**",
            f"- Selector conversion: "
            f"`{payload['stages']['selector_conversion']['status']}`",
            f"- Execution retention: "
            f"`{payload['stages']['execution_retention']['status']}`",
            f"- Claim wording: `{payload['decision']['claim_wording']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feasibility-audit", type=Path, required=True)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--structured-dataset", type=Path, required=True)
    parser.add_argument("--xwam-dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite opportunity-funnel output")
    feasibility_path = args.feasibility_audit.expanduser().resolve()
    ranking_path = args.ranking_report.expanduser().resolve()
    feasibility = _load_json(feasibility_path)
    ranking = _load_json(ranking_path)
    if feasibility.get("complete") is not True or ranking.get("ok") is not True:
        raise ValueError("Feasibility and ranking reports must be complete")

    pools = {
        "structured": summarize_candidate_pool(args.structured_dataset),
        "xwam": summarize_candidate_pool(args.xwam_dataset),
    }
    task_seed_ids = {
        source: [row["task_seed"] for row in pool["task_seed_rows"]]
        for source, pool in pools.items()
    }
    expected_ids = ranking["sources"]["structured"]["task_seed_ids"]
    same_units = (
        task_seed_ids["structured"]
        == task_seed_ids["xwam"]
        == sorted(expected_ids)
    )
    if not same_units:
        raise ValueError("Funnel datasets do not match frozen ranking units")

    status_counts = feasibility["status_counts"]
    closed_loop_authorized = bool(
        ranking["gates"]["closed_loop_authorized"]
    )
    if closed_loop_authorized:
        raise ValueError(
            "G1/G2 passed: EC-R3/R4 reports are required before funnel closure"
        )
    selector_stage = _sealed_stage(ranking)
    execution_stage = _sealed_stage(ranking)
    payload = {
        "schema_version": "0.1.0",
        "report_id": "Learned-CoWAM-evidence-consolidation-opportunity-funnel",
        "independent_unit": "task_seed",
        "authority": {
            "feasibility": _artifact(feasibility_path),
            "ranking": _artifact(ranking_path),
            "structured_manifest": _artifact(
                args.structured_dataset.expanduser().resolve() / "manifest.json"
            ),
            "structured_groups": _artifact(
                args.structured_dataset.expanduser().resolve() / "groups.jsonl"
            ),
            "xwam_manifest": _artifact(
                args.xwam_dataset.expanduser().resolve() / "manifest.json"
            ),
            "xwam_groups": _artifact(
                args.xwam_dataset.expanduser().resolve() / "groups.jsonl"
            ),
        },
        "stages": {
            "expert_environment_feasibility": {
                "status": "complete",
                "assigned_count": int(feasibility["expected_assignment_count"]),
                "eligible_count": int(feasibility["eligible_assignment_count"]),
                "expert_environment_infeasible_count": int(
                    status_counts["expert_environment_infeasible"]
                ),
                "infrastructure_failure_count": int(
                    status_counts["infrastructure_failure"]
                ),
                "infeasible_retained_in_denominator": bool(
                    feasibility["infeasible_assignments_retained_in_denominator"]
                ),
                "by_task": feasibility["task_counts"],
            },
            "candidate_and_oracle": pools,
            "verifier_ranking": {
                source: _source_ranking(ranking, source)
                for source in ("structured", "xwam")
            },
            "selector_conversion": selector_stage,
            "execution_retention": execution_stage,
        },
        "decision": {
            "same_task_seed_units_across_sources": same_units,
            "g1_passed": bool(ranking["gates"]["g1_passed"]),
            "g2_passed": bool(ranking["gates"]["g2_passed"]),
            "closed_loop_authorized": closed_loop_authorized,
            "claim_wording": str(ranking["gates"]["claim_wording"]),
            "threshold_or_method_tuning_allowed": False,
        },
        "ok": True,
    }
    validate_finite_report(payload)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
