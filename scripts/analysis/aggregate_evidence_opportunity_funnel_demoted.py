#!/usr/bin/env python3
"""Close the opportunity funnel after terminal X-WAM source demotion."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cowam.evaluation.opportunity_funnel import summarize_candidate_pool
from cowam.evidence_consolidation import validate_finite_report
from scripts.analysis.aggregate_evidence_opportunity_funnel import (
    _artifact,
    _sealed_stage,
    _source_ranking,
)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def render_markdown(payload: Mapping[str, Any]) -> str:
    feasibility = payload["stages"]["expert_environment_feasibility"]
    structured = payload["stages"]["candidate_and_oracle"]["structured"]
    structured_counts = structured["stage_counts"]["task_seed"]
    xwam = payload["stages"]["candidate_and_oracle"]["xwam"]
    return "\n".join(
        [
            "# Evidence Consolidation Opportunity Funnel",
            "",
            "The independent unit is task-seed. X-WAM is terminally demoted "
            "before confirmatory ranking and is not treated as a six-unit "
            "replacement analysis.",
            "",
            f"- Master assignments: **{feasibility['assigned_count']}**",
            f"- Pre-method eligible: **{feasibility['eligible_count']}**",
            f"- Structured complete task-seeds: "
            f"**{structured['task_seed_count']}**",
            f"- Structured coordination candidate-sufficient: "
            f"**{structured_counts['coordination_candidate_sufficient_count']}**",
            f"- Structured coordination Oracle headroom: "
            f"**{structured_counts['coordination_oracle_headroom_count']}**",
            f"- Structured task-success Oracle headroom: "
            f"**{structured_counts['task_success_oracle_headroom_count']}**",
            f"- X-WAM complete task-seeds before demotion: "
            f"**{xwam['task_seed_count']}/{xwam['expected_task_seed_count']}**",
            "- X-WAM candidate/ranking aggregate: "
            "`not_claim_eligible_source_incomplete`",
            "",
            "- G1/G2 closed-loop authorization: **False**",
            "- Selector conversion: `sealed_by_g1_g2`",
            "- Execution retention: `sealed_by_g1_g2`",
            "- Claim wording: `no confirmatory coordination-ranking claim`",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feasibility-audit", type=Path, required=True)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--structured-dataset", type=Path, required=True)
    parser.add_argument("--xwam-demotion-audit", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite opportunity-funnel output")

    feasibility_path = args.feasibility_audit.expanduser().resolve()
    ranking_path = args.ranking_report.expanduser().resolve()
    demotion_path = args.xwam_demotion_audit.expanduser().resolve()
    feasibility = _load_json(feasibility_path)
    ranking = _load_json(ranking_path)
    demotion = _load_json(demotion_path)
    if (
        feasibility.get("complete") is not True
        or ranking.get("ok") is not True
        or demotion.get("ok") is not True
    ):
        raise ValueError("Feasibility, ranking and demotion must be complete")
    if ranking.get("closure_mode") != "structured_complete_xwam_demoted":
        raise ValueError("Ranking report is not a source-demotion closure")
    if ranking["gates"]["closed_loop_authorized"] is not False:
        raise ValueError("Demoted source cannot authorize closed-loop execution")

    structured = summarize_candidate_pool(args.structured_dataset)
    structured_ids = [
        row["task_seed"] for row in structured["task_seed_rows"]
    ]
    if structured_ids != sorted(
        ranking["sources"]["structured"]["task_seed_ids"]
    ):
        raise ValueError("Structured funnel units do not match ranking")

    status_counts = feasibility["status_counts"]
    selector_stage = _sealed_stage(ranking)
    execution_stage = _sealed_stage(ranking)
    xwam_stage = {
        "status": "demoted_incomplete_source",
        "task_seed_count": int(demotion["complete_assignment_count"]),
        "expected_task_seed_count": int(
            demotion["expected_assignment_count"]
        ),
        "group_count": int(demotion["complete_group_count"]),
        "candidate_count": int(demotion["complete_candidate_count"]),
        "aggregate_claim_eligible": False,
        "reason": "repeated_expert_trajectory_infeasibility",
    }
    payload = {
        "schema_version": "0.1.0",
        "report_id": (
            "Learned-CoWAM-evidence-consolidation-"
            "opportunity-funnel-source-demotion"
        ),
        "closure_mode": "structured_complete_xwam_demoted",
        "independent_unit": "task_seed",
        "authority": {
            "feasibility": _artifact(feasibility_path),
            "ranking": _artifact(ranking_path),
            "structured_manifest": _artifact(
                args.structured_dataset.expanduser().resolve()
                / "manifest.json"
            ),
            "structured_groups": _artifact(
                args.structured_dataset.expanduser().resolve()
                / "groups.jsonl"
            ),
            "xwam_demotion": _artifact(demotion_path),
        },
        "stages": {
            "expert_environment_feasibility": {
                "status": "complete",
                "assigned_count": int(
                    feasibility["expected_assignment_count"]
                ),
                "eligible_count": int(
                    feasibility["eligible_assignment_count"]
                ),
                "expert_environment_infeasible_count": int(
                    status_counts["expert_environment_infeasible"]
                ),
                "infrastructure_failure_count": int(
                    status_counts["infrastructure_failure"]
                ),
                "infeasible_retained_in_denominator": bool(
                    feasibility[
                        "infeasible_assignments_retained_in_denominator"
                    ]
                ),
                "by_task": feasibility["task_counts"],
            },
            "candidate_and_oracle": {
                "structured": structured,
                "xwam": xwam_stage,
            },
            "verifier_ranking": {
                "structured": _source_ranking(ranking, "structured"),
                "xwam": {
                    **xwam_stage,
                    "status": "not_estimated_source_demoted",
                    "g1_positive_effect": False,
                    "g2_correspondence_pass": False,
                },
            },
            "selector_conversion": selector_stage,
            "execution_retention": execution_stage,
        },
        "decision": {
            "same_task_seed_units_across_sources": False,
            "g1_passed": False,
            "g2_passed": False,
            "closed_loop_authorized": False,
            "claim_wording": "no confirmatory coordination-ranking claim",
            "threshold_or_method_tuning_allowed": False,
            "xwam_scientific_source_demoted": True,
        },
        "ok": True,
    }
    validate_finite_report(payload)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
