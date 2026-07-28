#!/usr/bin/env python3
"""Close EC-R1/R2 after one confirmatory source is terminally demoted."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cowam.evidence_consolidation import validate_finite_report
from scripts.analysis.aggregate_evidence_ranking import (
    REQUIRED_VARIANTS,
    _load_reports,
    _sha256,
    _source_result,
)

COMPARISONS = (
    "cowam_minus_current_action",
    "cowam_minus_future_consensus",
    "cowam_minus_no_future",
    "cowam_minus_future_shuffled",
    "cowam_minus_action_future_mismatch",
)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _unestimable_effect(reason: str) -> dict[str, Any]:
    return {
        "estimable": False,
        "error": reason,
        "difference": None,
        "confidence_interval": None,
        "two_sided_sign_tail_p_value": None,
    }


def _verify_xwam_demotion(
    audit: Mapping[str, Any],
    *,
    expected_assignment_count: int,
) -> None:
    decision = audit.get("decision", {})
    checks = {
        "audit_ok": audit.get("ok") is True,
        "source": audit.get("source") == "xwam",
        "expected_assignments": int(
            audit.get("expected_assignment_count", -1)
        )
        == expected_assignment_count,
        "source_incomplete": int(audit.get("complete_assignment_count", -1))
        < expected_assignment_count,
        "paired_incomplete": decision.get(
            "paired_source_confirmation_complete"
        )
        is False,
        "ranking_ineligible": decision.get(
            "xwam_fresh_ranking_claim_eligible"
        )
        is False,
        "g1_closed": decision.get("g1_can_pass") is False,
        "closed_loop_sealed": decision.get("ec_r3_r4_authorized") is False,
        "retry_closed": decision.get(
            "another_retry_or_protocol_variant_allowed"
        )
        is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"X-WAM demotion audit failed: {failed}")


def _demoted_source_result(audit: Mapping[str, Any]) -> dict[str, Any]:
    reason = "terminal_source_demotion_before_complete_confirmatory_dataset"
    task_seed_ids = sorted(
        f"{row['task']}:seed-{int(row['seed'])}"
        for row in audit["complete_assignments"]
    )
    return {
        "source": "xwam",
        "status": "demoted_incomplete_source",
        "model_seeds": [],
        "task_seed_count": int(audit["complete_assignment_count"]),
        "expected_task_seed_count": int(audit["expected_assignment_count"]),
        "task_seed_ids": task_seed_ids,
        "candidate_count": int(audit["complete_candidate_count"]),
        "positive_count": None,
        "ensemble_auprc": {
            **{variant: None for variant in REQUIRED_VARIANTS},
            "future_consensus": None,
        },
        "effects": {
            name: _unestimable_effect(reason) for name in COMPARISONS
        },
        "individual_models": [],
        "future_consensus": {
            "status": "not_evaluated_source_demoted",
            "reason": reason,
        },
        "g1_positive_effect": False,
        "g2_correspondence_pass": False,
    }


def render_markdown(payload: Mapping[str, Any]) -> str:
    structured = payload["sources"]["structured"]
    primary = structured["effects"]["cowam_minus_current_action"]
    interval = primary["confidence_interval"]
    interval_text = (
        "n/a"
        if interval is None
        else f"[{interval[0]:.4f}, {interval[1]:.4f}]"
    )
    return "\n".join(
        [
            "# Evidence Consolidation EC-R1/R2 Terminal Closure",
            "",
            "- Confirmatory mode: `structured_complete_xwam_demoted`",
            "- G1 coordination ranking: **False**",
            "- G2 two-source future correspondence: **False**",
            "- EC-R3/R4 authorized: **False**",
            "- Claim wording: `no confirmatory coordination-ranking claim`",
            "",
            "## Structured descriptive result",
            "",
            f"- Task-seeds: **{structured['task_seed_count']}**",
            f"- Candidates / positives: **{structured['candidate_count']} / "
            f"{structured['positive_count']}**",
            f"- CoWAM AUPRC: "
            f"**{structured['ensemble_auprc']['learned_future']:.4f}**",
            f"- Current+Action AUPRC: "
            f"**{structured['ensemble_auprc']['current_only']:.4f}**",
            f"- CoWAM minus Current+Action: "
            f"**{primary['difference']:.4f}**, 95% CI {interval_text}",
            f"- Raw descriptive bootstrap p: "
            f"`{payload['multiplicity']['structured_descriptive_raw_p_value']}`",
            f"- Structured correspondence diagnostic: "
            f"**{structured['g2_correspondence_pass']}**",
            "",
            "## X-WAM terminal status",
            "",
            f"- Complete task-seeds: "
            f"**{payload['sources']['xwam']['task_seed_count']}/"
            f"{payload['sources']['xwam']['expected_task_seed_count']}**",
            "- Fresh ranking is not estimated and the two-source Holm family "
            "is incomplete.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--structured-reports",
        type=Path,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--structured-future-consensus-details",
        type=Path,
        required=True,
    )
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--feasibility-audit", type=Path, required=True)
    parser.add_argument("--xwam-demotion-audit", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite EC-R1/R2 closure")

    protocol_path = args.protocol_config.expanduser().resolve()
    collection_path = args.collection_config.expanduser().resolve()
    feasibility_path = args.feasibility_audit.expanduser().resolve()
    demotion_path = args.xwam_demotion_audit.expanduser().resolve()
    protocol = _load_json(protocol_path)
    feasibility = _load_json(feasibility_path)
    demotion = _load_json(demotion_path)
    expected_units = int(feasibility["eligible_assignment_count"])
    _verify_xwam_demotion(
        demotion,
        expected_assignment_count=expected_units,
    )

    expected_model_seeds = {
        int(value) for value in protocol["verifier"]["model_seeds"]
    }
    structured_reports, structured_audit = _load_reports(
        args.structured_reports,
        source="structured",
        expected_model_seeds=expected_model_seeds,
        protocol_path=protocol_path,
        collection_path=collection_path,
    )
    statistics = protocol["statistics"]
    structured, structured_p = _source_result(
        source="structured",
        reports=structured_reports,
        future_consensus_details=args.structured_future_consensus_details,
        resamples=int(statistics["cluster_bootstrap_samples"]),
        bootstrap_seed=int(statistics["cluster_bootstrap_seed"]),
    )
    structured["status"] = "measured_complete"
    if structured["task_seed_count"] != expected_units:
        raise ValueError("Structured ranking does not cover all eligible units")

    xwam = _demoted_source_result(demotion)
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": (
            "Learned-CoWAM-evidence-consolidation-"
            "EC-R1-R2-terminal-source-demotion"
        ),
        "closure_mode": "structured_complete_xwam_demoted",
        "authority": {
            "protocol": str(protocol_path),
            "protocol_sha256": _sha256(protocol_path),
            "collection": str(collection_path),
            "collection_sha256": _sha256(collection_path),
            "feasibility_audit": str(feasibility_path),
            "feasibility_audit_sha256": _sha256(feasibility_path),
            "xwam_demotion_audit": str(demotion_path),
            "xwam_demotion_audit_sha256": _sha256(demotion_path),
        },
        "independent_unit": "task_seed_cluster",
        "master_denominator": {
            "assignment_count": feasibility["expected_assignment_count"],
            "eligible_assignment_count": expected_units,
            "status_counts": feasibility["status_counts"],
        },
        "same_task_seed_units_across_sources": False,
        "report_audit": {
            "structured": structured_audit,
            "xwam": [],
        },
        "sources": {
            "structured": structured,
            "xwam": xwam,
        },
        "multiplicity": {
            "method": "holm_two_source_primary_family",
            "family_alpha": float(statistics["family_alpha"]),
            "family_complete": False,
            "raw_p_values": {},
            "holm_adjusted_p_values": {},
            "structured_descriptive_raw_p_value": structured_p,
        },
        "gates": {
            "g0_paired_source_complete": False,
            "g1_positive_each_source": False,
            "g1_holm_adjusted_two_source_family": False,
            "g1_passed": False,
            "g2_correspondence_each_source": False,
            "g2_passed": False,
            "closed_loop_authorized": False,
            "claim_wording": "no confirmatory coordination-ranking claim",
            "structured_descriptive_g1_positive": bool(
                structured["g1_positive_effect"]
            ),
            "structured_descriptive_g2_correspondence": bool(
                structured["g2_correspondence_pass"]
            ),
            "threshold_or_method_tuning_allowed": False,
            "terminal_reason": "xwam_repeated_expert_infeasibility",
        },
        "ok": bool(
            feasibility.get("complete") is True
            and demotion.get("ok") is True
            and structured["task_seed_count"] == expected_units
        ),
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
    return 2 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
