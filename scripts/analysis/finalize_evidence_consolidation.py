#!/usr/bin/env python3
"""Create the immutable G5 Learned-CoWAM evidence-freeze manifest."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cowam.evaluation.evidence_freeze import (
    artifact_record,
    sha256_file,
    tree_artifacts,
    verify_flat_checksum_manifest,
)
from cowam.evidence_consolidation import validate_finite_report


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _checkpoint_artifacts(ranking: Mapping[str, Any]) -> list[dict[str, Any]]:
    checkpoints = {}
    for source in ("structured", "xwam"):
        for audit in ranking["report_audit"][source]:
            report_path = Path(str(audit["path"])).expanduser().resolve()
            if sha256_file(report_path) != audit["sha256"]:
                raise ValueError(f"Ranking report identity changed: {report_path}")
            report = _load_json(report_path)
            checkpoint = Path(str(report["checkpoint"])).expanduser().resolve()
            expected = str(report["checkpoint_sha256"])
            observed = sha256_file(checkpoint)
            if observed != expected:
                raise ValueError(f"Checkpoint identity changed: {checkpoint}")
            checkpoints[str(checkpoint)] = {
                "path": str(checkpoint),
                "sha256": observed,
                "size_bytes": checkpoint.stat().st_size,
                "training_seed": int(report["training_seed"]),
            }
    return [checkpoints[path] for path in sorted(checkpoints)]


def render_markdown(payload: Mapping[str, Any]) -> str:
    gates = payload["gates"]
    claims = payload["claim_status"]
    return "\n".join(
        [
            "# Learned-CoWAM Evidence Freeze",
            "",
            f"- G0 authority/integrity: **{gates['g0_authority_integrity']}**",
            f"- G1 coordination ranking: **{gates['g1_coordination_ranking']}**",
            f"- G2 future correspondence: **{gates['g2_future_correspondence']}**",
            f"- G3 controlled conversion: "
            f"`{gates['g3_controlled_selector_conversion']}`",
            f"- G4 natural safety: `{gates['g4_natural_safety']}`",
            f"- G5 evidence freeze: **{gates['g5_evidence_freeze']}**",
            "",
            f"- EC1: `{claims['EC1']['status']}`",
            f"- EC2: `{claims['EC2']['status']}`",
            f"- EC3: `{claims['EC3']['status']}`",
            f"- EC4: `{claims['EC4']['status']}`",
            f"- EC5: `{claims['EC5']['status']}`",
            "",
            f"- Bound dataset files: **{payload['artifact_counts']['dataset_files']}**",
            f"- Bound checkpoints: **{payload['artifact_counts']['checkpoints']}**",
            f"- Verified reviewer files: **{payload['artifact_counts']['media_files']}**",
            f"- Framework frozen: **{payload['framework_frozen']}**",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--negative-finalization", type=Path, required=True)
    parser.add_argument("--task-selection", type=Path, required=True)
    parser.add_argument("--seed-audit", type=Path, required=True)
    parser.add_argument("--protocol-freeze", type=Path, required=True)
    parser.add_argument("--power-report", type=Path, required=True)
    parser.add_argument("--operator-interruption", type=Path, required=True)
    parser.add_argument(
        "--pre-ranking-engineering-audit",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--pre-structured-ranking-demotion-audit",
        type=Path,
        required=True,
    )
    parser.add_argument("--xwam-demotion-audit", type=Path, required=True)
    parser.add_argument("--feasibility-audit", type=Path, required=True)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--funnel-report", type=Path, required=True)
    parser.add_argument("--runtime-report", type=Path, required=True)
    parser.add_argument("--claim-ledger", type=Path, required=True)
    parser.add_argument("--engineering-audit", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--media-checksums", type=Path, required=True)
    parser.add_argument("--review-index", type=Path, required=True)
    parser.add_argument("--scp-command", type=Path, required=True)
    parser.add_argument("--paper-pdf", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite the evidence freeze")

    named_paths = {
        "protocol": args.protocol_config,
        "plan": args.plan,
        "negative_finalization": args.negative_finalization,
        "task_selection": args.task_selection,
        "seed_audit": args.seed_audit,
        "protocol_freeze": args.protocol_freeze,
        "power_report": args.power_report,
        "operator_interruption": args.operator_interruption,
        "pre_ranking_engineering": args.pre_ranking_engineering_audit,
        "pre_structured_ranking_demotion": (
            args.pre_structured_ranking_demotion_audit
        ),
        "xwam_demotion": args.xwam_demotion_audit,
        "feasibility": args.feasibility_audit,
        "ranking": args.ranking_report,
        "funnel": args.funnel_report,
        "runtime": args.runtime_report,
        "claim_ledger": args.claim_ledger,
        "engineering": args.engineering_audit,
        "review_index": args.review_index,
        "scp_command": args.scp_command,
        "paper_pdf": args.paper_pdf,
    }
    paths = {
        name: path.expanduser().resolve() for name, path in named_paths.items()
    }
    reports = {
        name: _load_json(paths[name])
        for name in (
            "protocol",
            "negative_finalization",
            "task_selection",
            "seed_audit",
            "protocol_freeze",
            "power_report",
            "operator_interruption",
            "pre_ranking_engineering",
            "pre_structured_ranking_demotion",
            "xwam_demotion",
            "feasibility",
            "ranking",
            "funnel",
            "runtime",
            "claim_ledger",
            "engineering",
        )
    }
    protocol = reports["protocol"]
    ranking = reports["ranking"]
    claim_ledger = reports["claim_ledger"]
    plan_digest = sha256_file(paths["plan"])
    media = verify_flat_checksum_manifest(args.media_checksums)
    dataset_root = args.dataset_root.expanduser().resolve()
    dataset_files = tree_artifacts(dataset_root)
    checkpoints = _checkpoint_artifacts(ranking)

    integrity_checks = {
        "plan_digest_frozen": plan_digest
        == protocol["authority"]["plan_sha256"],
        "negative_finalization": reports["negative_finalization"].get("ok")
        is True,
        "task_selection": reports["task_selection"].get("ok") is True,
        "fresh_seeds": reports["seed_audit"].get("ok") is True,
        "protocol_frozen_pre_execution": reports["protocol_freeze"].get("ok")
        is True,
        "power_frozen": reports["power_report"].get("ok") is True,
        "operator_interruption_retained": reports[
            "operator_interruption"
        ].get("ok")
        is True
        and reports["operator_interruption"].get("scientific_attempt") is False
        and reports["operator_interruption"]["observed_state"][
            "candidate_or_label_outcomes_persisted"
        ]
        is False,
        "pre_ranking_engineering_audited": reports[
            "pre_ranking_engineering"
        ].get("ok")
        is True
        and reports["pre_ranking_engineering"].get("protocol_amendment") is False
        and reports["pre_ranking_engineering"].get("method_amendment") is False
        and all(
            reports["pre_ranking_engineering"]
            .get("scientific_invariants", {})
            .values()
        ),
        "pre_structured_ranking_demotion_audited": reports[
            "pre_structured_ranking_demotion"
        ].get("ok")
        is True
        and reports["pre_structured_ranking_demotion"].get(
            "protocol_amendment"
        )
        is False
        and reports["pre_structured_ranking_demotion"].get(
            "method_amendment"
        )
        is False
        and reports["pre_structured_ranking_demotion"].get(
            "reporting_closure_only"
        )
        is True
        and all(
            reports["pre_structured_ranking_demotion"]
            .get("scientific_invariants", {})
            .values()
        ),
        "xwam_source_terminally_demoted": reports["xwam_demotion"].get("ok")
        is True
        and reports["xwam_demotion"]["decision"][
            "paired_source_confirmation_complete"
        ]
        is False
        and reports["xwam_demotion"]["decision"][
            "xwam_fresh_ranking_claim_eligible"
        ]
        is False
        and reports["xwam_demotion"]["decision"][
            "another_retry_or_protocol_variant_allowed"
        ]
        is False
        and ranking.get("closure_mode")
        == "structured_complete_xwam_demoted",
        "feasibility_complete": reports["feasibility"].get("complete") is True,
        "ranking_complete": ranking.get("ok") is True,
        "funnel_complete": reports["funnel"].get("ok") is True,
        "runtime_complete": reports["runtime"].get("ok") is True,
        "claim_ledger_freezes": claim_ledger["freeze_decision"][
            "framework_can_freeze"
        ]
        is True,
        "all_broad_claims_excluded": all(
            claim_ledger["explicitly_excluded"].values()
        ),
        "task_transfer_prohibited": protocol["task_portfolio"][
            "task_transfer_claim_allowed"
        ]
        is False,
        "engineering_checks": reports["engineering"].get("ok") is True,
        "media_checksums": media["ok"] is True and media["flat"] is True,
        "paper_nonempty": paths["paper_pdf"].stat().st_size > 0,
        "dataset_bound": bool(dataset_files),
        "three_checkpoints_bound": len(checkpoints) == 3,
    }
    if not all(integrity_checks.values()):
        failed = sorted(
            name for name, passed in integrity_checks.items() if not passed
        )
        raise ValueError(f"Evidence freeze integrity checks failed: {failed}")

    closed_loop_authorized = bool(
        ranking["gates"]["closed_loop_authorized"]
    )
    if closed_loop_authorized:
        raise ValueError(
            "G1/G2 passed; EC-R3/R4 must be completed before evidence freeze"
        )
    selector_status = reports["funnel"]["stages"]["selector_conversion"][
        "status"
    ]
    execution_status = reports["funnel"]["stages"]["execution_retention"][
        "status"
    ]
    if selector_status != "sealed_by_g1_g2" or execution_status != "sealed_by_g1_g2":
        raise ValueError("Closed-loop stages must remain sealed after gate failure")

    payload = {
        "schema_version": "0.1.0",
        "freeze_id": "Learned-CoWAM-evidence-consolidation-G5",
        "authority": {
            name: artifact_record(path) for name, path in paths.items()
        },
        "integrity_checks": integrity_checks,
        "gates": {
            "g0_authority_integrity": True,
            "g1_coordination_ranking": bool(ranking["gates"]["g1_passed"]),
            "g2_future_correspondence": bool(ranking["gates"]["g2_passed"]),
            "g3_controlled_selector_conversion": selector_status,
            "g4_natural_safety": execution_status,
            "g5_evidence_freeze": True,
        },
        "claim_status": claim_ledger["claims"],
        "excluded_claims": claim_ledger["explicitly_excluded"],
        "source_demotion": reports["xwam_demotion"],
        "statistics": {
            "independent_unit": ranking["independent_unit"],
            "multiplicity": ranking["multiplicity"],
            "source_results": ranking["sources"],
        },
        "datasets": {
            "root": str(dataset_root),
            "files": dataset_files,
        },
        "checkpoints": checkpoints,
        "reviewer_media": media,
        "artifact_counts": {
            "dataset_files": len(dataset_files),
            "checkpoints": len(checkpoints),
            "media_files": int(media["file_count"]),
        },
        "framework_frozen": True,
        "broad_scale_experiments_authorized": False,
        "method_or_threshold_tuning_allowed": False,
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
