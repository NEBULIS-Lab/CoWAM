#!/usr/bin/env python3
"""Audit EC-R5 when the fresh X-WAM scientific source is incomplete."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cowam.evaluation.runtime_reproducibility import (
    audit_a13_online_offline,
    audit_a19_exact_arrays,
    audit_current_xwam_cold_start,
)
from cowam.evidence_consolidation import validate_finite_report
from scripts.analysis.audit_evidence_runtime_reproducibility import _artifact


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def render_markdown(payload: Mapping[str, Any]) -> str:
    a13 = payload["audits"]["a13_online_offline"]
    a19 = payload["audits"]["a19_exact_xwam"]
    cold = payload["audits"]["current_xwam_cold_start"]
    return "\n".join(
        [
            "# Evidence Consolidation EC-R5",
            "",
            f"- Overall engineering reproducibility: **{payload['ok']}**",
            f"- A13 online/offline rows: **{a13['row_count']}**, "
            f"maximum event error `{a13['maximum_event_absolute_error']}`",
            f"- A19 exact X-WAM arrays: **{a19['array_count']}/7**",
            f"- Current cold-start requests: "
            f"**{cold['request_count']}/{cold['expected_request_count']}** "
            "complete groups",
            "- Fresh X-WAM scientific ranking: "
            "`demoted_incomplete_source`",
            "- Runtime role: typed-interface and reproducibility evidence only; "
            "not a cross-proposer or fresh-ranking quality comparison.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--a13-online-offline", type=Path, required=True)
    parser.add_argument("--a19-exact-parity", type=Path, required=True)
    parser.add_argument("--xwam-server-status", type=Path, required=True)
    parser.add_argument("--xwam-server-log", type=Path, required=True)
    parser.add_argument("--xwam-demotion-audit", type=Path, required=True)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite EC-R5 audit")

    protocol_path = args.protocol_config.expanduser().resolve()
    a13_path = args.a13_online_offline.expanduser().resolve()
    a19_path = args.a19_exact_parity.expanduser().resolve()
    status_path = args.xwam_server_status.expanduser().resolve()
    log_path = args.xwam_server_log.expanduser().resolve()
    demotion_path = args.xwam_demotion_audit.expanduser().resolve()
    ranking_path = args.ranking_report.expanduser().resolve()
    protocol = _load_json(protocol_path)
    a13_report = _load_json(a13_path)
    a19_report = _load_json(a19_path)
    status = _load_json(status_path)
    demotion = _load_json(demotion_path)
    ranking = _load_json(ranking_path)

    expected_collection = (
        Path(str(protocol["authority"]["plan"])).name
        == "evidence_consolidation_plan_v1.md"
        and protocol["task_portfolio"]["task_transfer_claim_allowed"] is False
    )
    expected_requests = int(demotion["complete_group_count"])
    audits = {
        "a13_online_offline": audit_a13_online_offline(a13_report),
        "a19_exact_xwam": audit_a19_exact_arrays(a19_report),
        "current_xwam_cold_start": audit_current_xwam_cold_start(
            status,
            expected_request_count=expected_requests,
        ),
    }
    integration_checks = {
        "protocol_scope": expected_collection,
        "demotion_audit_complete": demotion.get("ok") is True,
        "xwam_source_incomplete": demotion["decision"][
            "paired_source_confirmation_complete"
        ]
        is False,
        "fresh_xwam_ranking_ineligible": demotion["decision"][
            "xwam_fresh_ranking_claim_eligible"
        ]
        is False,
        "requests_match_complete_groups": int(status["request_count"])
        == expected_requests,
        "ranking_terminal_closure": ranking.get("ok") is True
        and ranking.get("closure_mode")
        == "structured_complete_xwam_demoted",
        "closed_loop_sealed": ranking["gates"][
            "closed_loop_authorized"
        ]
        is False,
        "server_log_nonempty": log_path.stat().st_size > 0,
    }
    payload = {
        "schema_version": "0.1.0",
        "audit_id": (
            "Learned-CoWAM-evidence-consolidation-"
            "EC-R5-source-demotion"
        ),
        "closure_mode": "structured_complete_xwam_demoted",
        "scientific_role": "runtime_reproducibility_and_typed_interface_only",
        "cross_proposer_quality_claim_allowed": False,
        "fresh_xwam_ranking_claim_allowed": False,
        "authority": {
            "protocol": _artifact(protocol_path),
            "a13_online_offline": _artifact(a13_path),
            "a19_exact_parity": _artifact(a19_path),
            "xwam_server_status": _artifact(status_path),
            "xwam_server_log": _artifact(log_path),
            "xwam_demotion": _artifact(demotion_path),
            "ranking": _artifact(ranking_path),
        },
        "audits": audits,
        "integration_checks": integration_checks,
        "ok": bool(
            all(audit["ok"] for audit in audits.values())
            and all(integration_checks.values())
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
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
