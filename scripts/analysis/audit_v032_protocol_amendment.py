#!/usr/bin/env python3
"""Audit the branch-only v0.3.2 Future-Consensus protocol amendment."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from cowam.protocol import load_protocol

UNCHANGED_SECTIONS = (
    "schema_version",
    "tasks",
    "task_portfolio",
    "task_families",
    "instructions",
    "seed_protocol",
    "proposers",
    "runtime",
    "selector",
    "verifier",
    "power",
    "scale_gate",
    "paper_source_layouts",
    "framework_acceptance",
)
FASTWAM_EXPECTED = (
    "fastwam_top1",
    "static_collision",
    "current_only",
    "future_consensus",
    "learned_future",
    "oracle",
)
XWAM_EXPECTED = (
    "xwam_top1",
    "xwam_static_collision",
    "xwam_current_action",
    "xwam_future_consensus",
    "xwam_cowam",
    "xwam_oracle",
)
ADDED_COMPARISONS = (
    ["future_consensus", "learned_future"],
    ["xwam_future_consensus", "xwam_cowam"],
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(
    *,
    parent_path: Path,
    amended_path: Path,
    a21_freeze_path: Path,
) -> dict[str, Any]:
    parent_path = parent_path.expanduser().resolve()
    amended_path = amended_path.expanduser().resolve()
    a21_freeze_path = a21_freeze_path.expanduser().resolve()
    parent = load_protocol(parent_path)
    amended = load_protocol(amended_path)
    freeze = json.loads(a21_freeze_path.read_text(encoding="utf-8"))
    authority = amended["authority"]
    baseline = amended["future_consensus_baseline"]

    parent_statistics = deepcopy(parent["statistics"])
    amended_statistics = deepcopy(amended["statistics"])
    parent_confirmatory = parent_statistics.pop("confirmatory_comparisons")
    amended_confirmatory = amended_statistics.pop("confirmatory_comparisons")
    expected_confirmatory = [
        *parent_confirmatory[:2],
        ADDED_COMPARISONS[0],
        *parent_confirmatory[2:],
        ADDED_COMPARISONS[1],
    ]
    checks = {
        "parent_digest_bound": authority["parent_protocol_sha256"]
        == _sha256(parent_path),
        "parent_path_bound": Path(authority["parent_protocol"]).resolve()
        == parent_path,
        "a21_freeze_digest_bound": authority["future_consensus_freeze_sha256"]
        == _sha256(a21_freeze_path),
        "a21_freeze_path_bound": Path(authority["future_consensus_freeze"]).resolve()
        == a21_freeze_path,
        "a21_engineering_passed": freeze.get("engineering_gate_passed") is True,
        "a21_heldout_free": freeze.get("heldout_accessed") is False,
        "unchanged_scientific_sections": all(
            amended[section] == parent[section] for section in UNCHANGED_SECTIONS
        ),
        "structured_branch_addition_exact": tuple(
            amended["branch_blocks"]["fastwam"]
        )
        == FASTWAM_EXPECTED,
        "xwam_branch_addition_exact": tuple(amended["branch_blocks"]["xwam"])
        == XWAM_EXPECTED,
        "flattened_branch_order_exact": tuple(amended["branches"])
        == (*FASTWAM_EXPECTED, *XWAM_EXPECTED),
        "statistics_unchanged_except_confirmatory": amended_statistics
        == parent_statistics,
        "confirmatory_additions_exact": amended_confirmatory
        == expected_confirmatory,
        "primary_comparisons_unchanged": amended["statistics"][
            "primary_comparisons"
        ]
        == parent["statistics"]["primary_comparisons"],
        "a21_config_digest_bound": baseline["config_sha256"]
        == _sha256(Path(baseline["config"]).resolve()),
        "a21_report_digest_bound": baseline["development_report_sha256"]
        == _sha256(Path(baseline["development_report"]).resolve()),
        "non_oracle_baseline": baseline["uses_oracle_for_selection"] is False,
        "no_performance_gate": baseline["scientific_performance_gate"] is None,
    }
    return {
        "schema_version": "0.3.2",
        "experiment_id": "Learned-CoWAM-v0.3.2-protocol-amendment-audit",
        "parent_protocol": str(parent_path),
        "parent_protocol_sha256": _sha256(parent_path),
        "amended_protocol": str(amended_path),
        "amended_protocol_sha256": _sha256(amended_path),
        "a21_implementation_freeze": str(a21_freeze_path),
        "a21_implementation_freeze_sha256": _sha256(a21_freeze_path),
        "checks": checks,
        "task_count": len(amended["tasks"]),
        "smoke_assignment_count": len(amended["tasks"]),
        "branch_count": len(amended["branches"]),
        "expected_smoke_branch_episode_count": (
            len(amended["tasks"]) * len(amended["branches"])
        ),
        "heldout_accessed": False,
        "broad_discovery_accessed": False,
        "ok": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--amended", type=Path, required=True)
    parser.add_argument("--a21-freeze", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        parent_path=args.parent,
        amended_path=args.amended,
        a21_freeze_path=args.a21_freeze,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
