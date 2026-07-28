#!/usr/bin/env python3
"""Audit persisted structured handover quartets without counting natural gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.cowam_root = args.cowam_root.expanduser().resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    sys.path.insert(0, str(args.cowam_root))

    from cowam.evaluation.structured_audit import audit_handover_release_pool

    pools = []
    for manifest_path in sorted(args.run_dir.glob("artifacts/**/candidate_manifest.json")):
        state_root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["proposal"]
        if manifest.get("strategy") != "handover-release-quartet":
            continue
        outcomes = json.loads((state_root / "outcomes.json").read_text(encoding="utf-8"))
        labels = json.loads((state_root / "labels.json").read_text(encoding="utf-8"))
        summary = json.loads((state_root / "summary.json").read_text(encoding="utf-8"))
        audit = audit_handover_release_pool(manifest, outcomes["structured"], labels)
        pools.append(
            {
                "pool_path": str(state_root),
                "task": summary["task"],
                "seed": summary["seed"],
                "decision_index": summary["decision_index"],
                **audit,
            }
        )
    if not pools:
        parser.error(f"Run has no structured handover pools: {args.run_dir}")

    aggregate = {
        "pool_count": len(pools),
        "candidate_count": sum(pool["candidate_count"] for pool in pools),
        "coordination_valid_count": sum(pool["coordination_valid_count"] for pool in pools),
        "structured_ivji_count": sum(pool["strict_ivji_count"] for pool in pools),
        "structured_boundary_count": sum(pool["structured_boundary_detected"] for pool in pools),
        "all_integrity_checks_passed": all(pool["integrity_ok"] for pool in pools),
        "evidence_scope": "structured_synthetic",
        "natural_gate_eligible": False,
    }
    report = {
        "schema_version": "0.1.0",
        "source_run_dir": str(args.run_dir),
        "aggregate": aggregate,
        "pools": pools,
        "ok": aggregate["all_integrity_checks_passed"],
    }
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
