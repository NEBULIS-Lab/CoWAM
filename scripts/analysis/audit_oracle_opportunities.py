#!/usr/bin/env python3
"""Audit natural fixed pools for genuine Oracle selection opportunities."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _counts(pools: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pool_count": len(pools),
        "candidate_count": sum(pool["candidate_count"] for pool in pools),
        "pools_with_valid_alternative": sum(
            bool(pool["valid_alternative_candidate_ids"]) for pool in pools
        ),
        "pools_with_successful_alternative": sum(
            bool(pool["successful_alternative_candidate_ids"]) for pool in pools
        ),
        "baseline_coordination_invalid_count": sum(
            not pool["baseline_coordination_valid"] for pool in pools
        ),
        "baseline_task_failure_count": sum(not pool["baseline_task_success"] for pool in pools),
        "oracle_selection_changed_count": sum(pool["oracle_selection_changed"] for pool in pools),
        "coordination_rescue_opportunity_count": sum(
            pool["coordination_rescue_opportunity"] for pool in pools
        ),
        "task_rescue_opportunity_count": sum(pool["task_rescue_opportunity"] for pool in pools),
        "oracle_coordination_rescue_count": sum(
            pool["oracle_coordination_rescue"] for pool in pools
        ),
        "oracle_task_rescue_count": sum(pool["oracle_task_rescue"] for pool in pools),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.cowam_root = args.cowam_root.expanduser().resolve()
    args.run_dir = [path.expanduser().resolve() for path in args.run_dir]
    args.report = args.report.expanduser().resolve()
    sys.path.insert(0, str(args.cowam_root))

    from cowam.evaluation.opportunity_audit import summarize_selection_opportunity

    pools = []
    for run_dir in args.run_dir:
        if not run_dir.is_dir():
            parser.error(f"Run directory does not exist: {run_dir}")
        for outcomes_path in sorted(run_dir.glob("artifacts/**/outcomes.json")):
            payload = json.loads(outcomes_path.read_text(encoding="utf-8"))
            if "natural" not in payload:
                continue
            outcomes = payload["natural"]
            if not outcomes:
                continue
            opportunity = summarize_selection_opportunity(outcomes)
            pools.append(
                {
                    "source_run_id": run_dir.name,
                    "pool_path": str(outcomes_path.parent),
                    "task": str(outcomes[0]["task"]),
                    "episode_id": str(outcomes[0]["episode_id"]),
                    "evidence_scope": "natural_policy",
                    **opportunity,
                }
            )
    if not pools:
        parser.error("No persisted natural candidate pools were found")

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pool in pools:
        by_task[pool["task"]].append(pool)
    aggregate = {
        **_counts(pools),
        "evidence_scope": "natural_policy",
        "by_task": {task: _counts(task_pools) for task, task_pools in sorted(by_task.items())},
    }
    report = {
        "schema_version": "0.1.0",
        "source_run_dirs": [str(path) for path in args.run_dir],
        "aggregate": aggregate,
        "pools": pools,
        "ok": bool(pools),
    }
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
