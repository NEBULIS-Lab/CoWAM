#!/usr/bin/env python3
"""Aggregate action and gripper diversity over persisted CoWAM candidate pools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _mean(values: list[float]) -> float:
    return float(np.asarray(values, dtype=np.float64).mean()) if values else 0.0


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

    from cowam.evaluation.diversity import summarize_candidate_actions

    pools = []
    for run_dir in args.run_dir:
        if not run_dir.is_dir():
            parser.error(f"Run directory does not exist: {run_dir}")
        candidate_paths = sorted(run_dir.glob("artifacts/**/base_candidates.npz"))
        if not candidate_paths:
            parser.error(f"Run has no base candidate pools: {run_dir}")
        for candidate_path in candidate_paths:
            root = candidate_path.parent
            with np.load(candidate_path) as payload:
                actions = np.asarray(payload["actions"], dtype=np.float64)
                candidate_ids = [str(value) for value in payload["candidate_ids"]]
            with np.load(root / "observation.npz") as observation:
                initial_state = np.asarray(observation["state"], dtype=np.float64)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            diversity = summarize_candidate_actions(actions, initial_state=initial_state)
            pools.append(
                {
                    "run_id": run_dir.name,
                    "run_dir": str(run_dir),
                    "pool_path": str(root),
                    "task": summary["task"],
                    "seed": summary["seed"],
                    "decision_index": summary.get("decision_index"),
                    "candidate_ids": candidate_ids,
                    "natural": summary["natural"],
                    "diversity": diversity,
                }
            )

    total_candidates = sum(pool["diversity"]["candidate_count"] for pool in pools)
    total_ivji = sum(pool["natural"]["ivji_count"] for pool in pools)
    zero_event_diversity = {
        agent: sum(
            pool["diversity"]["gripper"][agent]["unique_transition_step_count"] <= 1
            for pool in pools
        )
        for agent in ("left", "right")
    }
    aggregate = {
        "pool_count": len(pools),
        "candidate_count": total_candidates,
        "ivji_count": total_ivji,
        "ivji_rate": total_ivji / total_candidates if total_candidates else 0.0,
        "mean_pool_pairwise_mean_abs": {
            component: _mean(
                [pool["diversity"]["pairwise_mean_abs"][component]["mean"] for pool in pools]
            )
            for component in ("joint", "left", "right")
        },
        "mean_pool_endpoint_pairwise_mean_abs": {
            component: _mean(
                [
                    pool["diversity"]["endpoint_pairwise_mean_abs"][component]["mean"]
                    for pool in pools
                ]
            )
            for component in ("joint", "left", "right")
        },
        "pools_with_at_most_one_gripper_transition_time": zero_event_diversity,
    }
    report = {
        "schema_version": "0.1.0",
        "source_run_dirs": [str(path) for path in args.run_dir],
        "aggregate": aggregate,
        "pools": pools,
        "ok": bool(pools and total_candidates),
    }
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
