#!/usr/bin/env python3
"""Audit diverse-K against prefix-K within persisted M-candidate draws."""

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
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.cowam_root = args.cowam_root.expanduser().resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    sys.path.insert(0, str(args.cowam_root))

    from cowam.evaluation.selection_audit import compare_candidate_selection

    pools = []
    proposal_paths = sorted(args.run_dir.glob("artifacts/**/proposal_candidates.npz"))
    if not proposal_paths:
        parser.error(f"Run has no persisted proposal pools: {args.run_dir}")
    for proposal_path in proposal_paths:
        root = proposal_path.parent
        manifest = json.loads((root / "candidate_manifest.json").read_text())
        proposal_manifest = manifest["proposal"]
        with np.load(proposal_path) as payload:
            actions = np.asarray(payload["actions"], dtype=np.float64)
            draw_ids = [str(value) for value in payload["candidate_ids"]]
        with np.load(root / "base_candidates.npz") as payload:
            selected_ids = [str(value) for value in payload["candidate_ids"]]
        with np.load(root / "observation.npz") as payload:
            initial_state = np.asarray(payload["state"], dtype=np.float64)
        selected_indices = tuple(int(value) for value in proposal_manifest["selected_indices"])
        expected_selected_ids = [draw_ids[index] for index in selected_indices]
        if selected_ids != expected_selected_ids:
            raise ValueError(f"Selected candidate IDs do not match manifest: {root}")
        summary = json.loads((root / "summary.json").read_text())
        comparison = compare_candidate_selection(
            actions,
            selected_indices=selected_indices,
            initial_state=initial_state,
            event_weight=float(proposal_manifest["event_weight"]),
            gripper_open_threshold=float(
                proposal_manifest["gripper_open_threshold"]
            ),
        )
        pools.append(
            {
                "pool_path": str(root),
                "task": summary["task"],
                "seed": summary["seed"],
                "decision_index": summary.get("decision_index"),
                "strategy": proposal_manifest["strategy"],
                "protocol_version": proposal_manifest["protocol_version"],
                "oracle_free": proposal_manifest["oracle_free"],
                "policy_baseline_retained": selected_indices[0] == 0,
                "draw_candidate_ids": draw_ids,
                "selected_candidate_ids": selected_ids,
                "natural": summary["natural"],
                "comparison": comparison,
            }
        )

    aggregate = {
        "pool_count": len(pools),
        "draw_candidate_count": sum(
            pool["comparison"]["draw_count"] for pool in pools
        ),
        "selected_candidate_count": sum(
            pool["comparison"]["selected_count"] for pool in pools
        ),
        "all_manifests_oracle_free": all(pool["oracle_free"] for pool in pools),
        "protocol_versions": sorted({pool["protocol_version"] for pool in pools}),
        "all_policy_baselines_retained": all(
            pool["policy_baseline_retained"] for pool in pools
        ),
        "mean_pairwise_joint": {
            subset: _mean(
                [
                    pool["comparison"][subset]["pairwise_mean_abs"]["joint"]["mean"]
                    for pool in pools
                ]
            )
            for subset in ("prefix", "selected")
        },
        "pools_with_increased_pairwise_joint": sum(
            pool["comparison"]["delta"]["pairwise_mean_abs"]["joint"] > 0.0
            for pool in pools
        ),
        "mean_selection_distance": {
            subset: {
                statistic: _mean(
                    [
                        pool["comparison"]["selection_distance"][subset][statistic]
                        for pool in pools
                    ]
                )
                for statistic in ("min", "mean", "max")
            }
            for subset in ("prefix", "selected")
        },
        "pools_with_increased_min_selection_distance": sum(
            pool["comparison"]["delta"]["selection_distance"]["min"] > 0.0
            for pool in pools
        ),
        "mean_gripper_unique_transition_step_count": {
            subset: {
                agent: _mean(
                    [
                        pool["comparison"][subset]["gripper"][agent][
                            "unique_transition_step_count"
                        ]
                        for pool in pools
                    ]
                )
                for agent in ("left", "right")
            }
            for subset in ("prefix", "selected")
        },
        "pools_with_increased_gripper_event_diversity": {
            agent: sum(
                pool["comparison"]["delta"][
                    "gripper_unique_transition_step_count"
                ][agent]
                > 0
                for pool in pools
            )
            for agent in ("left", "right")
        },
        "selected_ivji_count": sum(pool["natural"]["ivji_count"] for pool in pools),
    }
    report = {
        "schema_version": "0.1.0",
        "source_run_dir": str(args.run_dir),
        "aggregate": aggregate,
        "pools": pools,
        "ok": bool(
            pools
            and aggregate["all_manifests_oracle_free"]
            and aggregate["all_policy_baselines_retained"]
        ),
    }
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
