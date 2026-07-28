"""Exact persisted-prefix comparison for policy-trajectory experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _run_id(run_dir: Path) -> str:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    return str(meta["run_id"])


def _npz_exact(left_path: Path, right_path: Path) -> dict[str, Any]:
    with np.load(left_path, allow_pickle=False) as left, np.load(
        right_path, allow_pickle=False
    ) as right:
        left_keys = tuple(sorted(left.files))
        right_keys = tuple(sorted(right.files))
        common_keys = sorted(set(left_keys) & set(right_keys))
        arrays = {
            key: bool(np.array_equal(left[key], right[key])) for key in common_keys
        }
    return {
        "left_keys": list(left_keys),
        "right_keys": list(right_keys),
        "keys_exact": left_keys == right_keys,
        "arrays_exact": arrays,
        "exact": bool(
            left_keys == right_keys
            and len(arrays) == len(left_keys)
            and all(arrays.values())
        ),
    }


def compare_policy_prefixes(
    source_run: Path | str,
    target_run: Path | str,
    *,
    replan_count: int,
) -> dict[str, Any]:
    """Compare persisted observations, natural pools, and states exactly."""
    if replan_count <= 0:
        raise ValueError("replan_count must be positive")
    source = Path(source_run).expanduser().resolve()
    target = Path(target_run).expanduser().resolve()
    source_replans = source / "artifacts" / "replans"
    target_replans = target / "artifacts" / "replans"
    replans = []
    for index in range(replan_count):
        name = f"replan-{index:03d}"
        source_root = source_replans / name
        target_root = target_replans / name
        observation = _npz_exact(
            source_root / "observation.npz", target_root / "observation.npz"
        )
        natural_pool = _npz_exact(
            source_root / "natural_candidates.npz",
            target_root / "natural_candidates.npz",
        )
        source_state = json.loads(
            (source_root / "decision_state.json").read_text(encoding="utf-8")
        )
        target_state = json.loads(
            (target_root / "decision_state.json").read_text(encoding="utf-8")
        )
        decision_state_exact = source_state == target_state
        replans.append(
            {
                "replan_index": index,
                "observation": observation,
                "natural_candidate_pool": natural_pool,
                "decision_state_exact": decision_state_exact,
                "exact": bool(
                    observation["exact"]
                    and natural_pool["exact"]
                    and decision_state_exact
                ),
            }
        )

    report = {
        "schema_version": "0.1.0",
        "source_run_id": _run_id(source),
        "target_run_id": _run_id(target),
        "compared_replan_count": replan_count,
        "exact_observation_count": sum(
            replan["observation"]["exact"] for replan in replans
        ),
        "exact_natural_candidate_pool_count": sum(
            replan["natural_candidate_pool"]["exact"] for replan in replans
        ),
        "exact_decision_state_count": sum(
            replan["decision_state_exact"] for replan in replans
        ),
        "replans": replans,
    }
    report["ok"] = bool(all(replan["exact"] for replan in replans))
    return report
