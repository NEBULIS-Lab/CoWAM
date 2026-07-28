from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cowam.evaluation.prefix_audit import compare_policy_prefixes


def _write_run(root: Path, run_id: str, *, replan_count: int = 2) -> None:
    root.mkdir()
    (root / "meta.json").write_text(
        json.dumps({"run_id": run_id}) + "\n", encoding="utf-8"
    )
    for index in range(replan_count):
        replan = root / "artifacts" / "replans" / f"replan-{index:03d}"
        replan.mkdir(parents=True)
        np.savez_compressed(
            replan / "observation.npz",
            state=np.full(14, index, dtype=np.float32),
            front_camera_rgb=np.full((2, 3, 3), index, dtype=np.uint8),
        )
        np.savez_compressed(
            replan / "natural_candidates.npz",
            actions=np.full((4, 3, 14), index, dtype=np.float32),
            candidate_ids=np.asarray([f"candidate-{value}" for value in range(4)]),
        )
        (replan / "decision_state.json").write_text(
            json.dumps({"replan_index": index, "progress": index / 10}) + "\n",
            encoding="utf-8",
        )


def test_compare_policy_prefixes_accepts_exact_runs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _write_run(source, "source")
    _write_run(target, "target")

    report = compare_policy_prefixes(source, target, replan_count=2)

    assert report["ok"] is True
    assert report["exact_observation_count"] == 2
    assert report["exact_natural_candidate_pool_count"] == 2
    assert report["exact_decision_state_count"] == 2


def test_compare_policy_prefixes_reports_array_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _write_run(source, "source")
    _write_run(target, "target")
    target_pool = target / "artifacts" / "replans" / "replan-001" / "natural_candidates.npz"
    np.savez_compressed(
        target_pool,
        actions=np.full((4, 3, 14), 2, dtype=np.float32),
        candidate_ids=np.asarray([f"candidate-{value}" for value in range(4)]),
    )

    report = compare_policy_prefixes(source, target, replan_count=2)

    assert report["ok"] is False
    assert report["exact_natural_candidate_pool_count"] == 1
    assert report["replans"][1]["natural_candidate_pool"]["exact"] is False
