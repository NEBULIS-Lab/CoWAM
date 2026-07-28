from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cowam.evaluation.opportunity_funnel import summarize_candidate_pool


def _write_group(
    root: Path,
    *,
    group_id: str,
    task: str,
    seed: int,
    labels: np.ndarray,
) -> dict[str, object]:
    array_path = Path("groups") / f"{group_id}.npz"
    (root / array_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        root / array_path,
        labels=labels,
        candidate_ids=np.asarray(["baseline", "alternative"]),
    )
    return {
        "group_id": group_id,
        "task": task,
        "seed": seed,
        "decision_index": 0,
        "candidate_count": 2,
        "array_path": str(array_path),
    }


def test_summarize_candidate_pool_reports_headroom_by_task_seed(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "label_names": [
                    "coordination_valid",
                    "collision_free",
                    "synchronized",
                    "object_consistent",
                    "role_compatible",
                    "recoverable",
                    "progress_made",
                    "task_success",
                ]
            }
        ),
        encoding="utf-8",
    )
    labels_with_headroom = np.asarray(
        [
            [0, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    labels_without_headroom = np.asarray(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    groups = [
        _write_group(
            root,
            group_id="group-a",
            task="task_a",
            seed=11,
            labels=labels_with_headroom,
        ),
        _write_group(
            root,
            group_id="group-b",
            task="task_a",
            seed=11,
            labels=labels_without_headroom,
        ),
        _write_group(
            root,
            group_id="group-c",
            task="task_b",
            seed=12,
            labels=labels_without_headroom,
        ),
    ]
    (root / "groups.jsonl").write_text(
        "\n".join(json.dumps(row) for row in groups) + "\n",
        encoding="utf-8",
    )

    report = summarize_candidate_pool(root)

    assert report["group_count"] == 3
    assert report["task_seed_count"] == 2
    assert report["candidate_count"] == 6
    task_seed = report["stage_counts"]["task_seed"]
    assert task_seed["coordination_candidate_sufficient_count"] == 2
    assert task_seed["coordination_oracle_headroom_count"] == 1
    assert task_seed["task_success_oracle_headroom_count"] == 1
    assert task_seed["coordination_oracle_headroom_rate"] == 0.5


def test_summarize_candidate_pool_recovers_registered_decision_index(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "label_names": [
                    "coordination_valid",
                    "collision_free",
                    "synchronized",
                    "object_consistent",
                    "role_compatible",
                    "recoverable",
                    "progress_made",
                    "task_success",
                ]
            }
        ),
        encoding="utf-8",
    )
    group = _write_group(
        root,
        group_id="group-a",
        task="task_a",
        seed=11,
        labels=np.ones((2, 8), dtype=np.float32),
    )
    group.pop("decision_index")
    group["decision_id"] = "task_a-seed-11-decision-7:decision-7"
    (root / "groups.jsonl").write_text(
        json.dumps(group) + "\n",
        encoding="utf-8",
    )

    report = summarize_candidate_pool(root)

    assert report["group_rows"][0]["decision_index"] == 7
