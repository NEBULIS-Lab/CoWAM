from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cowam.data import (
    FUTURE_FEATURE_NAMES,
    build_counterfactual_dataset,
    discover_decision_bundles,
    encode_future_frame,
)
from cowam.learned.dataset import CounterfactualGroupDataset
from cowam.schemas import FutureFrame


def _frame(step: int, progress: float) -> dict[str, object]:
    return {
        "step": step,
        "state": [0.0] * 14,
        "agent_states": {
            "left": {"tcp_pose": [-0.2, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], "gripper_open": False},
            "right": {"tcp_pose": [0.2, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], "gripper_open": False},
        },
        "object_states": {
            "box": {
                "position": [0.0, 0.0, 1.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "target_box": {
                "position": [0.0, 0.2, 1.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
        },
        "contacts": [],
        "progress": progress,
    }


def _bundle(root: Path, seed: int) -> None:
    root.mkdir(parents=True)
    episode_id = f"handover_block-seed-{seed}-policy"
    state = {
        "episode_id": episode_id,
        "replan_index": 0,
        "state": [0.0] * 14,
        "progress": 0.0,
        "agent_states": _frame(0, 0.0)["agent_states"],
        "object_states": _frame(0, 0.0)["object_states"],
        "contacts": [],
    }
    (root / "decision_state.json").write_text(json.dumps(state))
    images = np.full((8, 8, 3), seed % 251, dtype=np.uint8)
    np.savez_compressed(
        root / "observation.npz",
        front_camera_rgb=images,
        head_camera_rgb=images,
        left_camera_rgb=images,
        right_camera_rgb=images,
        state=np.zeros(14, dtype=np.float32),
        instruction=np.asarray("handover"),
    )
    candidate_ids = np.asarray(["a", "b"])
    np.savez_compressed(
        root / "natural_candidates.npz",
        actions=np.zeros((2, 2, 14), dtype=np.float32),
        candidate_ids=candidate_ids,
        generation_seeds=np.asarray([0, 1]),
    )
    futures = [
        {
            "candidate_id": candidate_id,
            "source": "oracle",
            "frames": [_frame(1, 0.1), _frame(2, 0.2)],
            "uncertainty": 0.0,
            "metadata": {
                "task_success": False,
                "requested_horizon": 2,
                "executed_horizon": 2,
                "initial_episode_id": episode_id,
                "initial_step": 0,
            },
        }
        for candidate_id in candidate_ids
    ]
    (root / "screening_futures.json").write_text(json.dumps(futures))


def test_encode_future_frame_has_fixed_finite_contract() -> None:
    payload = _frame(1, 0.2)
    frame = FutureFrame(
        step=1,
        state=tuple(payload["state"]),
        agent_states=payload["agent_states"],
        object_states=payload["object_states"],
        contacts=(),
        progress=0.2,
    )
    encoded = encode_future_frame(frame, ("box", "target_box"))
    assert encoded.shape == (len(FUTURE_FEATURE_NAMES),)
    assert np.isfinite(encoded).all()


def test_builder_groups_candidates_and_enforces_seed_splits(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _bundle(runs / "run-val" / "artifacts" / "replan-000", 100003)
    _bundle(runs / "run-test" / "artifacts" / "replan-000", 100004)
    _bundle(runs / "run-train" / "artifacts" / "replan-000", 100001)
    config = Path(__file__).parents[2] / "configs" / "coordination" / "pilot3.yaml"

    assert len(discover_decision_bundles(runs)) == 3
    result = build_counterfactual_dataset(
        runs_root=runs,
        coordination_config=config,
        output_dir=tmp_path / "dataset",
    )

    assert result.group_count == 3
    assert result.sample_count == 6
    assert result.split_counts == {"train": 2, "validation": 2, "test": 2}
    audit = json.loads((result.output_dir / "leakage_audit.json").read_text())
    assert audit["ok"] is True
    group_lines = (result.output_dir / "groups.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in group_lines]
    assert {row["primary_split"] for row in rows} == {"train", "validation", "test"}

    feature_dir = tmp_path / "features"
    feature_dir.mkdir()
    for row in rows:
        np.savez_compressed(
            feature_dir / f"{row['group_id']}.npz",
            features=np.zeros((4, 192), dtype=np.float32),
        )
    shared_index_dataset = CounterfactualGroupDataset(
        result.output_dir,
        split="train",
        feature_dir=feature_dir,
        task_to_index={"handover_block": 0},
    )
    assert shared_index_dataset[0]["task_index"].unique().tolist() == [0]


def test_dataset_infers_shared_task_agnostic_index_from_manifest(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    feature_dir = tmp_path / "features"
    (dataset_dir / "groups").mkdir(parents=True)
    feature_dir.mkdir()
    group_id = "shared-task-group"
    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "task_index_mode": "shared_task_agnostic_index_zero",
                "task_count": 1,
                "future_dim": 65,
            }
        )
    )
    (dataset_dir / "groups.jsonl").write_text(
        json.dumps(
            {
                "group_id": group_id,
                "task": "unseen_registered_task",
                "primary_split": "train",
                "task_ood_split": "train",
                "array_path": f"groups/{group_id}.npz",
            }
        )
        + "\n"
    )
    (dataset_dir / "samples.jsonl").write_text(
        json.dumps(
            {
                "group_id": group_id,
                "candidate_index": 0,
                "origin": "natural",
                "ivji": False,
                "individual_valid_left": True,
                "individual_valid_right": True,
            }
        )
        + "\n"
    )
    (dataset_dir / "boundary_pairs.jsonl").write_text("")
    np.savez_compressed(
        dataset_dir / "normalization.npz",
        observation_mean=np.zeros(14, dtype=np.float32),
        observation_std=np.ones(14, dtype=np.float32),
        action_mean=np.zeros(14, dtype=np.float32),
        action_std=np.ones(14, dtype=np.float32),
        future_mean=np.zeros(65, dtype=np.float32),
        future_std=np.ones(65, dtype=np.float32),
    )
    np.savez_compressed(
        dataset_dir / "groups" / f"{group_id}.npz",
        observation_state=np.zeros(14, dtype=np.float32),
        actions=np.zeros((1, 2, 14), dtype=np.float32),
        action_mask=np.ones((1, 2), dtype=np.uint8),
        future=np.zeros((1, 2, 65), dtype=np.float32),
        future_mask=np.ones((1, 2), dtype=np.uint8),
        labels=np.ones((1, 8), dtype=np.float32),
        progress_delta=np.zeros(1, dtype=np.float32),
        candidate_ids=np.asarray(["candidate-0"]),
    )
    np.savez_compressed(
        feature_dir / f"{group_id}.npz",
        features=np.zeros((4, 192), dtype=np.float32),
    )

    dataset = CounterfactualGroupDataset(
        dataset_dir,
        split="train",
        feature_dir=feature_dir,
    )
    assert dataset.task_to_index == {"unseen_registered_task": 0}
    assert dataset[0]["task_index"].tolist() == [0]
