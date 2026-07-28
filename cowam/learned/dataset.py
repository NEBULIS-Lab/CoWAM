"""PyTorch datasets preserving same-observation candidate groups."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

TASK_TO_INDEX = {
    "handover_block": 0,
    "lift_pot": 1,
    "pick_dual_bottles": 2,
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class CounterfactualGroupDataset(Dataset[dict[str, Any]]):
    """Return all candidates at one decision state as one training item."""

    def __init__(
        self,
        dataset_dir: Path,
        *,
        split: str,
        feature_dir: Path,
        split_protocol: str = "primary",
        origins: set[str] | None = None,
        task_to_index: Mapping[str, int] | None = None,
    ) -> None:
        self.dataset_dir = dataset_dir.expanduser().resolve()
        self.feature_dir = feature_dir.expanduser().resolve()
        groups = _jsonl(self.dataset_dir / "groups.jsonl")
        manifest_path = self.dataset_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        if task_to_index:
            self.task_to_index = dict(task_to_index)
        elif manifest.get("task_index_mode") == "shared_task_agnostic_index_zero":
            self.task_to_index = {
                str(group["task"]): 0 for group in groups
            }
        else:
            self.task_to_index = dict(TASK_TO_INDEX)
        if not self.task_to_index or any(
            not isinstance(index, int) or index < 0
            for index in self.task_to_index.values()
        ):
            raise ValueError("task_to_index must contain non-negative integer indices")
        split_key = {
            "primary": "primary_split",
            "task_ood": "task_ood_split",
        }.get(split_protocol)
        if split_key is None:
            raise ValueError("split_protocol must be 'primary' or 'task_ood'")
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        samples = _jsonl(self.dataset_dir / "samples.jsonl")
        samples_by_group: dict[str, list[dict[str, Any]]] = {}
        for sample in samples:
            samples_by_group.setdefault(sample["group_id"], []).append(sample)
        for group_samples in samples_by_group.values():
            group_samples.sort(key=lambda sample: int(sample["candidate_index"]))
        self.groups = []
        for group in groups:
            if group[split_key] != split:
                continue
            group_samples = samples_by_group[group["group_id"]]
            group_origins = [str(sample["origin"]) for sample in group_samples]
            if origins is not None and not any(origin in origins for origin in group_origins):
                continue
            self.groups.append(group)
        if not self.groups:
            raise ValueError(
                f"No groups for split={split!r}, protocol={split_protocol!r}, origins={origins}"
            )
        unknown_tasks = sorted(
            {str(group["task"]) for group in self.groups} - set(self.task_to_index)
        )
        if unknown_tasks:
            raise ValueError(f"Dataset tasks are missing task indices: {unknown_tasks}")
        selected_group_ids = {group["group_id"] for group in self.groups}
        self.boundary_pairs = [
            pair
            for pair in _jsonl(self.dataset_dir / "boundary_pairs.jsonl")
            if pair["group_id"] in selected_group_ids
        ]
        self.samples = samples_by_group
        with np.load(self.dataset_dir / "normalization.npz", allow_pickle=False) as payload:
            self.normalization = {key: np.asarray(payload[key]) for key in payload.files}

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict[str, Any]:
        group = self.groups[index]
        group_id = group["group_id"]
        with np.load(self.dataset_dir / group["array_path"], allow_pickle=False) as payload:
            arrays = {key: np.asarray(payload[key]) for key in payload.files}
        feature_path = self.feature_dir / f"{group_id}.npz"
        if not feature_path.is_file():
            raise FileNotFoundError(f"Missing frozen LeWorldModel features: {feature_path}")
        with np.load(feature_path, allow_pickle=False) as payload:
            visual_features = np.asarray(payload["features"], dtype=np.float32)

        action_mask = arrays["action_mask"].astype(bool)
        future_mask = arrays["future_mask"].astype(bool)
        observation_state = (
            arrays["observation_state"] - self.normalization["observation_mean"]
        ) / self.normalization["observation_std"]
        actions = (arrays["actions"] - self.normalization["action_mean"]) / self.normalization[
            "action_std"
        ]
        future = (arrays["future"] - self.normalization["future_mean"]) / self.normalization[
            "future_std"
        ]
        actions *= action_mask[..., None]
        future *= future_mask[..., None]
        candidate_count = actions.shape[0]
        group_samples = self.samples[group_id]
        if len(group_samples) != candidate_count:
            raise ValueError(
                f"Candidate metadata count mismatch for {group_id}: "
                f"{len(group_samples)} != {candidate_count}"
            )
        return {
            "group_id": group_id,
            "task": group["task"],
            "task_index": torch.full(
                (candidate_count,),
                self.task_to_index[group["task"]],
                dtype=torch.long,
            ),
            "observation_state": torch.from_numpy(observation_state.astype(np.float32)).repeat(
                candidate_count, 1
            ),
            "visual_features": torch.from_numpy(visual_features).unsqueeze(0).repeat(
                candidate_count, 1, 1
            ),
            "actions": torch.from_numpy(actions.astype(np.float32)),
            "action_mask": torch.from_numpy(action_mask),
            "future": torch.from_numpy(future.astype(np.float32)),
            "future_mask": torch.from_numpy(future_mask),
            "labels": torch.from_numpy(arrays["labels"].astype(np.float32)),
            "progress_delta": torch.from_numpy(
                arrays["progress_delta"].astype(np.float32)
            ),
            "candidate_ids": [str(value) for value in arrays["candidate_ids"]],
            "origins": [str(sample["origin"]) for sample in group_samples],
            "ivji": torch.tensor(
                [bool(sample["ivji"]) for sample in group_samples], dtype=torch.bool
            ),
            "individual_valid_left": torch.tensor(
                [bool(sample["individual_valid_left"]) for sample in group_samples],
                dtype=torch.bool,
            ),
            "individual_valid_right": torch.tensor(
                [bool(sample["individual_valid_right"]) for sample in group_samples],
                dtype=torch.bool,
            ),
        }
