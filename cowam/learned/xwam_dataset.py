"""Grouped PyTorch access to paired X-WAM future features and actions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class XWAMGroupDataset(Dataset[dict[str, Any]]):
    """Return all four candidates at one X-WAM decision boundary."""

    def __init__(
        self,
        dataset_dir: Path,
        *,
        split: str,
        feature_dir: Path,
        split_protocol: str = "primary",
    ) -> None:
        self.dataset_dir = dataset_dir.expanduser().resolve()
        self.feature_dir = feature_dir.expanduser().resolve()
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        split_key = {
            "primary": "primary_split",
            "task_ood": "task_ood_split",
        }.get(split_protocol)
        if split_key is None:
            raise ValueError("split_protocol must be 'primary' or 'task_ood'")
        manifest = json.loads(
            (self.dataset_dir / "manifest.json").read_text(encoding="utf-8")
        )
        feature_manifest = json.loads(
            (self.feature_dir / "manifest.json").read_text(encoding="utf-8")
        )
        if manifest.get("source") != "xwam":
            raise ValueError("XWAMGroupDataset requires an X-WAM dataset")
        if feature_manifest.get("dataset") != str(self.dataset_dir):
            raise ValueError("X-WAM feature cache points to another dataset")
        self.groups = [
            group
            for group in _jsonl(self.dataset_dir / "groups.jsonl")
            if group[split_key] == split
        ]
        if not self.groups:
            raise ValueError(f"No X-WAM groups for split={split!r}")
        self.samples = _jsonl(self.dataset_dir / "samples.jsonl")
        self.samples_by_group: dict[str, list[dict[str, Any]]] = {}
        for sample in self.samples:
            self.samples_by_group.setdefault(sample["group_id"], []).append(sample)
        for rows in self.samples_by_group.values():
            rows.sort(key=lambda row: int(row["candidate_index"]))
        selected_ids = {group["group_id"] for group in self.groups}
        self.boundary_pairs = [
            row
            for row in _jsonl(self.dataset_dir / "boundary_pairs.jsonl")
            if row["group_id"] in selected_ids
        ]
        with np.load(self.dataset_dir / "normalization.npz", allow_pickle=False) as payload:
            self.normalization = {name: np.asarray(payload[name]) for name in payload.files}
        with np.load(self.feature_dir / "normalization.npz", allow_pickle=False) as payload:
            self.feature_normalization = {
                name: np.asarray(payload[name]) for name in payload.files
            }

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict[str, Any]:
        group = self.groups[index]
        group_id = str(group["group_id"])
        with np.load(self.dataset_dir / group["array_path"], allow_pickle=False) as payload:
            arrays = {name: np.asarray(payload[name]) for name in payload.files}
        feature_path = self.feature_dir / f"{group_id}.npz"
        if not feature_path.is_file():
            raise FileNotFoundError(f"Missing X-WAM frozen features: {feature_path}")
        with np.load(feature_path, allow_pickle=False) as payload:
            features = {name: np.asarray(payload[name]) for name in payload.files}
        actions = (
            arrays["relative_actions"] - self.normalization["action_mean"]
        ) / self.normalization["action_std"]
        proprios = (
            arrays["predicted_proprios"] - self.normalization["proprio_mean"]
        ) / self.normalization["proprio_std"]
        state = (
            arrays["observation_state"] - self.normalization["observation_mean"]
        ) / self.normalization["observation_std"]
        geometry = (
            features["depth_geometry"]
            - self.feature_normalization["depth_geometry_mean"]
        ) / self.feature_normalization["depth_geometry_std"]
        action_mask = arrays["action_mask"].astype(bool)
        future_mask = arrays["future_mask"].astype(bool)
        actions *= action_mask[..., None]
        proprios *= future_mask[..., None]
        geometry *= future_mask[..., None, None]
        candidate_count = int(actions.shape[0])
        rows = self.samples_by_group[group_id]
        if len(rows) != candidate_count:
            raise ValueError(f"X-WAM candidate metadata mismatch for {group_id}")
        expected_future_prefix = (
            candidate_count,
            int(future_mask.shape[1]),
            3,
        )
        if (
            features["rgb_features"].shape[:3] != expected_future_prefix
            or features["depth_features"].shape[:3] != expected_future_prefix
            or geometry.shape[:3] != expected_future_prefix
        ):
            raise ValueError(f"X-WAM future feature alignment failed for {group_id}")
        return {
            "source": "xwam",
            "group_id": group_id,
            "task": str(group["task"]),
            "observation_state": torch.from_numpy(state.astype(np.float32)).repeat(
                candidate_count, 1
            ),
            "current_rgb_features": torch.from_numpy(
                features["current_rgb_features"].astype(np.float32)
            ).unsqueeze(0).repeat(candidate_count, 1, 1),
            "actions": torch.from_numpy(actions.astype(np.float32)),
            "absolute_ee_actions": torch.from_numpy(
                arrays["absolute_ee_actions"].astype(np.float64)
            ),
            "action_mask": torch.from_numpy(action_mask),
            "rgb_features": torch.from_numpy(
                features["rgb_features"].astype(np.float32)
            ),
            "depth_features": torch.from_numpy(
                features["depth_features"].astype(np.float32)
            ),
            "depth_geometry": torch.from_numpy(geometry.astype(np.float32)),
            "predicted_proprios": torch.from_numpy(proprios.astype(np.float32)),
            "future_mask": torch.from_numpy(future_mask),
            "labels": torch.from_numpy(arrays["labels"].astype(np.float32)),
            "progress_delta": torch.from_numpy(
                arrays["progress_delta"].astype(np.float32)
            ),
            "candidate_ids": [str(value) for value in arrays["candidate_ids"]],
            "generation_seeds": torch.from_numpy(
                arrays["generation_seeds"].astype(np.int64)
            ),
            "source_pool_path": str(group["source_pool_path"]),
            "source_pool_sha256": str(group["source_pool_sha256"]),
        }
