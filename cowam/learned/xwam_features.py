"""Frozen LeWM visual and geometry features for paired X-WAM futures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..data.frozen_normalization import load_frozen_normalization
from ..data.v031_xwam import _load_pool_arrays
from ..xwam_runtime import XWAMGeneratedSample
from .dual_source import depth_geometry_descriptors, extract_xwam_future_features
from .lewm_encoder import extract_visual_features, load_official_visual_encoder

XWAM_FEATURE_CACHE_VERSION = "0.3.1-rc1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _geometry_stats(values: list[np.ndarray]) -> dict[str, np.ndarray]:
    flattened = np.concatenate([value.reshape(-1, value.shape[-1]) for value in values])
    return {
        "depth_geometry_mean": flattened.mean(axis=0).astype(np.float32),
        "depth_geometry_std": np.maximum(flattened.std(axis=0), 1e-6).astype(
            np.float32
        ),
    }


def cache_v031_xwam_features(
    *,
    dataset_dir: Path,
    output_dir: Path,
    checkpoint: Path,
    lewm_code_root: Path,
    device: torch.device,
    batch_size: int = 24,
    normalization_source: Path | None = None,
) -> dict[str, Any]:
    """Encode hashed source pools without duplicating their raw RGB-D arrays."""
    dataset_dir = dataset_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()
    normalization_source = (
        normalization_source.expanduser().resolve()
        if normalization_source is not None
        else None
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite X-WAM feature cache: {output_dir}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    output_dir.mkdir(parents=True)
    encoder = load_official_visual_encoder(
        checkpoint,
        lewm_code_root=lewm_code_root,
        device=device,
    )
    groups = [
        json.loads(line)
        for line in (dataset_dir / "groups.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    geometry_train: list[np.ndarray] = []
    feature_dim: int | None = None
    source_rows = []
    for group in groups:
        group_id = str(group["group_id"])
        with np.load(dataset_dir / group["array_path"], allow_pickle=False) as payload:
            current_images = np.asarray(payload["images"], dtype=np.uint8)
            expected_ids = tuple(str(value) for value in payload["candidate_ids"])
        raw, pool_manifest, arrays_path = _load_pool_arrays(Path(group["source_dir"]))
        observed_ids = tuple(str(value) for value in raw["candidate_ids"])
        if observed_ids != expected_ids:
            raise ValueError(f"X-WAM feature source identity drift for {group_id}")
        if pool_manifest["arrays_sha256"] != group["source_pool_sha256"]:
            raise ValueError(f"X-WAM feature source digest drift for {group_id}")
        samples = tuple(
            XWAMGeneratedSample(
                generation_seed=int(raw["generation_seeds"][index]),
                relative_actions=np.ascontiguousarray(raw["relative_actions"][index]),
                predicted_proprios=np.ascontiguousarray(raw["predicted_proprios"][index]),
                rgb_futures=np.ascontiguousarray(raw["rgb_futures"][index]),
                depth_futures=np.ascontiguousarray(raw["depth_futures"][index]),
            )
            for index in range(len(expected_ids))
        )
        future = extract_xwam_future_features(
            encoder,
            samples,
            device=device,
            batch_size=batch_size,
        )
        current = extract_visual_features(encoder, current_images, device=device)
        feature_dim = int(current.shape[-1])
        if (
            future["rgb_features"].shape[-1] != feature_dim
            or future["depth_features"].shape[-1] != feature_dim
        ):
            raise ValueError(f"X-WAM visual feature dimension drift for {group_id}")
        features = {
            "current_rgb_features": np.ascontiguousarray(current, dtype=np.float32),
            "rgb_features": np.ascontiguousarray(
                future["rgb_features"], dtype=np.float32
            ),
            "depth_features": np.ascontiguousarray(
                future["depth_features"], dtype=np.float32
            ),
            "depth_geometry": np.ascontiguousarray(
                future["depth_geometry"], dtype=np.float32
            ),
        }
        _write_npz(output_dir / f"{group_id}.npz", **features)
        if group["primary_split"] == "train":
            geometry_train.append(features["depth_geometry"])
        source_rows.append(
            {
                "group_id": group_id,
                "source_pool_path": str(arrays_path),
                "source_pool_sha256": str(pool_manifest["arrays_sha256"]),
                "feature_path": f"{group_id}.npz",
                "current_shape": list(features["current_rgb_features"].shape),
                "future_shape": list(features["rgb_features"].shape),
            }
        )
        print(
            f"cached {group_id} current={tuple(current.shape)} "
            f"future={tuple(features['rgb_features'].shape)}",
            flush=True,
        )
    if not groups or feature_dim is None:
        raise ValueError("X-WAM feature cache requires at least one group")
    if geometry_train and normalization_source is not None:
        raise ValueError(
            "normalization_source is only valid for feature caches without train groups"
        )
    if not geometry_train and normalization_source is None:
        raise ValueError(
            "X-WAM feature cache has no train geometry; provide frozen "
            "normalization_source"
        )
    if geometry_train:
        normalization = _geometry_stats(geometry_train)
        normalization_provenance = {
            "fit_split": "train",
            "source": "this_feature_cache",
            "source_sha256": "",
        }
    else:
        assert normalization_source is not None
        normalization, normalization_provenance = load_frozen_normalization(
            normalization_source,
            required_keys=("depth_geometry_mean", "depth_geometry_std"),
        )
    _write_npz(output_dir / "normalization.npz", **normalization)
    (output_dir / "sources.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in source_rows),
        encoding="utf-8",
    )
    manifest = {
        "feature_cache_version": XWAM_FEATURE_CACHE_VERSION,
        "schema_version": "0.1.0",
        "dataset": str(dataset_dir),
        "dataset_manifest_sha256": _sha256(dataset_dir / "manifest.json"),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "group_count": len(groups),
        "view_count": 3,
        "feature_dim": feature_dim,
        "depth_geometry_dim": int(
            depth_geometry_descriptors(
                np.zeros((1, 1, 3, 2, 2, 3), dtype=np.uint8)
            ).shape[-1]
        ),
        "image_size": 224,
        "encoder_frozen": True,
        "normalization_fit_split": normalization_provenance["fit_split"],
        "normalization_stats": "normalization.npz",
        "normalization_provenance": normalization_provenance,
        "source_integrity": "sources.jsonl",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
