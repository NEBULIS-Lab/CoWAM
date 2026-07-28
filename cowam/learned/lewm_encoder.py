"""Freeze and cache the reusable visual encoder from the official LeWM checkpoint."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FEATURE_CACHE_VERSION = "0.1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_official_visual_encoder(
    checkpoint: Path,
    *,
    lewm_code_root: Path,
    device: torch.device,
) -> torch.nn.Module:
    lewm_code_root = lewm_code_root.expanduser().resolve()
    sys.path.insert(0, str(lewm_code_root))
    payload = torch.load(
        checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    cost_model = next(
        (module for module in payload.modules() if hasattr(module, "get_cost")),
        None,
    )
    if cost_model is None or not hasattr(cost_model, "encoder"):
        raise ValueError("Official checkpoint does not expose a reusable visual encoder")
    encoder = cost_model.encoder.to(device).eval()
    encoder.requires_grad_(False)
    return encoder


def preprocess_images(images: np.ndarray, *, device: torch.device) -> torch.Tensor:
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("images must have shape [camera, height, width, 3]")
    tensor = torch.from_numpy(images).to(device=device, dtype=torch.float32)
    tensor = tensor.permute(0, 3, 1, 2).div_(255.0)
    tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (tensor - mean) / std


@torch.inference_mode()
def extract_visual_features(
    encoder: torch.nn.Module,
    images: np.ndarray,
    *,
    device: torch.device,
) -> np.ndarray:
    output = encoder(preprocess_images(images, device=device), interpolate_pos_encoding=True)
    features = output.last_hidden_state[:, 0]
    return features.float().cpu().numpy()


def cache_dataset_features(
    *,
    dataset_dir: Path,
    output_dir: Path,
    checkpoint: Path,
    lewm_code_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    dataset_dir = dataset_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite feature cache: {output_dir}")
    output_dir.mkdir(parents=True)
    encoder = load_official_visual_encoder(
        checkpoint, lewm_code_root=lewm_code_root, device=device
    )
    groups = [
        json.loads(line)
        for line in (dataset_dir / "groups.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    feature_dim: int | None = None
    for group in groups:
        with np.load(dataset_dir / group["array_path"], allow_pickle=False) as payload:
            images = np.asarray(payload["images"], dtype=np.uint8)
        features = extract_visual_features(encoder, images, device=device)
        feature_dim = int(features.shape[-1])
        path = output_dir / f"{group['group_id']}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, features=features)
        temporary.replace(path)
        print(f"cached {group['group_id']} {tuple(features.shape)}", flush=True)
    manifest = {
        "feature_cache_version": FEATURE_CACHE_VERSION,
        "dataset": str(dataset_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "group_count": len(groups),
        "camera_count": 4,
        "feature_dim": feature_dim,
        "image_size": 224,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "encoder_frozen": True,
        "source_action_dimension": 2,
        "reuse_scope": "visual_encoder_only",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
