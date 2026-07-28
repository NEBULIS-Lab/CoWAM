"""Validation helpers for reusing immutable training normalization statistics."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def load_frozen_normalization(
    source: Path,
    *,
    required_keys: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load finite normalization arrays and return auditable source provenance."""
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Frozen normalization source is missing: {source}")
    with np.load(source, allow_pickle=False) as payload:
        missing = sorted(set(required_keys) - set(payload.files))
        if missing:
            raise ValueError(
                f"Frozen normalization source {source} lacks arrays: {missing}"
            )
        arrays = {
            key: np.ascontiguousarray(payload[key], dtype=np.float32)
            for key in required_keys
        }
    non_finite = sorted(key for key, value in arrays.items() if not np.isfinite(value).all())
    if non_finite:
        raise ValueError(
            f"Frozen normalization source {source} has non-finite arrays: {non_finite}"
        )
    invalid_std = sorted(
        key for key, value in arrays.items() if key.endswith("_std") and np.any(value <= 0)
    )
    if invalid_std:
        raise ValueError(
            f"Frozen normalization source {source} has non-positive std: {invalid_std}"
        )
    return arrays, {
        "fit_split": "external_frozen_train",
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
