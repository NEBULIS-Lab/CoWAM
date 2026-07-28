from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from cowam.data.frozen_normalization import load_frozen_normalization


def test_load_frozen_normalization_returns_arrays_and_provenance(
    tmp_path: Path,
) -> None:
    source = tmp_path / "normalization.npz"
    np.savez_compressed(
        source,
        observation_mean=np.zeros(3, dtype=np.float32),
        observation_std=np.ones(3, dtype=np.float32),
    )
    arrays, provenance = load_frozen_normalization(
        source,
        required_keys=("observation_mean", "observation_std"),
    )
    assert arrays["observation_mean"].dtype == np.float32
    assert provenance == {
        "fit_split": "external_frozen_train",
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


def test_load_frozen_normalization_rejects_missing_or_invalid_arrays(
    tmp_path: Path,
) -> None:
    source = tmp_path / "normalization.npz"
    np.savez_compressed(
        source,
        observation_mean=np.zeros(3, dtype=np.float32),
        observation_std=np.asarray([1.0, 0.0, 1.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="non-positive std"):
        load_frozen_normalization(
            source,
            required_keys=("observation_mean", "observation_std"),
        )
    with pytest.raises(ValueError, match="lacks arrays"):
        load_frozen_normalization(source, required_keys=("action_mean",))
