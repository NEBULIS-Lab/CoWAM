from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cowam.proposers.xwam import XWAMObservation
from cowam.xwam_runtime import (
    XWAMGeneratedSample,
    XWAMRPCClient,
    load_candidate_pool,
    save_candidate_pool,
    split_tiled_rgbd,
)


def _sample(seed: int, value: float = 0.0) -> XWAMGeneratedSample:
    return XWAMGeneratedSample(
        generation_seed=seed,
        relative_actions=np.full((32, 14), value, dtype=np.float32),
        predicted_proprios=np.full((9, 16), value, dtype=np.float32),
        rgb_futures=np.full((9, 3, 8, 10, 3), int(value), dtype=np.uint8),
        depth_futures=np.full((9, 3, 8, 10, 3), int(value) + 1, dtype=np.uint8),
    )


def _observation() -> XWAMObservation:
    proprio = np.zeros(16, dtype=np.float64)
    proprio[[3, 11]] = 1.0
    return XWAMObservation(
        video=np.zeros((3, 12, 16, 3), dtype=np.float32),
        proprio=proprio,
        prompt="Use both arms.",
    )


def test_split_tiled_rgbd_preserves_modalities_and_view_order() -> None:
    tiled = np.zeros((2, 8, 15, 3), dtype=np.uint8)
    for modality in range(2):
        for view in range(3):
            tiled[:, modality * 4 : (modality + 1) * 4, view * 5 : (view + 1) * 5] = (
                10 * modality + view
            )
    rgb, depth = split_tiled_rgbd(tiled)
    assert rgb.shape == depth.shape == (2, 3, 4, 5, 3)
    assert [int(rgb[0, view, 0, 0, 0]) for view in range(3)] == [0, 1, 2]
    assert [int(depth[0, view, 0, 0, 0]) for view in range(3)] == [10, 11, 12]


def test_client_preserves_seed_action_future_pairing() -> None:
    expected = (_sample(7, 2.0), _sample(11, 3.0))

    def roundtrip(request: dict[str, object]) -> dict[str, object]:
        assert request["early_stop"] is False
        assert request["run_depth"] is True
        assert request["seeds"] == (7, 11)
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "samples": [sample.to_payload() for sample in expected],
        }

    pool = XWAMRPCClient("inproc://test", roundtrip=roundtrip).generate(
        _observation(), seeds=(7, 11)
    )
    assert [candidate.generation_seed for candidate in pool.candidates] == [7, 11]
    assert [candidate.candidate_id for candidate in pool.candidates] == [
        "xwam-sample-00-seed-7",
        "xwam-sample-01-seed-11",
    ]
    assert all(
        candidate.metadata["candidate_origin"] == "natural_xwam"
        for candidate in pool.candidates
    )
    assert set(pool.sample_by_candidate_id()) == {
        "xwam-sample-00-seed-7",
        "xwam-sample-01-seed-11",
    }


def test_save_candidate_pool_writes_paired_arrays_and_hashes(tmp_path: Path) -> None:
    samples = (_sample(3), _sample(5, 1.0))

    def roundtrip(_: dict[str, object]) -> dict[str, object]:
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "samples": [sample.to_payload() for sample in samples],
        }

    pool = XWAMRPCClient("inproc://test", roundtrip=roundtrip).generate(
        _observation(), seeds=(3, 5)
    )
    manifest = save_candidate_pool(tmp_path, pool)
    payload = json.loads(Path(manifest["manifest_path"]).read_text(encoding="utf-8"))
    assert payload["candidate_count"] == 2
    assert payload["early_stop"] is False
    assert payload["run_depth"] is True
    with np.load(payload["arrays_path"], allow_pickle=False) as arrays:
        assert arrays["relative_actions"].shape == (2, 32, 14)
        assert arrays["absolute_ee_actions"].shape == (2, 32, 16)
        assert arrays["rgb_futures"].shape == (2, 9, 3, 8, 10, 3)
        assert arrays["generation_seeds"].tolist() == [3, 5]

    restored = load_candidate_pool(tmp_path, _observation())
    assert [candidate.candidate_id for candidate in restored.candidates] == [
        "xwam-sample-00-seed-3",
        "xwam-sample-01-seed-5",
    ]
    assert [sample.generation_seed for sample in restored.samples] == [3, 5]


def test_load_candidate_pool_rejects_array_digest_drift(tmp_path: Path) -> None:
    sample = _sample(3)

    def roundtrip(_: dict[str, object]) -> dict[str, object]:
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "samples": [sample.to_payload()],
        }

    pool = XWAMRPCClient("inproc://test", roundtrip=roundtrip).generate(
        _observation(), seeds=(3,)
    )
    manifest = save_candidate_pool(tmp_path, pool)
    arrays_path = Path(manifest["arrays_path"])
    arrays_path.write_bytes(arrays_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="array digest"):
        load_candidate_pool(tmp_path, _observation())
