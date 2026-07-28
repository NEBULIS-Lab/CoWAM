from __future__ import annotations

from pathlib import Path

import numpy as np

from cowam.guided_xwam import (
    guidance_cache_key,
    nested_guided_generation_seeds,
    propose_with_cfg_schedule,
    validate_cfg_schedule,
)
from cowam.proposers.xwam import XWAMObservation
from cowam.xwam_branching import XWAMProposalProvider, xwam_generation_seeds
from cowam.xwam_runtime import XWAMGeneratedSample, XWAMRPCClient


def _observation() -> XWAMObservation:
    proprio = np.zeros(16, dtype=np.float64)
    proprio[[3, 11]] = 1.0
    return XWAMObservation(
        video=np.zeros((3, 8, 10, 3), dtype=np.float32),
        proprio=proprio,
        prompt="Use both arms.",
    )


def _raw_observation() -> dict:
    return {
        "observation": {
            name: {"rgb": np.zeros((8, 10, 3), dtype=np.uint8)}
            for name in ("head_camera", "left_camera", "right_camera")
        },
        "endpose": {
            "left_endpose": np.array((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)),
            "left_gripper": 0.0,
            "right_endpose": np.array((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)),
            "right_gripper": 0.0,
        },
    }


def _sample(seed: int, value: float) -> XWAMGeneratedSample:
    return XWAMGeneratedSample(
        generation_seed=seed,
        relative_actions=np.full((32, 14), value, dtype=np.float32),
        predicted_proprios=np.full((9, 16), value, dtype=np.float32),
        rgb_futures=np.full((9, 3, 8, 10, 3), int(value), dtype=np.uint8),
        depth_futures=np.full((9, 3, 8, 10, 3), int(value) + 1, dtype=np.uint8),
    )


def test_nested_guided_seeds_preserve_exact_standard_k4_prefix() -> None:
    seeds = nested_guided_generation_seeds(
        task_index=2,
        episode_seed=630001,
        replan_index=3,
        initial_count=4,
        expanded_count=8,
        extra_seed_namespace_start=1_000_000,
    )
    assert seeds[:4] == xwam_generation_seeds(
        task_index=2,
        episode_seed=630001,
        replan_index=3,
        count=4,
    )
    assert len(set(seeds)) == 8


def test_cfg_schedule_rejects_guided_prefix() -> None:
    with np.testing.assert_raises(ValueError):
        validate_cfg_schedule(
            (0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 4.0, 4.0),
            initial_count=4,
            expanded_count=8,
        )


def test_guidance_cache_key_binds_cfg_schedule() -> None:
    common = {
        "namespace": "test",
        "observation": _observation(),
        "seeds": (1, 2, 3),
    }
    assert guidance_cache_key(
        cfg_schedule=(0.0, 0.0, 2.0), **common
    ) != guidance_cache_key(cfg_schedule=(0.0, 0.0, 4.0), **common)


def test_guided_proposal_groups_requests_and_integrity_loads(
    tmp_path: Path,
) -> None:
    calls = []

    def roundtrip(request: dict[str, object]) -> dict[str, object]:
        calls.append(request)
        seeds = tuple(int(value) for value in request["seeds"])
        cfg = float(request["cfg"])
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "samples": [
                _sample(seed, cfg + index + 1.0).to_payload()
                for index, seed in enumerate(seeds)
            ],
        }

    provider = XWAMProposalProvider(
        XWAMRPCClient("inproc://guided", roundtrip=roundtrip),
        cache_root=tmp_path,
        cache_namespace="guided-test",
    )
    seeds = tuple(range(8))
    schedule = (0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 4.0)
    first = propose_with_cfg_schedule(
        provider,
        _raw_observation(),
        prompt="Use both arms.",
        seeds=seeds,
        cfg_schedule=schedule,
    )
    second = propose_with_cfg_schedule(
        provider,
        _raw_observation(),
        prompt="Use both arms.",
        seeds=seeds,
        cfg_schedule=schedule,
    )
    assert not first.cache_hit
    assert second.cache_hit
    assert first.pool_digest == second.pool_digest
    assert [float(call["cfg"]) for call in calls] == [0.0, 2.0, 4.0]
    assert first.manifest()["selected_origin_counts"] == {
        "unguided_xwam": 4,
        "guided_xwam": 4,
    }
