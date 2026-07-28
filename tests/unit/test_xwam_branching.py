from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cowam.baselines import StaticCollisionResult
from cowam.proposers.xwam import XWAMObservation
from cowam.xwam_branching import (
    XWAMProposalProvider,
    evaluate_xwam_static_geometry,
    xwam_generation_seeds,
    xwam_hold_action,
)
from cowam.xwam_runtime import XWAMGeneratedSample, XWAMRPCClient


def _raw_observation() -> dict:
    sensors = {
        name: {"rgb": np.full((8, 10, 3), index * 20, dtype=np.uint8)}
        for index, name in enumerate(("head_camera", "left_camera", "right_camera"))
    }
    return {
        "observation": sensors,
        "endpose": {
            "left_endpose": np.array((0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0)),
            "left_gripper": 0.25,
            "right_endpose": np.array((-0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0)),
            "right_gripper": 0.75,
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


def test_generation_seeds_are_repeatable_and_replan_disjoint() -> None:
    first = xwam_generation_seeds(
        task_index=3, episode_seed=124300, replan_index=2, count=4
    )
    assert first == xwam_generation_seeds(
        task_index=3, episode_seed=124300, replan_index=2, count=4
    )
    assert len(set(first)) == 4
    assert set(first).isdisjoint(
        xwam_generation_seeds(
            task_index=3, episode_seed=124300, replan_index=3, count=4
        )
    )


def test_initial_generation_seeds_are_prefix_nested_across_pool_sizes() -> None:
    maximum = xwam_generation_seeds(
        task_index=0,
        episode_seed=330000,
        replan_index=0,
        count=16,
    )
    for count in (4, 8):
        assert maximum[:count] == xwam_generation_seeds(
            task_index=0,
            episode_seed=330000,
            replan_index=0,
            count=count,
        )


def test_proposal_provider_integrity_loads_second_request(tmp_path: Path) -> None:
    calls = []

    def roundtrip(request: dict[str, object]) -> dict[str, object]:
        calls.append(request)
        seeds = tuple(int(seed) for seed in request["seeds"])
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "samples": [
                _sample(seed, float(index)).to_payload()
                for index, seed in enumerate(seeds)
            ],
        }

    provider = XWAMProposalProvider(
        XWAMRPCClient("inproc://branch-cache", roundtrip=roundtrip),
        cache_root=tmp_path,
        cache_namespace="protocol-and-model-digest",
    )
    kwargs = {
        "prompt": "Use both arms.",
        "task_index": 1,
        "episode_seed": 124001,
        "replan_index": 0,
        "count": 4,
    }
    first = provider.propose(_raw_observation(), **kwargs)
    second = provider.propose(_raw_observation(), **kwargs)
    assert not first.cache_hit
    assert second.cache_hit
    assert first.pool_digest == second.pool_digest
    assert len(calls) == 1
    assert (first.cache_dir / "CACHE_COMPLETE").is_file()
    assert len(xwam_hold_action(first.observation)) == 16


def test_static_geometry_rejects_failed_clik_without_executing_it() -> None:
    proprio = np.zeros(16, dtype=np.float64)
    proprio[[3, 11]] = 1.0
    observation = XWAMObservation(
        video=np.zeros((3, 8, 10, 3), dtype=np.float32),
        proprio=proprio,
        prompt="hold",
    )
    samples = (_sample(3, 0.0), _sample(5, 0.0))

    def roundtrip(_: dict[str, object]) -> dict[str, object]:
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "samples": [sample.to_payload() for sample in samples],
        }

    pool = XWAMRPCClient("inproc://geometry", roundtrip=roundtrip).generate(
        observation, seeds=(3, 5)
    )

    class Converter:
        def convert(self, source: object) -> object:
            candidate = source.execution_candidate
            if candidate.generation_seed == 3:
                return SimpleNamespace(
                    valid=False,
                    candidate_id=candidate.candidate_id,
                    qpos_candidate=None,
                )
            return SimpleNamespace(
                valid=True,
                candidate_id=candidate.candidate_id,
                qpos_candidate=SimpleNamespace(
                    candidate_id=candidate.candidate_id,
                    actions=((0.0,) * 14,),
                ),
            )

    class Checker:
        def __init__(self) -> None:
            self.evaluated = []

        def set_current_state(self, state: np.ndarray) -> None:
            assert state.shape == (14,)

        def evaluate(self, candidate_id: str, actions: np.ndarray) -> StaticCollisionResult:
            self.evaluated.append(candidate_id)
            return StaticCollisionResult(candidate_id, True, None, 0.2, (), len(actions))

    checker = Checker()
    result = evaluate_xwam_static_geometry(
        pool,
        converter=Converter(),
        collision_checker=checker,
        current_qpos=np.zeros(14),
    )
    assert not result.collision_results[0].collision_free
    assert result.collision_results[0].geometry_mode == "xwam_clik_conversion_rejected"
    assert checker.evaluated == [pool.candidates[1].candidate_id]
