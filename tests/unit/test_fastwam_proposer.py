import numpy as np
import pytest

from cowam.proposers import FastWAMProposer
from cowam.schemas import Observation


class _FakeFastWAMPolicy:
    def __init__(self) -> None:
        self.seed = 99

    def _infer_action_chunk(self, observation, instruction):
        assert observation["joint_action"]["vector"].shape == (14,)
        assert instruction == "lift the pot"
        return np.full((4, 14), self.seed, dtype=np.float32)


def _observation() -> Observation:
    camera = {"rgb": np.zeros((8, 8, 3), dtype=np.uint8)}
    return Observation(
        episode_id="test",
        step=0,
        instruction="lift the pot",
        state=(0.0,) * 14,
        sensors={
            "head_camera": camera,
            "left_camera": camera,
            "right_camera": camera,
        },
    )


def test_fastwam_proposer_varies_seed_and_restores_policy_state() -> None:
    policy = _FakeFastWAMPolicy()
    candidates = FastWAMProposer(policy, base_seed=7).propose(_observation(), count=3)

    assert [candidate.generation_seed for candidate in candidates] == [7, 8, 9]
    assert [candidate.candidate_id for candidate in candidates] == [
        "fastwam-seed-7",
        "fastwam-seed-8",
        "fastwam-seed-9",
    ]
    assert all(candidate.actions[0][0] == candidate.generation_seed for candidate in candidates)
    assert policy.seed == 99


def test_fastwam_proposer_requires_a_counterfactual_pool() -> None:
    with pytest.raises(ValueError, match="at least two"):
        FastWAMProposer(_FakeFastWAMPolicy()).propose(_observation(), count=1)
