from __future__ import annotations

import numpy as np
import pytest

from cowam.coordination_validity import (
    STRESS_FAMILIES,
    build_coordination_validity_pool,
)
from cowam.proposers.xwam import XWAMObservation
from cowam.xwam_runtime import XWAMGeneratedSample, build_candidate_pool


def _fixture() -> tuple[XWAMObservation, object]:
    observation = XWAMObservation(
        video=np.zeros((3, 8, 8, 3), dtype=np.float32),
        proprio=np.array(
            [0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0,
             0.4, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        ),
        prompt="coordinate both arms",
    )
    samples = []
    for seed in (11, 12):
        actions = np.tile(
            np.arange(14, dtype=np.float32) * 0.001 + 0.0001 * seed,
            (12, 1),
        )
        samples.append(
            XWAMGeneratedSample(
                generation_seed=seed,
                relative_actions=actions,
                predicted_proprios=np.zeros((12, 16), dtype=np.float32),
                rgb_futures=np.zeros((12, 3, 8, 8, 3), dtype=np.uint8),
                depth_futures=np.zeros((12, 3, 8, 8, 3), dtype=np.uint8),
            )
        )
    return observation, build_candidate_pool(observation, samples)


@pytest.mark.parametrize("family", STRESS_FAMILIES)
def test_coordination_stress_is_deterministic_and_oracle_free(family: str) -> None:
    observation, natural = _fixture()
    first = build_coordination_validity_pool(
        observation, natural, stress_family=family
    )
    second = build_coordination_validity_pool(
        observation, natural, stress_family=family
    )
    assert len(first.pool.samples) == 3
    assert first.stress_index == 2
    assert first.manifest()["stress_family"] == family
    assert first.manifest()["oracle_free_construction"] is True
    np.testing.assert_array_equal(
        first.pool.samples[-1].relative_actions,
        second.pool.samples[-1].relative_actions,
    )
    np.testing.assert_array_equal(
        first.pool.samples[-1].rgb_futures,
        natural.samples[0].rgb_futures,
    )


def test_coordination_stresses_change_source_action() -> None:
    observation, natural = _fixture()
    for family in STRESS_FAMILIES:
        controlled = build_coordination_validity_pool(
            observation, natural, stress_family=family
        )
        assert not np.array_equal(
            controlled.pool.samples[-1].relative_actions,
            natural.samples[0].relative_actions,
        )
