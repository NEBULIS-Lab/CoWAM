from __future__ import annotations

import numpy as np

from cowam.controlled_opportunity import (
    build_controlled_cross_modal_opportunity_pool,
    build_controlled_opportunity_pool,
    build_pairing_shuffle_ablation,
    force_gripper_release,
)
from cowam.proposers.xwam import XWAMObservation
from cowam.xwam_runtime import XWAMGeneratedSample, build_candidate_pool


def _observation() -> XWAMObservation:
    return XWAMObservation(
        video=np.zeros((3, 8, 8, 3), dtype=np.float32),
        proprio=np.asarray(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2] * 2,
            dtype=np.float64,
        ),
        prompt="test",
    )


def _sample(seed: int, offset: int) -> XWAMGeneratedSample:
    actions = np.zeros((4, 14), dtype=np.float32)
    actions[:, 0] = 0.01 * (offset + 1)
    proprios = np.full((3, 16), offset, dtype=np.float32)
    rgb = np.full((3, 3, 4, 4, 3), 10 * offset, dtype=np.uint8)
    depth = np.full((3, 3, 4, 4, 3), 10 * offset + 1, dtype=np.uint8)
    return XWAMGeneratedSample(seed, actions, proprios, rgb, depth)


def test_force_gripper_release_reaches_and_holds_target() -> None:
    observation = _observation()
    actions = np.zeros((4, 14), dtype=np.float32)
    actions[0, 6] = 0.1
    actions[0, 13] = -0.1
    released = force_gripper_release(
        actions,
        observation.proprio,
        release_step=1,
        release_target=1.0,
    )
    assert np.isclose(observation.proprio[7] + released[:2, 6].sum(), 1.0)
    assert np.isclose(observation.proprio[15] + released[:2, 13].sum(), 1.0)
    assert np.all(released[2:, (6, 13)] == 0.0)


def test_controlled_pool_preserves_naturals_and_appends_stress() -> None:
    observation = _observation()
    samples = tuple(_sample(100 + index, index) for index in range(4))
    natural = build_candidate_pool(observation, samples)
    controlled = build_controlled_opportunity_pool(
        observation,
        natural,
        release_step=1,
    )
    assert len(controlled.pool.candidates) == 5
    assert controlled.stress_index == 4
    assert controlled.ordered_indices(baseline_index=4) == (4, 0, 1, 2, 3)
    assert controlled.ordered_indices(baseline_index=0) == (0, 1, 2, 3, 4)
    for original, retained in zip(samples, controlled.pool.samples[:4], strict=True):
        assert np.array_equal(original.relative_actions, retained.relative_actions)
        assert np.array_equal(original.rgb_futures, retained.rgb_futures)
    stress = controlled.pool.samples[4]
    assert np.array_equal(stress.rgb_futures, samples[0].rgb_futures[::-1])
    assert controlled.pool.candidates[4].metadata["controlled_stress"] is True


def test_cross_modal_stress_keeps_proprio_and_reverses_rgbd() -> None:
    observation = _observation()
    samples = tuple(_sample(100 + index, index) for index in range(4))
    natural = build_candidate_pool(observation, samples)
    controlled = build_controlled_cross_modal_opportunity_pool(
        observation,
        natural,
        future_transform="reverse_time_rgb_depth_keep_proprio",
    )
    stress = controlled.pool.samples[4]
    assert np.array_equal(stress.predicted_proprios, samples[0].predicted_proprios)
    assert np.array_equal(stress.rgb_futures, samples[0].rgb_futures[::-1])
    assert np.array_equal(stress.depth_futures, samples[0].depth_futures[::-1])
    assert (
        controlled.manifest()["future_transform"]
        == "reverse_time_rgb_depth_keep_proprio"
    )
    assert (
        controlled.pool.candidates[4].metadata["future_transform"]
        == "reverse_time_rgb_depth_keep_proprio"
    )


def test_cross_modal_builder_preserves_legacy_transform() -> None:
    observation = _observation()
    samples = tuple(_sample(100 + index, index) for index in range(4))
    natural = build_candidate_pool(observation, samples)
    legacy = build_controlled_opportunity_pool(observation, natural)
    generalized = build_controlled_cross_modal_opportunity_pool(
        observation,
        natural,
        future_transform="reverse_time_rgb_depth_proprio",
    )
    legacy_stress = legacy.pool.samples[legacy.stress_index]
    generalized_stress = generalized.pool.samples[generalized.stress_index]
    assert np.array_equal(
        generalized_stress.relative_actions, legacy_stress.relative_actions
    )
    assert np.array_equal(
        generalized_stress.predicted_proprios, legacy_stress.predicted_proprios
    )
    assert np.array_equal(generalized_stress.rgb_futures, legacy_stress.rgb_futures)
    assert np.array_equal(
        generalized_stress.depth_futures, legacy_stress.depth_futures
    )
    assert generalized.manifest() == legacy.manifest()


def test_pairing_shuffle_preserves_actions_and_rotates_futures() -> None:
    observation = _observation()
    natural = build_candidate_pool(
        observation,
        tuple(_sample(100 + index, index) for index in range(4)),
    )
    controlled = build_controlled_opportunity_pool(observation, natural)
    shuffled = build_pairing_shuffle_ablation(observation, controlled, shift=1)
    for index, sample in enumerate(shuffled.samples):
        assert np.array_equal(
            sample.relative_actions,
            controlled.pool.samples[index].relative_actions,
        )
        assert np.array_equal(
            sample.rgb_futures,
            controlled.pool.samples[(index + 1) % 5].rgb_futures,
        )
        assert (
            shuffled.candidates[index].metadata["future_source_index"]
            == (index + 1) % 5
        )
