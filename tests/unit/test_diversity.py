import numpy as np
import pytest

from cowam.evaluation.diversity import (
    candidate_action_distance_matrix,
    summarize_candidate_actions,
)


def test_candidate_diversity_separates_agents_and_gripper_timing() -> None:
    actions = np.zeros((3, 4, 14), dtype=np.float32)
    actions[1, :, :6] = 1.0
    actions[2, :, 7:13] = 2.0
    actions[1, 2:, 6] = 1.0
    actions[2, 1:, 13] = 1.0
    initial_state = np.zeros(14, dtype=np.float32)

    report = summarize_candidate_actions(actions, initial_state=initial_state)

    assert report["candidate_count"] == 3
    assert report["horizon"] == 4
    assert report["pairwise_mean_abs"]["joint"]["mean"] > 0.0
    assert report["pairwise_mean_abs"]["left"]["mean"] > 0.0
    assert report["pairwise_mean_abs"]["right"]["mean"] > 0.0
    assert report["gripper"]["left"]["transition_steps"] == [None, 2, None]
    assert report["gripper"]["right"]["transition_steps"] == [None, None, 1]
    assert report["gripper"]["left"]["unique_pattern_count"] == 2


def test_candidate_diversity_validates_shape_and_initial_state() -> None:
    with pytest.raises(ValueError, match="at least two"):
        summarize_candidate_actions(np.zeros((1, 4, 14)))
    with pytest.raises(ValueError, match="Initial state"):
        summarize_candidate_actions(np.zeros((2, 4, 14)), initial_state=(0.0,) * 13)


def test_candidate_action_distance_rewards_event_difference() -> None:
    actions = np.zeros((2, 4, 14), dtype=np.float32)
    actions[1, 2:, 6] = 1.0

    distance = candidate_action_distance_matrix(
        actions,
        initial_state=(0.0,) * 14,
        event_weight=0.1,
    )

    assert distance.shape == (2, 2)
    assert distance[0, 0] == 0.0
    assert distance[0, 1] == pytest.approx(0.02)
