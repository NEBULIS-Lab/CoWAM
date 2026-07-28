import numpy as np
import pytest

from cowam.evaluation.selection_audit import compare_candidate_selection


def test_selection_audit_compares_against_same_draw_prefix() -> None:
    actions = np.zeros((4, 4, 14), dtype=np.float32)
    actions[1, :, :6] = 0.01
    actions[2, :, :6] = 0.02
    actions[3, :, :6] = 0.03
    actions[3, 2:, 6] = 1.0

    report = compare_candidate_selection(
        actions,
        selected_indices=(1, 3),
        initial_state=(0.0,) * 14,
    )

    assert report["prefix_indices"] == [0, 1]
    assert report["selected_indices"] == [1, 3]
    assert report["delta"]["pairwise_mean_abs"]["joint"] > 0.0
    assert report["delta"]["selection_distance"]["min"] > 0.0
    assert report["delta"]["gripper_unique_transition_step_count"]["left"] == 1


def test_selection_audit_validates_indices() -> None:
    actions = np.zeros((3, 4, 14), dtype=np.float32)
    with pytest.raises(ValueError, match="unique"):
        compare_candidate_selection(
            actions,
            selected_indices=(1, 1),
            initial_state=(0.0,) * 14,
        )
