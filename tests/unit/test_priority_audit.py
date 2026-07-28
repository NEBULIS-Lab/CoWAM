import numpy as np
import pytest

from cowam.evaluation.priority_audit import compare_priority_candidates


def _pools() -> tuple[np.ndarray, np.ndarray]:
    natural = np.zeros((4, 6, 14), dtype=np.float32)
    for index in range(4):
        natural[index, :, :6] = index * 0.01
        natural[index, :, 7:13] = index * 0.01
    priority = np.repeat(natural[:1], 4, axis=0)
    priority[1, :2] = 0.0
    priority[1, 2:] = natural[0, :-2]
    priority[2, :2, :7] = 0.0
    priority[2, 2:, :7] = natural[0, :-2, :7]
    priority[2, :, 7:] = natural[0, :, 7:]
    priority[3, :, :7] = natural[0, :, :7]
    priority[3, :2, 7:] = 0.0
    priority[3, 2:, 7:] = natural[0, :-2, 7:]
    natural[:, :, 6] = 1.0
    natural[:, :, 13] = 1.0
    priority[:, :, 6] = 1.0
    priority[:, :, 13] = 1.0
    priority[1, :2, 6] = 0.0
    priority[1, :2, 13] = 0.0
    priority[2, :2, 6] = 0.0
    priority[3, :2, 13] = 0.0
    return natural, priority


def test_priority_audit_preserves_baseline_and_detects_timing_events() -> None:
    natural, priority = _pools()

    report = compare_priority_candidates(
        natural,
        priority,
        initial_state=(0.0,) * 14,
    )

    assert report["baseline_actions_max_abs"] == 0.0
    assert report["all_control_variants_distinct"]
    assert report["event_gain"]["any_positive"]
    assert report["priority"]["gripper"]["left"]["unique_transition_step_count"] == 2


def test_priority_audit_requires_like_for_like_k4() -> None:
    natural, priority = _pools()
    with pytest.raises(ValueError, match="K=4"):
        compare_priority_candidates(
            natural[:3],
            priority,
            initial_state=(0.0,) * 14,
        )
