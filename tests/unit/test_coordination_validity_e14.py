from __future__ import annotations

import numpy as np

from cowam.coordination_validity_e14 import (
    _executable_asymmetric_lift,
    _subsuccess_asymmetric_release,
)


def test_e14_sync_motion_keeps_both_arms_executable() -> None:
    actions = _executable_asymmetric_lift(
        np.zeros((32, 14), dtype=np.float32),
        lift_steps=10,
        left_lift_per_step=0.009,
        right_drop_per_step=0.003,
    )
    assert np.all(np.abs(actions[:, 2]) > 0.0)
    assert np.all(np.abs(actions[:, 9]) > 0.0)
    assert np.isclose(actions[:10, 2].sum(), 0.09)
    assert np.isclose(actions[:10, 9].sum(), -0.03)


def test_e14_release_occurs_below_old_success_lift() -> None:
    proprio = np.zeros(16, dtype=np.float64)
    actions = _subsuccess_asymmetric_release(
        np.zeros((32, 14), dtype=np.float32),
        proprio,
        lift_steps=4,
        lift_per_step=0.0025,
        post_release_steps=5,
        release_target=1.0,
    )
    assert np.isclose(actions[:4, 2].sum(), 0.01)
    assert np.isclose(actions[:4, 9].sum(), 0.01)
    assert np.isclose(proprio[7] + actions[:, 6].sum(), 1.0)
    assert np.all(np.abs(actions[4:, 2]) > 0.0)
    assert np.all(np.abs(actions[4:, 9]) > 0.0)
