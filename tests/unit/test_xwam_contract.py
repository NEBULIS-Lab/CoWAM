import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cowam.proposers.xwam import (
    XWAM_VIEW_ORDER,
    XWAMSourceCandidate,
    _canonical_wxyz,
    extract_xwam_observation,
    official_xwam_seed,
    relative_actions_to_absolute_ee,
)


def test_canonical_quaternion_has_deterministic_positive_sign() -> None:
    rotation = Rotation.from_quat([0.0, 0.0, 0.0, -1.0])
    np.testing.assert_array_equal(_canonical_wxyz(rotation), [1.0, 0.0, 0.0, 0.0])


def _raw_observation() -> dict:
    sensors = {
        name: {"rgb": np.full((4, 5, 3), index * 20, dtype=np.uint8)}
        for index, name in enumerate(
            ("front_camera", "right_camera", "head_camera", "left_camera")
        )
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


def test_xwam_observation_uses_official_three_view_order() -> None:
    observation = extract_xwam_observation(_raw_observation(), "move both objects")
    assert observation.view_order == XWAM_VIEW_ORDER
    assert observation.video.shape == (3, 4, 5, 3)
    source_values = {
        name: int(_raw_observation()["observation"][name]["rgb"][0, 0, 0])
        for name in XWAM_VIEW_ORDER
    }
    recovered = [int(round((float(frame[0, 0, 0]) + 1.0) * 127.5)) for frame in observation.video]
    assert recovered == [source_values[name] for name in XWAM_VIEW_ORDER]
    assert observation.proprio.shape == (16,)
    assert observation.proprio[[7, 15]].tolist() == [0.25, 0.75]


def test_zero_relative_actions_preserve_robotwin_endposes() -> None:
    raw = _raw_observation()
    observation = extract_xwam_observation(raw, "hold")
    absolute = relative_actions_to_absolute_ee(
        observation.proprio,
        np.zeros((2, 14), dtype=np.float32),
    )
    expected_left = np.concatenate(
        (raw["endpose"]["left_endpose"], [raw["endpose"]["left_gripper"]])
    )
    expected_right = np.concatenate(
        (raw["endpose"]["right_endpose"], [raw["endpose"]["right_gripper"]])
    )
    np.testing.assert_allclose(absolute[0, :8], expected_left, atol=1e-7)
    np.testing.assert_allclose(absolute[0, 8:], expected_right, atol=1e-7)
    np.testing.assert_allclose(absolute[1], absolute[0], atol=1e-7)


def test_source_candidate_has_stable_ids_and_action_hashes() -> None:
    observation = extract_xwam_observation(_raw_observation(), "hold")
    relative = np.zeros((4, 14), dtype=np.float32)
    seed = official_xwam_seed(0, 3, 12)
    first = XWAMSourceCandidate.from_output(
        sample_index=2,
        generation_seed=seed,
        initial_proprio=observation.proprio,
        relative_actions=relative,
    )
    second = XWAMSourceCandidate.from_output(
        sample_index=2,
        generation_seed=seed,
        initial_proprio=observation.proprio,
        relative_actions=relative,
    )
    assert first.source_candidate.candidate_id == f"xwam-sample-02-seed-{seed}"
    assert first.execution_candidate.candidate_id == first.source_candidate.candidate_id
    assert first.relative_action_sha256 == second.relative_action_sha256
    assert first.absolute_ee_sha256 == second.absolute_ee_sha256
    assert first.source_candidate.action_spec.representation.startswith("relative_dual_ee")
    assert first.execution_candidate.action_spec.representation.startswith("absolute_dual_ee")


def test_xwam_contract_rejects_missing_view_and_wrong_action_shape() -> None:
    raw = _raw_observation()
    del raw["observation"]["left_camera"]
    with pytest.raises(ValueError, match="missing views"):
        extract_xwam_observation(raw, "hold")
    with pytest.raises(ValueError, match=r"shape \[T,14\]"):
        relative_actions_to_absolute_ee(np.zeros(16), np.zeros((2, 16)))
