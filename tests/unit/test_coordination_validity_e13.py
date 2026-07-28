from __future__ import annotations

from pathlib import Path

import numpy as np

from cowam.coordination.e13 import E13_LABELER_VERSION, E13OracleCoordinationLabeler
from cowam.coordination.v031 import load_v031_coordination_specs
from cowam.coordination_validity_e13 import build_e13_coordination_validity_pool
from cowam.proposers.xwam import BASE_COORD_XFORM, XWAMObservation
from cowam.schemas import CoordinationFailure, FutureFrame, FutureSource, PredictedFuture
from cowam.xwam_runtime import XWAMGeneratedSample, build_candidate_pool

CONFIG = Path(__file__).parents[2] / "configs" / "coordination" / "eight_tasks_v0.5.yaml"


def _object(x: float, y: float, z: float) -> dict[str, object]:
    return {
        "position": (x, y, z),
        "quaternion_wxyz": (1.0, 0.0, 0.0, 0.0),
    }


def _agent(x: float, y: float, z: float, *, opened: bool = False):
    return {
        "tcp_pose": (x, y, z, 1.0, 0.0, 0.0, 0.0),
        "gripper_open": opened,
    }


def _fixture():
    left_world = np.array((-0.15, 0.10, 0.86))
    right_world = np.array((0.18, 0.10, 0.86))
    proprio = np.zeros(16, dtype=np.float64)
    proprio[:3] = left_world @ BASE_COORD_XFORM.T
    proprio[3] = 1.0
    proprio[7] = 1.0
    proprio[8:11] = right_world @ BASE_COORD_XFORM.T
    proprio[11] = 1.0
    proprio[15] = 1.0
    observation = XWAMObservation(
        video=np.zeros((3, 8, 8, 3), dtype=np.float32),
        proprio=proprio,
        prompt="coordinate both arms",
    )
    samples = tuple(
        XWAMGeneratedSample(
            generation_seed=seed,
            relative_actions=np.full((32, 14), 0.0001, dtype=np.float32),
            predicted_proprios=np.zeros((9, 16), dtype=np.float32),
            rgb_futures=np.zeros((9, 3, 8, 8, 3), dtype=np.uint8),
            depth_futures=np.zeros((9, 3, 8, 8, 3), dtype=np.uint8),
        )
        for seed in (11, 12)
    )
    objects = {
        "bottle1": _object(-0.16, 0.12, 0.75),
        "bottle2": _object(0.18, 0.12, 0.75),
        "pot": _object(0.0, 0.0, 0.76),
    }
    agents = {
        "left": _agent(*left_world),
        "right": _agent(*right_world),
    }
    return observation, build_candidate_pool(observation, samples), objects, agents


def test_e13_asymmetric_lift_is_state_aligned() -> None:
    observation, natural, objects, agents = _fixture()
    controlled = build_e13_coordination_validity_pool(
        observation,
        natural,
        task_name="lift_pot",
        initial_object_states=objects,
        initial_agent_states=agents,
        stress_family="synchronization_delay",
    )
    actions = controlled.pool.samples[-1].relative_actions
    assert np.isclose(actions[:, 2].sum(), 0.12)
    assert np.isclose(actions[:, 9].sum(), 0.0)
    assert controlled.transform_parameters["construction"].endswith("asymmetric_lift")


def test_e13_role_stress_places_right_arm_near_wrong_bottle() -> None:
    observation, natural, objects, agents = _fixture()
    controlled = build_e13_coordination_validity_pool(
        observation,
        natural,
        task_name="pick_dual_bottles",
        initial_object_states=objects,
        initial_agent_states=agents,
        stress_family="role_swap",
    )
    actions = controlled.pool.samples[-1].relative_actions
    right_displacement_world = actions[:, 7:10].sum(axis=0) @ BASE_COORD_XFORM
    right_final = np.asarray(agents["right"]["tcp_pose"][:3]) + right_displacement_world
    bottle1 = np.asarray(objects["bottle1"]["position"])
    bottle2 = np.asarray(objects["bottle2"]["position"])
    assert np.linalg.norm(right_final - bottle1) < np.linalg.norm(right_final - bottle2)
    assert np.isclose(observation.proprio[15] + actions[:, 13].sum(), 0.0)


def test_e13_release_lifts_before_opening() -> None:
    observation, natural, objects, agents = _fixture()
    controlled = build_e13_coordination_validity_pool(
        observation,
        natural,
        task_name="lift_pot",
        initial_object_states=objects,
        initial_agent_states=agents,
        stress_family="shared_object_release",
    )
    actions = controlled.pool.samples[-1].relative_actions
    assert np.isclose(actions[:5, 2].sum(), 0.05)
    assert np.isclose(actions[:5, 9].sum(), 0.05)
    assert np.isclose(observation.proprio[7] + actions[:, 6].sum(), 1.0)
    assert controlled.transform_parameters["release_step"] == 5


def test_e13_lift_label_detects_drop_from_peak() -> None:
    spec = load_v031_coordination_specs(CONFIG)["lift_pot"]
    agents = {
        "left": _agent(-0.2, 0.0, 0.85),
        "right": _agent(0.2, 0.0, 0.85),
    }
    labeler = E13OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states={"pot": _object(0.0, 0.0, 0.78)},
        initial_progress=0.0,
        initial_agent_states=agents,
    )
    future = PredictedFuture(
        candidate_id="lift-release",
        source=FutureSource.ORACLE,
        frames=(
            FutureFrame(
                step=1,
                state=(0.0,) * 14,
                agent_states=agents,
                object_states={"pot": _object(0.0, 0.0, 0.84)},
                progress=0.3,
            ),
            FutureFrame(
                step=2,
                state=(0.0,) * 14,
                agent_states=agents,
                object_states={"pot": _object(0.0, 0.0, 0.78)},
                progress=0.1,
            ),
        ),
        metadata={"task_success": False},
    )
    labels = labeler.label(future)
    assert not labels.object_consistent
    assert not labels.recoverable
    assert CoordinationFailure.OBJECT_CONSISTENCY in labels.failure_modes
    assert labels.metadata["labeler_version"] == E13_LABELER_VERSION
