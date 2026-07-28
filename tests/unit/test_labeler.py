from __future__ import annotations

from pathlib import Path

from cowam.coordination import OracleCoordinationLabeler, load_pilot_coordination_specs
from cowam.schemas import CoordinationFailure, FutureFrame, FutureSource, PredictedFuture

CONFIG = Path(__file__).parents[2] / "configs" / "coordination" / "pilot3.yaml"


def _agent(x: float, z: float, *, gripper_open: bool = False):
    return {"tcp_pose": (x, 0.0, z, 1.0, 0.0, 0.0, 0.0), "gripper_open": gripper_open}


def _object(x: float, z: float, quaternion=(1.0, 0.0, 0.0, 0.0)):
    return {"position": (x, 0.0, z), "quaternion_wxyz": quaternion}


def _future(task: str, frames: tuple[FutureFrame, ...], *, success: bool = False):
    return PredictedFuture(
        candidate_id=f"{task}-candidate",
        source=FutureSource.ORACLE,
        frames=frames,
        metadata={"task_success": success},
    )


def test_lift_labeler_reports_synchronization_and_tilt() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["lift_pot"]
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states={"pot": _object(0.0, 0.78)},
        initial_progress=0.0,
    )
    frame = FutureFrame(
        step=4,
        state=(0.0,) * 14,
        agent_states={"left": _agent(-0.1, 1.0), "right": _agent(0.1, 0.85)},
        object_states={"pot": _object(0.0, 0.81, (0.7, 0.7, 0.0, 0.0))},
        contacts=(),
        progress=0.5,
    )

    labels = labeler.label(_future("lift_pot", (frame,)))

    assert labels.failure_modes == (
        CoordinationFailure.SYNCHRONIZATION,
        CoordinationFailure.OBJECT_CONSISTENCY,
    )
    assert labels.recoverable
    assert labels.progress_made


def test_cross_arm_contact_is_collision_but_object_contact_is_not() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["lift_pot"]
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states={"pot": _object(0.0, 0.78)},
        initial_progress=0.0,
    )
    frame = FutureFrame(
        step=4,
        state=(0.0,) * 14,
        agent_states={"left": _agent(-0.1, 0.9), "right": _agent(0.1, 0.9)},
        object_states={"pot": _object(0.0, 0.79)},
        contacts=(
            {"body_a": "fl_link8", "body_b": "link_1", "impulse_l2_sum": 0.5},
            {"body_a": "fl_link7", "body_b": "fr_link7", "impulse_l2_sum": 0.5},
        ),
        progress=0.2,
    )

    labels = labeler.label(_future("lift_pot", (frame,)))

    assert not labels.collision_free
    assert CoordinationFailure.COLLISION in labels.failure_modes
    assert len(labels.metadata["dangerous_contact_deltas"]) == 1


def test_dual_bottle_cross_assignment_is_role_failure() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["pick_dual_bottles"]
    initial = {"bottle1": _object(-0.2, 0.75), "bottle2": _object(0.2, 0.75)}
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=initial,
        initial_progress=0.0,
    )
    frame = FutureFrame(
        step=4,
        state=(0.0,) * 14,
        agent_states={"left": _agent(0.2, 0.75), "right": _agent(-0.2, 0.75)},
        object_states=initial,
        contacts=(),
        progress=0.1,
    )

    labels = labeler.label(_future("pick_dual_bottles", (frame,)))

    assert not labels.role_compatible
    assert labels.failure_modes == (CoordinationFailure.ROLE_COMPATIBILITY,)


def test_reaching_motion_is_not_labeled_as_no_progress() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["lift_pot"]
    initial_agents = {"left": _agent(-0.3, 0.8), "right": _agent(0.3, 0.8)}
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states={"pot": _object(0.0, 0.78)},
        initial_progress=0.0,
        initial_agent_states=initial_agents,
    )
    frames = tuple(
        FutureFrame(
            step=step,
            state=(0.0,) * 14,
            agent_states={
                "left": _agent(-0.3 + 0.01 * step, 0.8),
                "right": _agent(0.3 - 0.01 * step, 0.8),
            },
            object_states={"pot": _object(0.0, 0.78)},
            progress=0.0,
        )
        for step in range(1, 5)
    )

    labels = labeler.label(_future("lift_pot", frames))

    assert labels.coordination_valid
    assert labels.progress_made
    assert labels.metadata["progress_reason"] == "agent_motion"
    assert labels.metadata["agent_motion_path_length"] > 0.02


def test_static_long_horizon_is_labeled_as_no_progress() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["lift_pot"]
    agents = {"left": _agent(-0.3, 0.8), "right": _agent(0.3, 0.8)}
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states={"pot": _object(0.0, 0.78)},
        initial_progress=0.0,
        initial_agent_states=agents,
    )
    frames = tuple(
        FutureFrame(
            step=step,
            state=(0.0,) * 14,
            agent_states=agents,
            object_states={"pot": _object(0.0, 0.78)},
            progress=0.0,
        )
        for step in range(1, 5)
    )

    labels = labeler.label(_future("lift_pot", frames))

    assert labels.failure_modes == (CoordinationFailure.NO_PROGRESS,)
    assert labels.metadata["progress_reason"] == "stalled"
    assert labels.metadata["agent_motion_path_length"] == 0.0


def test_handover_initial_sender_release_without_receiver_support_fails() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["handover_block"]
    objects = {
        "box": _object(-0.01, 1.0),
        "target_box": _object(0.25, 0.75),
    }
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=objects,
        initial_progress=0.0,
        initial_agent_states={
            "left": _agent(-0.01, 1.0),
            "right": _agent(0.30, 1.0, gripper_open=True),
        },
    )
    frame = FutureFrame(
        step=10,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.30, 1.0, gripper_open=True),
            "right": _agent(0.30, 1.0, gripper_open=True),
        },
        object_states=objects,
        progress=0.1,
    )

    labels = labeler.label(_future("handover_block", (frame,)))

    assert labels.event_timestamps == {"sender_grasp": 9.0, "sender_release": 10.0}
    assert labels.failure_modes == (
        CoordinationFailure.SYNCHRONIZATION,
        CoordinationFailure.OBJECT_CONSISTENCY,
        CoordinationFailure.IRRECOVERABLE,
    )


def test_handover_initial_receiver_support_allows_sender_release() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["handover_block"]
    objects = {
        "box": _object(-0.01, 1.0),
        "target_box": _object(0.25, 0.75),
    }
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=objects,
        initial_progress=0.0,
        initial_agent_states={
            "left": _agent(-0.01, 1.0),
            "right": _agent(0.01, 1.0),
        },
    )
    frame = FutureFrame(
        step=10,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.30, 1.0, gripper_open=True),
            "right": _agent(0.01, 1.0),
        },
        object_states=objects,
        progress=0.1,
    )

    labels = labeler.label(_future("handover_block", (frame,)))

    assert labels.coordination_valid
    assert labels.event_timestamps == {
        "sender_grasp": 9.0,
        "receiver_secure": 9.0,
        "sender_release": 10.0,
    }


def test_handover_open_gripper_contact_is_not_support() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["handover_block"]
    objects = {
        "box": _object(-0.01, 1.0),
        "target_box": _object(0.25, 0.75),
    }
    contacts = (
        {"body_a": "fl_link7", "body_b": "box", "impulse_l2_sum": 0.1},
        {"body_a": "fr_link7", "body_b": "box", "impulse_l2_sum": 0.1},
    )
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=contacts,
        initial_object_states=objects,
        initial_progress=0.0,
        initial_agent_states={
            "left": _agent(-0.01, 1.0),
            "right": _agent(0.01, 1.0, gripper_open=True),
        },
    )
    frame = FutureFrame(
        step=10,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.01, 1.0, gripper_open=True),
            "right": _agent(0.01, 1.0, gripper_open=True),
        },
        object_states=objects,
        contacts=contacts,
        progress=0.1,
    )

    labels = labeler.label(_future("handover_block", (frame,)))

    assert labels.event_timestamps == {"sender_grasp": 9.0, "sender_release": 10.0}
    assert CoordinationFailure.SYNCHRONIZATION in labels.failure_modes
    assert CoordinationFailure.OBJECT_CONSISTENCY in labels.failure_modes
    assert CoordinationFailure.IRRECOVERABLE in labels.failure_modes


def test_handover_sender_role_stays_fixed_after_transfer() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["handover_block"]
    initial = {
        "box": _object(0.10, 0.90),
        "target_box": _object(0.25, 0.75),
    }
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=initial,
        initial_progress=0.8,
        initial_agent_states={
            "left": _agent(-0.20, 0.90, gripper_open=True),
            "right": _agent(0.10, 0.90),
        },
    )
    frame = FutureFrame(
        step=20,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.20, 0.80, gripper_open=True),
            "right": _agent(0.25, 0.75, gripper_open=True),
        },
        object_states={
            "box": _object(0.25, 0.75),
            "target_box": initial["target_box"],
        },
        progress=1.0,
    )

    labels = labeler.label(_future("handover_block", (frame,), success=True))

    assert labels.coordination_valid
    assert labels.event_timestamps == {"receiver_secure": 19.0}


def test_handover_supported_lowering_is_not_a_drop() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["handover_block"]
    initial = {
        "box": _object(-0.10, 1.00),
        "target_box": _object(0.25, 0.75),
    }
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=initial,
        initial_progress=0.2,
        initial_agent_states={
            "left": _agent(-0.10, 1.00),
            "right": _agent(0.30, 0.90, gripper_open=True),
        },
    )
    frame = FutureFrame(
        step=20,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.05, 0.90),
            "right": _agent(0.30, 0.90, gripper_open=True),
        },
        object_states={
            "box": _object(-0.05, 0.90),
            "target_box": initial["target_box"],
        },
        progress=0.4,
    )

    labels = labeler.label(_future("handover_block", (frame,)))

    assert labels.coordination_valid
    assert labels.recoverable


def test_handover_receiver_support_loss_away_from_target_fails() -> None:
    spec = load_pilot_coordination_specs(CONFIG)["handover_block"]
    objects = {
        "box": _object(0.10, 0.90),
        "target_box": _object(0.25, 0.75),
    }
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=objects,
        initial_progress=0.5,
        initial_agent_states={
            "left": _agent(-0.20, 0.90, gripper_open=True),
            "right": _agent(0.10, 0.90),
        },
    )
    frame = FutureFrame(
        step=20,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.20, 0.90, gripper_open=True),
            "right": _agent(0.30, 0.90, gripper_open=True),
        },
        object_states=objects,
        progress=0.6,
    )

    labels = labeler.label(_future("handover_block", (frame,)))

    assert not labels.object_consistent
    assert not labels.recoverable
    assert CoordinationFailure.IRRECOVERABLE in labels.failure_modes
