from pathlib import Path

from cowam.coordination.expanded import (
    ExpandedOracleCoordinationLabeler,
    load_expanded_coordination_specs,
)
from cowam.coordination.labeler import (
    OracleCoordinationLabeler,
    load_pilot_coordination_specs,
)
from cowam.schemas import CoordinationFailure, FutureFrame, FutureSource, PredictedFuture

ROOT = Path(__file__).parents[2]
EXPANDED_CONFIG = ROOT / "configs" / "coordination" / "eight_tasks_v0.4.yaml"
PILOT_CONFIG = ROOT / "configs" / "coordination" / "pilot3.yaml"


def _agent(x: float, z: float, *, gripper_open: bool = False):
    return {
        "tcp_pose": (x, 0.0, z, 1.0, 0.0, 0.0, 0.0),
        "gripper_open": gripper_open,
    }


def _object(x: float, z: float, y: float = 0.0):
    return {
        "position": (x, y, z),
        "quaternion_wxyz": (1.0, 0.0, 0.0, 0.0),
    }


def _future(task: str, frames: tuple[FutureFrame, ...], *, success: bool = False):
    return PredictedFuture(
        candidate_id=f"{task}-candidate",
        source=FutureSource.ORACLE,
        frames=frames,
        metadata={"task_success": success},
    )


def test_expanded_config_covers_exact_frozen_portfolio() -> None:
    specs = load_expanded_coordination_specs(EXPANDED_CONFIG)
    assert tuple(specs) == (
        "handover_block",
        "lift_pot",
        "pick_dual_bottles",
        "place_dual_shoes",
        "place_cans_plasticbox",
        "stack_bowls_two",
        "handover_mic",
        "stack_blocks_two",
    )
    assert sum(spec.pilot_delegate for spec in specs.values()) == 3


def test_pilot_delegate_is_bitwise_behavior_compatible() -> None:
    expanded_spec = load_expanded_coordination_specs(EXPANDED_CONFIG)["lift_pot"]
    pilot_spec = load_pilot_coordination_specs(PILOT_CONFIG)["lift_pot"]
    initial = {"pot": _object(0.0, 0.78)}
    frame = FutureFrame(
        step=4,
        state=(0.0,) * 14,
        agent_states={"left": _agent(-0.1, 1.0), "right": _agent(0.1, 0.85)},
        object_states={"pot": _object(0.0, 0.81)},
        contacts=(),
        progress=0.5,
    )
    future = _future("lift_pot", (frame,))
    kwargs = {
        "initial_contacts": (),
        "initial_object_states": initial,
        "initial_progress": 0.0,
    }
    expected = OracleCoordinationLabeler(pilot_spec, **kwargs).label(future)
    actual = ExpandedOracleCoordinationLabeler(expanded_spec, **kwargs).label(future)
    assert actual == expected


def test_handover_mic_rejects_release_before_receiver_support() -> None:
    spec = load_expanded_coordination_specs(EXPANDED_CONFIG)["handover_mic"]
    initial_agents = {
        "left": _agent(-0.2, 0.75),
        "right": _agent(0.2, 0.75, gripper_open=True),
    }
    initial_objects = {"microphone": _object(-0.2, 0.75)}
    labeler = ExpandedOracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=initial_objects,
        initial_progress=0.0,
        initial_agent_states=initial_agents,
    )
    frame = FutureFrame(
        step=1,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.2, 0.75, gripper_open=True),
            "right": _agent(0.2, 0.75, gripper_open=True),
        },
        object_states=initial_objects,
        contacts=(),
        progress=0.0,
    )
    labels = labeler.label(_future("handover_mic", (frame,)))
    assert not labels.synchronized
    assert not labels.object_consistent
    assert not labels.recoverable
    assert CoordinationFailure.SYNCHRONIZATION in labels.failure_modes


def test_dual_shoe_cross_assignment_is_role_failure() -> None:
    spec = load_expanded_coordination_specs(EXPANDED_CONFIG)["place_dual_shoes"]
    objects = {
        "left_shoe": _object(-0.2, 0.75),
        "right_shoe": _object(0.2, 0.75),
        "shoe_box": _object(0.0, 0.75),
    }
    labeler = ExpandedOracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=objects,
        initial_progress=0.0,
    )
    frame = FutureFrame(
        step=2,
        state=(0.0,) * 14,
        agent_states={"left": _agent(0.2, 0.75), "right": _agent(-0.2, 0.75)},
        object_states=objects,
        contacts=(),
        progress=0.1,
    )
    labels = labeler.label(_future("place_dual_shoes", (frame,)))
    assert not labels.role_compatible
    assert labels.failure_modes == (CoordinationFailure.ROLE_COMPATIBILITY,)


def test_stack_rejects_top_release_before_bottom_alignment() -> None:
    spec = load_expanded_coordination_specs(EXPANDED_CONFIG)["stack_blocks_two"]
    objects = {
        "block1": _object(-0.2, 0.775),
        "block2": _object(0.2, 0.775),
    }
    initial_agents = {
        "left": _agent(-0.2, 0.775, gripper_open=True),
        "right": _agent(0.2, 0.775),
    }
    labeler = ExpandedOracleCoordinationLabeler(
        spec,
        initial_contacts=(),
        initial_object_states=objects,
        initial_progress=0.0,
        initial_agent_states=initial_agents,
    )
    frame = FutureFrame(
        step=3,
        state=(0.0,) * 14,
        agent_states={
            "left": _agent(-0.2, 0.775, gripper_open=True),
            "right": _agent(0.2, 0.775, gripper_open=True),
        },
        object_states=objects,
        contacts=(),
        progress=0.0,
    )
    labels = labeler.label(_future("stack_blocks_two", (frame,)))
    assert not labels.synchronized
    assert labels.event_timestamps["top_released_early"] == 3.0
