import pytest

from cowam.schemas import (
    ROBOTWIN_QPOS_14,
    CoordinationFailure,
    CoordinationLabels,
    JointActionCandidate,
)


def test_robotwin_action_spec_round_trip() -> None:
    vector = tuple(float(index) for index in range(14))
    split = ROBOTWIN_QPOS_14.split(vector)

    assert tuple(split) == ("left", "right")
    assert len(split["left"]) == 7
    assert len(split["right"]) == 7
    assert ROBOTWIN_QPOS_14.merge(split) == vector


def test_candidate_rejects_wrong_action_dimension() -> None:
    with pytest.raises(ValueError, match="expected 14"):
        JointActionCandidate.from_sequence("candidate-0", [[0.0] * 13])


def test_coordination_labels_require_exact_failure_sublabels() -> None:
    labels = CoordinationLabels(
        candidate_id="candidate-0",
        coordination_valid=False,
        task_success=False,
        failure_modes=(CoordinationFailure.SYNCHRONIZATION,),
        synchronized=False,
        progress_delta=-0.1,
        min_inter_agent_distance=0.2,
    )

    assert not labels.synchronized
    assert labels.collision_free

    with pytest.raises(ValueError, match="exactly match"):
        CoordinationLabels(
            candidate_id="candidate-1",
            coordination_valid=False,
            task_success=False,
            failure_modes=(CoordinationFailure.COLLISION,),
            synchronized=False,
        )
