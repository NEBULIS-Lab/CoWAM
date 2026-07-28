from cowam.evaluation import select_oracle_candidate
from cowam.schemas import CoordinationFailure, CoordinationLabels


def test_oracle_prefers_valid_candidate_over_more_progressing_failure() -> None:
    failed = CoordinationLabels(
        candidate_id="failed",
        coordination_valid=False,
        task_success=False,
        failure_modes=(CoordinationFailure.SYNCHRONIZATION,),
        synchronized=False,
        progress_delta=0.8,
    )
    valid = CoordinationLabels(
        candidate_id="valid",
        coordination_valid=True,
        task_success=False,
        progress_delta=0.1,
    )

    assert select_oracle_candidate((failed, valid)) == "valid"


def test_oracle_uses_progress_and_stable_pool_order_for_ties() -> None:
    low = CoordinationLabels(
        candidate_id="low",
        coordination_valid=True,
        task_success=False,
        progress_delta=0.1,
    )
    high = CoordinationLabels(
        candidate_id="high",
        coordination_valid=True,
        task_success=False,
        progress_delta=0.2,
    )
    tied = CoordinationLabels(
        candidate_id="tied",
        coordination_valid=True,
        task_success=False,
        progress_delta=0.2,
    )

    assert select_oracle_candidate((low, high, tied)) == "high"
