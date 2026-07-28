from cowam.evaluation import CandidateOutcome, GateThresholds, evaluate_gates
from cowam.schemas import CoordinationFailure


def _episode(task: str, episode: str, baseline_success: bool, oracle_success: bool):
    return [
        CandidateOutcome(
            task=task,
            episode_id=episode,
            candidate_id="top1",
            individual_validity={"left": True, "right": True},
            jointly_valid=baseline_success,
            task_success=baseline_success,
            failure_modes=() if baseline_success else (CoordinationFailure.SYNCHRONIZATION,),
            baseline_selected=True,
            oracle_selected=baseline_success,
        ),
        CandidateOutcome(
            task=task,
            episode_id=episode,
            candidate_id="alternative",
            individual_validity={"left": True, "right": True},
            jointly_valid=oracle_success,
            task_success=oracle_success,
            failure_modes=() if oracle_success else (CoordinationFailure.OBJECT_CONSISTENCY,),
            oracle_selected=oracle_success and not baseline_success,
        ),
    ]


def test_gate_report_computes_coverage_ivji_and_oracle_gain() -> None:
    outcomes = []
    for task in ("handover_block", "lift_pot"):
        outcomes.extend(_episode(task, "0", baseline_success=False, oracle_success=True))
        outcomes.extend(_episode(task, "1", baseline_success=True, oracle_success=True))

    report = evaluate_gates(
        outcomes,
        GateThresholds(
            coverage_at_k_min=1.0,
            ivji_rate_min=0.20,
            oracle_gain_min_percentage_points=50.0,
            min_tasks_meeting_oracle_gain=2,
            non_collision_failure_fraction_min=1.0,
        ),
    )

    assert report.coverage_at_k == 1.0
    assert report.ivji_candidate_rate == 0.25
    assert report.oracle_gain_percentage_points_by_task == {
        "handover_block": 50.0,
        "lift_pot": 50.0,
    }
    assert report.go
