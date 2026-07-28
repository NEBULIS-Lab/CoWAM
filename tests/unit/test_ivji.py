from __future__ import annotations

from cowam.evaluation import (
    build_candidate_outcomes,
    infer_partner_evidence,
    recombine_candidate,
)
from cowam.schemas import CoordinationFailure, CoordinationLabels, JointActionCandidate


def _candidate(candidate_id: str, left: float, right: float) -> JointActionCandidate:
    return JointActionCandidate.from_sequence(
        candidate_id,
        [[left] * 7 + [right] * 7, [left + 0.1] * 7 + [right + 0.1] * 7],
    )


def _valid(candidate_id: str) -> CoordinationLabels:
    return CoordinationLabels(
        candidate_id=candidate_id,
        coordination_valid=True,
        task_success=True,
    )


def _invalid(candidate_id: str) -> CoordinationLabels:
    return CoordinationLabels(
        candidate_id=candidate_id,
        coordination_valid=False,
        task_success=False,
        failure_modes=(CoordinationFailure.SYNCHRONIZATION,),
        synchronized=False,
    )


def test_recombined_failure_has_strict_partner_evidence() -> None:
    source_a = _candidate("source-a", 1.0, 10.0)
    source_b = _candidate("source-b", 2.0, 20.0)
    cross = recombine_candidate(
        "cross-a-b",
        {"left": source_a, "right": source_b},
    )
    candidates = (source_a, source_b, cross)
    labels = (_valid("source-a"), _valid("source-b"), _invalid("cross-a-b"))

    evidence = infer_partner_evidence(candidates, labels, require_task_success=True)

    assert cross.actions[0] == (1.0,) * 7 + (20.0,) * 7
    assert evidence["cross-a-b"].component_source_ids == {
        "left": "source-a",
        "right": "source-b",
    }
    assert evidence["cross-a-b"].individual_validity == {"left": True, "right": True}
    assert evidence["cross-a-b"].successful_partner_candidate_ids == {
        "left": ("source-a",),
        "right": ("source-b",),
    }


def test_candidate_outcome_marks_only_evidence_backed_ivji() -> None:
    source_a = _candidate("source-a", 1.0, 10.0)
    source_b = _candidate("source-b", 2.0, 20.0)
    cross = recombine_candidate("cross-a-b", {"left": source_a, "right": source_b})
    labels = (_valid("source-a"), _valid("source-b"), _invalid("cross-a-b"))

    outcomes = build_candidate_outcomes(
        task="handover_block",
        episode_id="seed-0",
        candidates=(source_a, source_b, cross),
        labels=labels,
        baseline_candidate_id="source-a",
        oracle_candidate_id="source-b",
        require_task_success_for_individual_validity=True,
    )

    outcome_by_id = {outcome.candidate_id: outcome for outcome in outcomes}
    assert outcome_by_id["cross-a-b"].is_ivji
    assert not outcome_by_id["source-a"].is_ivji
