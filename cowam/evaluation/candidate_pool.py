"""Reusable Oracle evaluation for a fixed natural joint-action pool."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..coordination import OracleCoordinationLabeler, PilotCoordinationSpec
from ..predictors import OraclePredictor
from ..schemas import CoordinationLabels, JointActionCandidate, Observation, PredictedFuture
from .gates import CandidateOutcome
from .ivji import build_candidate_outcomes
from .oracle_selection import select_oracle_candidate
from .pilot_scan import build_recombination_grid


@dataclass(frozen=True, slots=True)
class CandidatePoolEvaluation:
    """Complete natural-pool and recombination evidence for one decision state."""

    base_candidates: tuple[JointActionCandidate, ...]
    expanded_candidates: tuple[JointActionCandidate, ...]
    futures: tuple[PredictedFuture, ...]
    labels: tuple[CoordinationLabels, ...]
    natural_outcomes: tuple[CandidateOutcome, ...]
    recombined_outcomes: tuple[CandidateOutcome, ...]
    expanded_outcomes: tuple[CandidateOutcome, ...]
    baseline_candidate_id: str
    oracle_candidate_id: str


def evaluate_candidate_pool(
    *,
    task: str,
    observation: Observation,
    environment: Any,
    spec: PilotCoordinationSpec,
    base_candidates: Sequence[JointActionCandidate],
    baseline_candidate_id: str | None = None,
) -> CandidatePoolEvaluation:
    """Branch one state over a natural pool plus its strict K-by-K evidence grid."""
    natural = tuple(base_candidates)
    if len(natural) < 2:
        raise ValueError("Candidate-pool evaluation requires at least two base candidates")
    if spec.task_name != task:
        raise ValueError(f"Coordination spec {spec.task_name!r} does not match task {task!r}")

    natural_ids = {candidate.candidate_id for candidate in natural}
    if len(natural_ids) != len(natural):
        raise ValueError("Base candidate IDs must be unique")
    baseline_id = baseline_candidate_id or natural[0].candidate_id
    if baseline_id not in natural_ids:
        raise ValueError("The baseline candidate must belong to the natural pool")

    expanded = build_recombination_grid(natural)
    labeler = OracleCoordinationLabeler(
        spec,
        initial_contacts=environment.get_contacts(),
        initial_object_states=environment.get_object_states(),
        initial_progress=environment.get_task_progress(),
        initial_agent_states=environment.get_agent_states(),
    )
    futures = OraclePredictor(environment).predict_batch(observation, expanded)
    labels = tuple(labeler.label(future) for future in futures)
    label_by_id = {label.candidate_id: label for label in labels}
    natural_labels = tuple(label_by_id[candidate.candidate_id] for candidate in natural)
    oracle_id = select_oracle_candidate(natural_labels)
    expanded_outcomes = build_candidate_outcomes(
        task=task,
        episode_id=observation.episode_id,
        candidates=expanded,
        labels=labels,
        baseline_candidate_id=baseline_id,
        oracle_candidate_id=oracle_id,
    )
    natural_outcomes = tuple(
        outcome for outcome in expanded_outcomes if outcome.candidate_id in natural_ids
    )
    recombined_outcomes = tuple(
        outcome for outcome in expanded_outcomes if outcome.candidate_id not in natural_ids
    )
    return CandidatePoolEvaluation(
        base_candidates=natural,
        expanded_candidates=expanded,
        futures=futures,
        labels=labels,
        natural_outcomes=natural_outcomes,
        recombined_outcomes=recombined_outcomes,
        expanded_outcomes=expanded_outcomes,
        baseline_candidate_id=baseline_id,
        oracle_candidate_id=oracle_id,
    )
