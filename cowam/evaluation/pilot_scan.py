"""Candidate-grid construction and summaries for Pilot-3 scans."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from ..schemas import JointActionCandidate
from .gates import CandidateOutcome
from .ivji import recombine_candidate


def build_recombination_grid(
    base_candidates: Sequence[JointActionCandidate],
) -> tuple[JointActionCandidate, ...]:
    """Return K natural candidates followed by all K(K-1) cross-agent pairings."""
    if len(base_candidates) < 2:
        raise ValueError("Recombination requires at least two base candidates")
    candidate_ids = [candidate.candidate_id for candidate in base_candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Base candidate IDs must be unique")

    expanded = list(base_candidates)
    for left_index, left_source in enumerate(base_candidates):
        for right_index, right_source in enumerate(base_candidates):
            if left_index == right_index:
                continue
            expanded.append(
                recombine_candidate(
                    f"recombined-l{left_index}-r{right_index}",
                    {"left": left_source, "right": right_source},
                    metadata={
                        "pool_kind": "recombined_evidence",
                        "left_source_index": left_index,
                        "right_source_index": right_index,
                    },
                )
            )
    return tuple(expanded)


def summarize_outcomes(outcomes: Sequence[CandidateOutcome]) -> dict[str, Any]:
    """Produce audit-friendly counts without changing gate definitions."""
    failures = [outcome for outcome in outcomes if not outcome.jointly_valid]
    failure_modes = Counter(
        failure.value for outcome in failures for failure in outcome.failure_modes
    )
    return {
        "candidate_count": len(outcomes),
        "jointly_valid_count": sum(outcome.jointly_valid for outcome in outcomes),
        "task_success_count": sum(outcome.task_success for outcome in outcomes),
        "ivji_count": sum(outcome.is_ivji for outcome in outcomes),
        "ivji_rate": (
            sum(outcome.is_ivji for outcome in outcomes) / len(outcomes) if outcomes else 0.0
        ),
        "non_collision_failure_count": sum(
            outcome.is_non_collision_failure for outcome in failures
        ),
        "failure_mode_counts": dict(sorted(failure_modes.items())),
    }
