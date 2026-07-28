"""Deterministic risk-aware selection over a fixed candidate pool."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..schemas import CoordinationScores, JointActionCandidate, SelectionResult


@dataclass(frozen=True, slots=True)
class RiskAwareSelectorConfig:
    collision_weight: float = 2.0
    synchronization_weight: float = 1.5
    object_consistency_weight: float = 1.5
    role_compatibility_weight: float = 1.0
    irrecoverable_weight: float = 2.0
    no_progress_weight: float = 1.0
    progress_weight: float = 1.0
    policy_weight: float = 0.05
    uncertainty_weight: float = 0.5
    max_failure_probability: float = 0.5

    def __post_init__(self) -> None:
        weights = (
            self.collision_weight,
            self.synchronization_weight,
            self.object_consistency_weight,
            self.role_compatibility_weight,
            self.irrecoverable_weight,
            self.no_progress_weight,
            self.progress_weight,
            self.policy_weight,
            self.uncertainty_weight,
        )
        if any(not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("Selector weights must be finite and non-negative")
        if not 0.0 <= self.max_failure_probability <= 1.0:
            raise ValueError("max_failure_probability must be in [0, 1]")


class RiskAwareSelector:
    def __init__(self, config: RiskAwareSelectorConfig | None = None) -> None:
        self.config = config or RiskAwareSelectorConfig()

    def _risk(self, score: CoordinationScores) -> float:
        cfg = self.config
        return (
            cfg.collision_weight * score.collision
            + cfg.synchronization_weight * score.synchronization
            + cfg.object_consistency_weight * score.object_consistency
            + cfg.role_compatibility_weight * score.role_compatibility
            + cfg.irrecoverable_weight * score.irrecoverable
            + cfg.no_progress_weight * score.no_progress
        )

    def _utility(self, candidate: JointActionCandidate, score: CoordinationScores) -> float:
        cfg = self.config
        return (
            cfg.progress_weight * score.expected_progress
            + cfg.policy_weight * candidate.policy_score
            - self._risk(score)
            - cfg.uncertainty_weight * score.uncertainty
        )

    def _is_admissible(self, score: CoordinationScores) -> bool:
        return max(score.failure_probabilities) <= self.config.max_failure_probability

    def select(
        self,
        candidates: Sequence[JointActionCandidate],
        scores: Mapping[str, CoordinationScores],
    ) -> SelectionResult:
        if not candidates:
            raise ValueError("Cannot select from an empty candidate pool")
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Candidate IDs must be unique")
        missing = set(candidate_ids) - set(scores)
        extra = set(scores) - set(candidate_ids)
        if missing or extra:
            raise ValueError(
                f"Candidate/score ID mismatch; missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        for candidate_id, score in scores.items():
            if score.candidate_id != candidate_id:
                raise ValueError(
                    f"Score key {candidate_id!r} does not match payload ID {score.candidate_id!r}"
                )

        utilities = {
            candidate.candidate_id: self._utility(candidate, scores[candidate.candidate_id])
            for candidate in candidates
        }
        indices = {candidate.candidate_id: index for index, candidate in enumerate(candidates)}
        admissible = [
            candidate.candidate_id
            for candidate in candidates
            if self._is_admissible(scores[candidate.candidate_id])
        ]

        if admissible:
            selected = max(admissible, key=lambda cid: (utilities[cid], -indices[cid]))
            fallback_used = False
            reason = "highest_utility_among_admissible"
        else:
            selected = min(
                candidate_ids,
                key=lambda cid: (
                    self._risk(scores[cid]),
                    -scores[cid].expected_progress,
                    indices[cid],
                ),
            )
            fallback_used = True
            reason = "least_risk_fallback_no_admissible_candidate"

        remaining = [candidate_id for candidate_id in candidate_ids if candidate_id != selected]
        remaining.sort(key=lambda cid: (-utilities[cid], indices[cid]))
        ranking = (selected, *remaining)
        return SelectionResult(
            selected_candidate_id=selected,
            ranking=ranking,
            utility_by_candidate=utilities,
            admissible_candidates=tuple(admissible),
            fallback_used=fallback_used,
            reason=reason,
        )
