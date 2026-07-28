from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cowam.learned.runtime import (
    LearnedCandidateScore,
    LearnedCoWAMEnsemble,
    SafeLearnedSelector,
    SafeLearnedSelectorConfig,
)
from cowam.schemas import JointActionCandidate


def _candidate(candidate_id: str, value: float = 0.0) -> JointActionCandidate:
    return JointActionCandidate.from_sequence(candidate_id, [[value] * 14] * 4)


def _score(
    candidate_id: str,
    *,
    risk: float,
    progress: float,
    uncertainty: float = 0.05,
) -> LearnedCandidateScore:
    probabilities = (risk, risk, risk, risk, risk, risk, risk, progress)
    return LearnedCandidateScore(
        candidate_id=candidate_id,
        event_probabilities=probabilities,
        expected_progress=progress,
        task_success_probability=progress,
        epistemic_uncertainty=uncertainty,
        aleatoric_uncertainty=uncertainty,
        uncertainty=uncertainty,
        per_seed_probabilities=(probabilities,),
    )


def test_safe_selector_intervenes_when_top1_is_inadmissible() -> None:
    candidates = (_candidate("top1"), _candidate("safe", 0.1))
    scores = {
        "top1": _score("top1", risk=0.9, progress=0.9),
        "safe": _score("safe", risk=0.1, progress=0.8),
    }
    decision = SafeLearnedSelector().select(candidates, scores, current_state=[0.0] * 14)
    assert decision.selected_candidate_id == "safe"
    assert decision.fallback_used is False


def test_safe_selector_preserves_top1_below_intervention_margin() -> None:
    candidates = (_candidate("top1"), _candidate("alternative", 0.1))
    scores = {
        "top1": _score("top1", risk=0.1, progress=0.50),
        "alternative": _score("alternative", risk=0.1, progress=0.52),
    }
    selector = SafeLearnedSelector(
        SafeLearnedSelectorConfig(minimum_intervention_margin=0.05)
    )
    decision = selector.select(candidates, scores, current_state=[0.0] * 14)
    assert decision.selected_candidate_id == "top1"
    assert decision.reason == "preserve_admissible_top1_below_intervention_margin"


def test_safe_selector_waits_and_reobserves_when_all_candidates_are_rejected() -> None:
    candidates = (_candidate("risky"), _candidate("uncertain", 0.1))
    scores = {
        "risky": _score("risky", risk=0.9, progress=0.9),
        "uncertain": _score("uncertain", risk=0.1, progress=0.9, uncertainty=0.9),
    }
    decision = SafeLearnedSelector().select(candidates, scores, current_state=[0.2] * 14)
    assert decision.selected_candidate_id is None
    assert decision.fallback_used is True
    assert decision.fallback_actions == (tuple([0.2] * 14),)


class _FixedVerifier:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        return self.logits


def test_score_variant_runs_current_only_without_future_rollout() -> None:
    candidates = (_candidate("top1"), _candidate("alternative", 0.1))
    ensemble = object.__new__(LearnedCoWAMEnsemble)
    ensemble.device = torch.device("cpu")
    logits_a = torch.zeros((2, 8), dtype=torch.float32)
    logits_b = torch.zeros((2, 8), dtype=torch.float32)
    logits_a[1, 7] = 2.0
    logits_b[1, 7] = 1.0
    ensemble.seed_models = [
        {
            "seed": 1,
            "current_verifier": _FixedVerifier(logits_a),
            "variant_temperatures": {"current_only": torch.ones(8)},
        },
        {
            "seed": 2,
            "current_verifier": _FixedVerifier(logits_b),
            "variant_temperatures": {"current_only": torch.ones(8)},
        },
    ]
    ensemble._inputs = lambda observation, items, task: {
        "observation_state": torch.zeros((2, 14)),
        "visual_features": torch.zeros((2, 4, 3)),
        "task_index": torch.zeros(2, dtype=torch.long),
        "actions": torch.zeros((2, 4, 14)),
        "action_mask": torch.ones((2, 4), dtype=torch.bool),
    }

    scores, diagnostics = ensemble.score_variant(
        SimpleNamespace(),
        candidates,
        task="pick_dual_bottles",
        verifier="current_only",
    )

    assert scores["alternative"].task_success_probability > scores[
        "top1"
    ].task_success_probability
    assert scores["alternative"].epistemic_uncertainty > 0.0
    assert scores["alternative"].aleatoric_uncertainty == 0.0
    assert diagnostics["verifier_variant"] == "current_only"
    assert diagnostics["future_rollout_used"] is False


def test_score_variant_rejects_unknown_verifier() -> None:
    ensemble = object.__new__(LearnedCoWAMEnsemble)
    with pytest.raises(ValueError, match="Unsupported online verifier"):
        ensemble.score_variant(
            SimpleNamespace(),
            (_candidate("a"), _candidate("b")),
            task="pick_dual_bottles",
            verifier="unknown",
        )


def test_task_agnostic_checkpoint_maps_unseen_registered_task_to_zero() -> None:
    ensemble = object.__new__(LearnedCoWAMEnsemble)
    ensemble.config = SimpleNamespace(task_count=1)
    assert ensemble._task_index("hanging_mug") == 0


def test_legacy_checkpoint_keeps_named_task_mapping() -> None:
    ensemble = object.__new__(LearnedCoWAMEnsemble)
    ensemble.config = SimpleNamespace(task_count=3)
    assert ensemble._task_index("pick_dual_bottles") == 2
    with pytest.raises(ValueError, match="no task index"):
        ensemble._task_index("hanging_mug")
