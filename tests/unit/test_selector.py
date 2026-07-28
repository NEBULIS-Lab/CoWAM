from cowam.schemas import CoordinationScores, JointActionCandidate
from cowam.selectors import RiskAwareSelector


def _candidate(candidate_id: str, policy_score: float) -> JointActionCandidate:
    return JointActionCandidate.from_sequence(
        candidate_id,
        [[0.0] * 14],
        policy_score=policy_score,
    )


def _score(candidate_id: str, *, collision: float, progress: float) -> CoordinationScores:
    return CoordinationScores(
        candidate_id=candidate_id,
        collision=collision,
        synchronization=0.05,
        object_consistency=0.05,
        role_compatibility=0.05,
        irrecoverable=0.05,
        no_progress=1.0 - progress,
        expected_progress=progress,
    )


def test_selector_rejects_high_policy_score_when_future_is_unsafe() -> None:
    candidates = [_candidate("unsafe", 10.0), _candidate("safe", 0.0)]
    scores = {
        "unsafe": _score("unsafe", collision=0.9, progress=0.9),
        "safe": _score("safe", collision=0.1, progress=0.7),
    }

    result = RiskAwareSelector().select(candidates, scores)

    assert result.selected_candidate_id == "safe"
    assert result.admissible_candidates == ("safe",)
    assert not result.fallback_used


def test_selector_uses_least_risk_fallback_when_all_candidates_fail_threshold() -> None:
    candidates = [_candidate("higher-risk", 0.0), _candidate("lower-risk", 0.0)]
    scores = {
        "higher-risk": _score("higher-risk", collision=0.9, progress=0.9),
        "lower-risk": _score("lower-risk", collision=0.6, progress=0.5),
    }

    result = RiskAwareSelector().select(candidates, scores)

    assert result.selected_candidate_id == "lower-risk"
    assert result.fallback_used
