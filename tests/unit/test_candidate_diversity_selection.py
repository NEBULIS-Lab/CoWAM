import numpy as np
import pytest

from cowam.proposers import propose_candidate_pool, select_diverse_candidates
from cowam.schemas import JointActionCandidate, Observation


def _candidate(candidate_id: str, arm_value: float, *, left_open_step=None):
    actions = np.zeros((4, 14), dtype=np.float32)
    actions[:, :6] = arm_value
    actions[:, 7:13] = arm_value
    if left_open_step is not None:
        actions[left_open_step:, 6] = 1.0
    return JointActionCandidate.from_sequence(candidate_id, actions)


def _observation() -> Observation:
    return Observation(
        episode_id="test",
        step=0,
        instruction="test",
        state=(0.0,) * 14,
    )


class _FixedProposer:
    def __init__(self, candidates):
        self.candidates = tuple(candidates)
        self.requested_counts = []

    def propose(self, observation, count):
        assert observation == _observation()
        self.requested_counts.append(count)
        return self.candidates[:count]


def test_diverse_selection_keeps_baseline_and_is_event_aware() -> None:
    candidates = (
        _candidate("zero", 0.0),
        _candidate("medoid", 0.01),
        _candidate("far-arm", 0.02),
        _candidate("event", 0.011, left_open_step=2),
    )

    proposal = select_diverse_candidates(
        candidates,
        count=2,
        initial_state=(0.0,) * 14,
    )

    assert proposal.selected_indices == (0, 3)
    assert [item.candidate_id for item in proposal.selected_candidates] == [
        "zero",
        "event",
    ]
    assert proposal.manifest()["oracle_free"] is True
    assert proposal.manifest()["policy_baseline_retained"] is True
    assert proposal.selection_trace[0]["criterion"] == "policy_baseline_anchor"
    assert proposal.selection_trace[1]["criterion"] == "maximin"


def test_pool_proposal_draws_larger_pool_and_preserves_prefix() -> None:
    candidates = tuple(_candidate(str(index), index / 100.0) for index in range(4))
    proposer = _FixedProposer(candidates)

    proposal = propose_candidate_pool(
        proposer,
        _observation(),
        count=2,
        draw_count=4,
        strategy="prefix",
    )

    assert proposer.requested_counts == [4]
    assert proposal.draw_candidates == candidates
    assert proposal.selected_candidates == candidates[:2]
    assert proposal.selected_indices == (0, 1)


def test_pool_proposal_validates_protocol() -> None:
    proposer = _FixedProposer((_candidate("0", 0.0), _candidate("1", 0.1)))
    with pytest.raises(ValueError, match="draw_count"):
        propose_candidate_pool(proposer, _observation(), count=3, draw_count=2)
    with pytest.raises(ValueError, match="Unknown"):
        propose_candidate_pool(proposer, _observation(), count=2, strategy="oracle")
