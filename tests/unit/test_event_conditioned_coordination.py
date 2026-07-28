from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cowam.event_conditioned_coordination import (
    EventContractConfig,
    audit_event_contract,
    select_event_conditioned_candidate,
)


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str


@dataclass(frozen=True)
class _Source:
    execution_candidate: _Candidate
    absolute_ee_actions: np.ndarray


@dataclass(frozen=True)
class _Score:
    event_probabilities: tuple[float, ...]
    expected_progress: float


def _trajectory(candidate_id: str, *, left_z: float = 0.0, right_z: float = 0.0):
    actions = np.zeros((8, 16), dtype=np.float64)
    actions[:, 0] = -0.15
    actions[:, 8] = 0.15
    actions[:, 2] = np.linspace(0.8, 0.8 + left_z, len(actions))
    actions[:, 10] = np.linspace(0.8, 0.8 + right_z, len(actions))
    return _Source(_Candidate(candidate_id), actions)


def test_lift_contract_rejects_asymmetric_motion() -> None:
    audit = audit_event_contract(
        candidate_id="stress",
        task_name="lift_pot",
        absolute_ee_actions=_trajectory(
            "stress",
            left_z=0.12,
            right_z=-0.02,
        ).absolute_ee_actions,
        initial_object_states={},
        config=EventContractConfig(),
    )
    assert not audit.admissible
    assert "shared_object_synchronization" in audit.violations


def test_selector_preserves_an_admissible_baseline() -> None:
    sources = (_trajectory("baseline"), _trajectory("alternative"))
    selected, audit = select_event_conditioned_candidate(
        task_name="lift_pot",
        sources=sources,
        scores={
            "baseline": _Score((0.5,), 0.1),
            "alternative": _Score((0.1,), 0.9),
        },
        baseline_candidate_id="baseline",
        initial_object_states={},
        config=EventContractConfig(),
    )
    assert selected == "baseline"
    assert audit["reason"] == "preserve_event_admissible_baseline"


def test_selector_reranks_after_contract_violation() -> None:
    sources = (
        _trajectory("stress", left_z=0.12, right_z=-0.02),
        _trajectory("safe-high-risk"),
        _trajectory("safe-low-risk"),
    )
    selected, audit = select_event_conditioned_candidate(
        task_name="lift_pot",
        sources=sources,
        scores={
            "stress": _Score((0.01,), 0.9),
            "safe-high-risk": _Score((0.4,), 0.8),
            "safe-low-risk": _Score((0.2,), 0.2),
        },
        baseline_candidate_id="stress",
        initial_object_states={},
        config=EventContractConfig(),
    )
    assert selected == "safe-low-risk"
    assert audit["reason"] == "lowest_learned_risk_among_event_admissible"
