from __future__ import annotations

import numpy as np

from cowam.learned.protocol_selection import select_protocol_group


def _contract() -> dict[str, object]:
    return {
        "max_coordination_risk": 0.5,
        "max_uncertainty": 0.35,
        "max_subfailure_probability": 0.5,
        "minimum_intervention_margin": 0.05,
        "fallback_wait_steps": 1,
        "persisted_pool_policy_score": 0.0,
        "baseline_candidate_offset": 0,
        "utility_weights": {
            "collision": 2.0,
            "synchronization": 1.5,
            "object_consistency": 1.5,
            "role_compatibility": 1.0,
            "irrecoverable": 2.0,
            "no_progress": 1.0,
            "expected_progress": 1.0,
            "policy_score": 0.05,
            "uncertainty": 0.5,
        },
    }


def _probabilities() -> np.ndarray:
    values = np.full((3, 2, 8), 0.05, dtype=np.float64)
    values[:, :, 7] = 0.2
    return values


def test_protocol_selector_preserves_baseline_below_frozen_margin() -> None:
    probabilities = _probabilities()
    probabilities[:, 1, 7] = 0.21
    result = select_protocol_group(
        candidate_ids=("baseline", "alternative"),
        probability_tensor=probabilities,
        progress_tensor=np.zeros((3, 2)),
        aleatoric_tensor=np.zeros((3, 2)),
        selector_contract=_contract(),
    )

    assert result["selected_candidate_offset"] == 0
    assert result["baseline_preserved"] is True
    assert result["reason"] == "preserve_admissible_top1_below_intervention_margin"


def test_protocol_selector_intervenes_only_for_admissible_clear_gain() -> None:
    probabilities = _probabilities()
    probabilities[:, 1, 1:7] = 0.0
    probabilities[:, 1, 7] = 0.95
    result = select_protocol_group(
        candidate_ids=("baseline", "alternative"),
        probability_tensor=probabilities,
        progress_tensor=np.asarray([[0.0, 4.0]] * 3),
        aleatoric_tensor=np.zeros((3, 2)),
        selector_contract=_contract(),
    )

    assert result["selected_candidate_offset"] == 1
    assert result["baseline_preserved"] is False
    assert result["fallback_used"] is False


def test_protocol_selector_maps_wait_fallback_to_baseline_for_offline_audit() -> None:
    probabilities = np.full((3, 2, 8), 0.9, dtype=np.float64)
    result = select_protocol_group(
        candidate_ids=("baseline", "alternative"),
        probability_tensor=probabilities,
        progress_tensor=np.zeros((3, 2)),
        aleatoric_tensor=np.ones((3, 2)),
        selector_contract=_contract(),
    )

    assert result["selected_candidate_offset"] is None
    assert result["evaluation_candidate_offset"] == 0
    assert result["fallback_used"] is True
    assert result["reason"] == "wait_and_reobserve_no_admissible_candidate"
