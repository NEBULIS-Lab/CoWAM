from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cowam.learned.opportunity_selector import (
    OpportunityConstrainedSelector,
    OpportunityConstraintConfig,
    bounds_from_learned_scores,
    cross_modal_scores,
    select_guided_expansion,
    temporal_action_future_alignment_scores,
)


@dataclass(frozen=True)
class _Score:
    per_seed_probabilities: tuple[tuple[float, ...], ...]
    expected_progress: float
    aleatoric_uncertainty: float


def _score(
    *,
    risk: tuple[float, float] = (0.2, 0.2),
    success: tuple[float, float] = (0.8, 0.6),
    expected_progress: float = 0.6,
    aleatoric: float = 0.2,
) -> _Score:
    return _Score(
        per_seed_probabilities=tuple(
            (risk[index], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, success[index])
            for index in range(2)
        ),
        expected_progress=expected_progress,
        aleatoric_uncertainty=aleatoric,
    )


def test_cross_modal_consensus_prefers_pool_consistent_candidate() -> None:
    rgb = np.asarray([[[[0.0]]], [[[0.1]]], [[[5.0]]]])
    depth = np.asarray([[[[0.0]]], [[[0.1]]], [[[4.0]]]])
    proprios = np.zeros((3, 1, 16), dtype=np.float64)
    actions = np.zeros((3, 1, 14), dtype=np.float64)
    scores, components = cross_modal_scores(
        rgb_features=rgb,
        depth_features=depth,
        predicted_proprios=proprios,
        future_mask=np.ones((3, 1), dtype=bool),
        relative_actions=actions,
        action_mask=np.ones((3, 1), dtype=bool),
        modalities=("rgb", "depth"),
    )
    assert int(np.argmax(scores)) in {0, 1}
    assert int(np.argmin(components["rgb"])) == 2


def test_temporal_alignment_prefers_matched_motion() -> None:
    actions = np.zeros((2, 8, 14), dtype=np.float64)
    actions[:, :, 0] = np.asarray(
        [0.5, 0.5, 1.0, 1.0, 1.5, 1.5, 2.0, 2.0]
    )
    aligned = np.asarray([1.0, 2.0, 3.0, 4.0])
    reversed_motion = aligned[::-1]

    def trajectory(motion: np.ndarray, dimension: int) -> np.ndarray:
        values = np.zeros((5, dimension), dtype=np.float64)
        values[1:, 0] = np.cumsum(motion)
        return values

    proprios = np.stack(
        (trajectory(aligned, 16), trajectory(reversed_motion, 16))
    )
    rgb = np.stack((trajectory(aligned, 3), trajectory(reversed_motion, 3)))[
        :, :, None, :
    ]
    scores = temporal_action_future_alignment_scores(
        relative_actions=actions,
        action_mask=np.ones((2, 8), dtype=bool),
        predicted_proprios=proprios,
        rgb_features=rgb,
        depth_features=rgb.copy(),
        future_mask=np.ones((2, 5), dtype=bool),
    )
    assert scores[0] > scores[1]


def test_runtime_bounds_recover_v03_contract() -> None:
    config = OpportunityConstraintConfig()
    score = _score()
    bounds = bounds_from_learned_scores(("a",), {"a": score}, config)
    assert np.isclose(bounds.risk_ucb[0], 0.3)
    assert np.isfinite(bounds.utility_lcb[0])


def test_selector_intervenes_only_above_all_frozen_gates() -> None:
    config = OpportunityConstraintConfig(
        intervention_margin=1.0,
        min_intervention_utility_lcb=0.5,
    )
    selector = OpportunityConstrainedSelector(config)
    selected, audit = selector.select(
        ("baseline", "alternative"),
        {
            "baseline": _score(success=(0.2, 0.2), expected_progress=0.2),
            "alternative": _score(success=(0.9, 0.9), expected_progress=0.9),
        },
        {"baseline": -1.0, "alternative": 1.0},
    )
    assert selected == "alternative"
    assert audit["intervention"] is True
    assert audit["reason"] == "oc_cowam:select_admissible_cross_modal_opportunity"


def test_selector_preserves_baseline_below_absolute_utility_gate() -> None:
    config = OpportunityConstraintConfig(
        intervention_margin=1.0,
        min_intervention_utility_lcb=0.75,
    )
    selector = OpportunityConstrainedSelector(config)
    selected, audit = selector.select(
        ("baseline", "alternative"),
        {
            "baseline": _score(success=(0.1, 0.1), expected_progress=0.1),
            "alternative": _score(success=(0.6, 0.6), expected_progress=0.6),
        },
        {"baseline": -2.0, "alternative": 2.0},
    )
    assert selected == "baseline"
    assert audit["intervention"] is False
    assert audit["reason"] == "oc_cowam:preserve_below_absolute_opportunity_utility"


def test_guided_expansion_preserves_initial_intervention() -> None:
    config = OpportunityConstraintConfig(
        intervention_margin=1.0,
        min_intervention_utility_lcb=0.5,
    )
    ids = ("baseline", "initial", "guided")
    selected, audit = select_guided_expansion(
        ids,
        {
            "baseline": _score(success=(0.2, 0.2), expected_progress=0.2),
            "initial": _score(success=(0.9, 0.9), expected_progress=0.9),
            "guided": _score(success=(0.9, 0.9), expected_progress=0.9),
        },
        {"baseline": -1.0, "initial": 1.0},
        {"baseline": -1.0, "initial": 1.0, "guided": 3.0},
        config,
        initial_candidate_count=2,
        strict_extra_utility_floor=0.8,
        strict_extra_score_margin=1.0,
    )
    assert selected == "initial"
    assert audit["expansion_triggered"] is False
    assert audit["reason"].startswith("oc_cowam_guided:initial_pool:")


def test_guided_expansion_selects_only_strict_extra() -> None:
    config = OpportunityConstraintConfig(
        intervention_margin=1.0,
        min_intervention_utility_lcb=0.75,
    )
    ids = ("baseline", "initial", "guided")
    selected, audit = select_guided_expansion(
        ids,
        {
            "baseline": _score(success=(0.1, 0.1), expected_progress=0.1),
            "initial": _score(success=(0.6, 0.6), expected_progress=0.6),
            "guided": _score(success=(0.99, 0.99), expected_progress=0.99),
        },
        {"baseline": -2.0, "initial": 0.0},
        {"baseline": -2.0, "initial": 0.0, "guided": 2.0},
        config,
        initial_candidate_count=2,
        strict_extra_utility_floor=0.9,
        strict_extra_score_margin=1.0,
    )
    assert selected == "guided"
    assert audit["expansion_triggered"] is True
    assert audit["extra_admissible_indices"] == [2]
    assert audit["reason"] == (
        "oc_cowam_guided:expanded_pool:select_strict_guided_opportunity"
    )


def test_guided_expansion_rejects_extra_below_strict_floor() -> None:
    config = OpportunityConstraintConfig(
        intervention_margin=1.0,
        min_intervention_utility_lcb=0.75,
    )
    ids = ("baseline", "initial", "guided")
    selected, audit = select_guided_expansion(
        ids,
        {
            "baseline": _score(success=(0.1, 0.1), expected_progress=0.1),
            "initial": _score(success=(0.6, 0.6), expected_progress=0.6),
            "guided": _score(success=(0.8, 0.8), expected_progress=0.8),
        },
        {"baseline": -2.0, "initial": 0.0},
        {"baseline": -2.0, "initial": 0.0, "guided": 2.0},
        config,
        initial_candidate_count=2,
        strict_extra_utility_floor=0.95,
        strict_extra_score_margin=1.0,
    )
    assert selected == "baseline"
    assert audit["extra_admissible_indices"] == []
    assert audit["reason"] == (
        "oc_cowam_guided:expanded_pool:preserve_no_strict_guided_opportunity"
    )
