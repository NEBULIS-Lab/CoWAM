"""Opportunity-constrained selection over paired X-WAM action/future candidates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class OpportunityConstraintConfig:
    """Frozen risk, utility, and intervention constraints."""

    max_risk_ucb: float = 0.5
    risk_std_weight: float = 1.0
    aleatoric_weight: float = 0.5
    utility_std_weight: float = 1.0
    progress_weight: float = 0.1
    utility_drop_tolerance: float = 0.05
    intervention_margin: float = 1.4624670704225702
    min_intervention_utility_lcb: float = 0.54323255920305
    modalities: tuple[str, ...] = (
        "rgb",
        "depth",
        "smoothness",
        "temporal_alignment",
    )

    def __post_init__(self) -> None:
        numeric = np.asarray(
            (
                self.max_risk_ucb,
                self.risk_std_weight,
                self.aleatoric_weight,
                self.utility_std_weight,
                self.progress_weight,
                self.utility_drop_tolerance,
                self.intervention_margin,
                self.min_intervention_utility_lcb,
            ),
            dtype=np.float64,
        )
        if not np.isfinite(numeric).all():
            raise ValueError("Opportunity constraints must be finite")
        if not 0.0 < self.max_risk_ucb <= 1.0:
            raise ValueError("max_risk_ucb must be in (0, 1]")
        if min(numeric[1:]) < 0.0:
            raise ValueError("Opportunity weights, tolerances, and gates must be non-negative")
        allowed = {"rgb", "depth", "smoothness", "temporal_alignment"}
        if not self.modalities or len(self.modalities) != len(set(self.modalities)):
            raise ValueError("Opportunity modalities must be unique and non-empty")
        if unknown := set(self.modalities) - allowed:
            raise ValueError(f"Unknown opportunity modalities: {sorted(unknown)}")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> OpportunityConstraintConfig:
        values = dict(payload)
        values["modalities"] = tuple(str(value) for value in values["modalities"])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class CandidateBounds:
    """Per-candidate risk upper bound and task-utility lower bound."""

    risk_ucb: np.ndarray
    utility_lcb: np.ndarray

    def __post_init__(self) -> None:
        risk = np.asarray(self.risk_ucb)
        utility = np.asarray(self.utility_lcb)
        if risk.ndim != 1 or utility.shape != risk.shape or risk.size == 0:
            raise ValueError("Candidate bounds must be aligned non-empty vectors")
        if not np.isfinite(risk).all() or not np.isfinite(utility).all():
            raise ValueError("Candidate bounds must be finite")


@dataclass(frozen=True, slots=True)
class OpportunitySelectionDecision:
    selected_index: int
    baseline_index: int
    intervention: bool
    reason: str
    score_margin: float
    admissible_indices: tuple[int, ...]


def _validate_mask(mask: np.ndarray, candidate_count: int, horizon: int) -> np.ndarray:
    values = np.asarray(mask, dtype=bool)
    if values.shape != (candidate_count, horizon):
        raise ValueError(f"Expected mask {(candidate_count, horizon)}, got {values.shape}")
    if not values.any(axis=1).all():
        raise ValueError("Every candidate must contain at least one valid step")
    return values


def masked_consensus_scores(features: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Score candidates by masked distance to the within-pool future mean."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim < 3 or not np.isfinite(values).all():
        raise ValueError("Features need finite candidate, time, and feature axes")
    candidate_count, horizon = values.shape[:2]
    valid = _validate_mask(mask, candidate_count, horizon)
    flattened = values.reshape(candidate_count, horizon, -1)
    weights = valid[..., None].astype(np.float64)
    support = weights.sum(axis=0)
    consensus = np.divide(
        (flattened * weights).sum(axis=0),
        support,
        out=np.zeros_like(flattened[0]),
        where=support > 0,
    )
    squared_error = (flattened - consensus[None, ...]) ** 2
    denominator = valid.sum(axis=1) * flattened.shape[-1]
    return -(squared_error * weights).sum(axis=(1, 2)) / denominator


def temporal_smoothness_scores(proprios: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Score generated proprio trajectories by valid-step difference variance."""
    values = np.asarray(proprios, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("Proprios must be a finite candidate/time/feature tensor")
    candidate_count, horizon = values.shape[:2]
    valid = _validate_mask(mask, candidate_count, horizon)
    if horizon < 2:
        return np.zeros(candidate_count, dtype=np.float64)
    differences = np.diff(values, axis=1)
    pair_valid = valid[:, 1:] & valid[:, :-1]
    scores = np.zeros(candidate_count, dtype=np.float64)
    for index in range(candidate_count):
        candidate_differences = differences[index, pair_valid[index]]
        if candidate_differences.size:
            scores[index] = -float(candidate_differences.var())
    return scores


def _temporal_correlation(first: np.ndarray, second: np.ndarray) -> float:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.ndim != 1 or right.shape != left.shape or left.size == 0:
        raise ValueError("Temporal profiles must be aligned non-empty vectors")
    left = left - left.mean()
    right = right - right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 0.0 if denominator <= 1e-12 else float(np.dot(left, right) / denominator)


def temporal_action_future_alignment_scores(
    *,
    relative_actions: np.ndarray,
    action_mask: np.ndarray,
    predicted_proprios: np.ndarray,
    rgb_features: np.ndarray,
    depth_features: np.ndarray,
    future_mask: np.ndarray,
) -> np.ndarray:
    """Score temporal agreement between actions and multimodal future motion."""
    actions = np.asarray(relative_actions, dtype=np.float64)
    proprios = np.asarray(predicted_proprios, dtype=np.float64)
    rgb = np.asarray(rgb_features, dtype=np.float64)
    depth = np.asarray(depth_features, dtype=np.float64)
    if actions.ndim != 3 or proprios.ndim != 3:
        raise ValueError("Actions and proprios require candidate/time/feature axes")
    if rgb.ndim < 4 or depth.shape != rgb.shape:
        raise ValueError("RGB and depth features must be aligned future tensors")
    candidate_count = actions.shape[0]
    if (
        proprios.shape[0] != candidate_count
        or rgb.shape[0] != candidate_count
        or actions.shape[-1] != 14
        or proprios.shape[-1] != 16
    ):
        raise ValueError("Action/future candidate axes or dimensions drifted")
    action_valid = _validate_mask(action_mask, candidate_count, actions.shape[1])
    future_valid = _validate_mask(future_mask, candidate_count, proprios.shape[1])
    if rgb.shape[1] != proprios.shape[1]:
        raise ValueError("Visual and proprio future horizons must align")
    if not all(np.isfinite(value).all() for value in (actions, proprios, rgb, depth)):
        raise ValueError("Action/future alignment inputs must be finite")

    scores = np.zeros(candidate_count, dtype=np.float64)
    for index in range(candidate_count):
        valid_actions = actions[index, action_valid[index]]
        valid_proprios = proprios[index, future_valid[index]]
        valid_rgb = rgb[index, future_valid[index]]
        valid_depth = depth[index, future_valid[index]]
        interval_count = len(valid_proprios) - 1
        if interval_count <= 0:
            continue
        action_step_motion = np.linalg.norm(valid_actions, axis=-1)
        action_motion = np.asarray(
            [float(chunk.sum()) for chunk in np.array_split(action_step_motion, interval_count)],
            dtype=np.float64,
        )
        proprio_motion = np.linalg.norm(np.diff(valid_proprios, axis=0), axis=-1)
        rgb_motion = np.linalg.norm(np.diff(valid_rgb, axis=0), axis=-1).reshape(
            interval_count, -1
        ).mean(axis=1)
        depth_motion = np.linalg.norm(np.diff(valid_depth, axis=0), axis=-1).reshape(
            interval_count, -1
        ).mean(axis=1)
        scores[index] = np.mean(
            (
                _temporal_correlation(action_motion, proprio_motion),
                _temporal_correlation(proprio_motion, rgb_motion),
                _temporal_correlation(proprio_motion, depth_motion),
                _temporal_correlation(action_motion, rgb_motion),
                _temporal_correlation(action_motion, depth_motion),
            )
        )
    return scores


def standardize_within_group(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Scores must be a finite non-empty vector")
    scale = float(values.std())
    return np.zeros_like(values) if scale <= 1e-12 else (values - values.mean()) / scale


def cross_modal_scores(
    *,
    rgb_features: np.ndarray,
    depth_features: np.ndarray,
    predicted_proprios: np.ndarray,
    future_mask: np.ndarray,
    relative_actions: np.ndarray,
    action_mask: np.ndarray,
    modalities: tuple[str, ...],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    available = {
        "rgb": masked_consensus_scores(rgb_features, future_mask),
        "depth": masked_consensus_scores(depth_features, future_mask),
        "smoothness": temporal_smoothness_scores(predicted_proprios, future_mask),
        "temporal_alignment": temporal_action_future_alignment_scores(
            relative_actions=relative_actions,
            action_mask=action_mask,
            predicted_proprios=predicted_proprios,
            rgb_features=rgb_features,
            depth_features=depth_features,
            future_mask=future_mask,
        ),
    }
    if not modalities or len(modalities) != len(set(modalities)):
        raise ValueError("Modalities must be unique and non-empty")
    if unknown := set(modalities) - set(available):
        raise ValueError(f"Unknown modalities: {sorted(unknown)}")
    standardized = {
        name: standardize_within_group(values) for name, values in available.items()
    }
    return np.mean([standardized[name] for name in modalities], axis=0), standardized


def bounds_from_learned_scores(
    candidate_ids: Sequence[str],
    scores: Mapping[str, Any],
    config: OpportunityConstraintConfig,
) -> CandidateBounds:
    """Recover the v0.3 ensemble bounds from deployed score records."""
    if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Runtime candidate IDs must be unique and non-empty")
    if set(candidate_ids) != set(scores):
        raise ValueError("Runtime score identities do not match candidates")
    per_seed = [
        np.asarray(scores[candidate_id].per_seed_probabilities, dtype=np.float64)
        for candidate_id in candidate_ids
    ]
    seed_counts = {value.shape[0] for value in per_seed}
    event_counts = {value.shape[1] if value.ndim == 2 else -1 for value in per_seed}
    if len(seed_counts) != 1 or len(event_counts) != 1 or min(event_counts) < 8:
        raise ValueError("Runtime per-seed probability arrays are malformed")
    probability = np.stack(per_seed, axis=1)
    risk = probability[:, :, 0]
    success = probability[:, :, 7]
    expected_progress = np.asarray(
        [float(scores[candidate_id].expected_progress) for candidate_id in candidate_ids],
        dtype=np.float64,
    )
    mean_sigmoid_progress = np.clip(
        2.0 * expected_progress - success.mean(axis=0), 1e-6, 1.0 - 1e-6
    )
    aleatoric = np.asarray(
        [float(scores[candidate_id].aleatoric_uncertainty) for candidate_id in candidate_ids],
        dtype=np.float64,
    )
    risk_ucb = (
        risk.mean(axis=0)
        + config.risk_std_weight * risk.std(axis=0)
        + config.aleatoric_weight * aleatoric
    )
    utility_lcb = (
        success.mean(axis=0)
        - config.utility_std_weight * success.std(axis=0)
        + config.progress_weight * mean_sigmoid_progress
    )
    return CandidateBounds(risk_ucb=risk_ucb, utility_lcb=utility_lcb)


class OpportunityConstrainedSelector:
    """Select a verified alternative or preserve policy top-1."""

    def __init__(self, config: OpportunityConstraintConfig) -> None:
        self.config = config

    def select(
        self,
        candidate_ids: Sequence[str],
        learned_scores: Mapping[str, Any],
        cross_modal_score_by_candidate: Mapping[str, float],
        *,
        baseline_index: int = 0,
    ) -> tuple[str, dict[str, Any]]:
        ids = tuple(str(value) for value in candidate_ids)
        if set(ids) != set(cross_modal_score_by_candidate):
            raise ValueError("Cross-modal score identities do not match candidates")
        values = np.asarray(
            [float(cross_modal_score_by_candidate[candidate_id]) for candidate_id in ids],
            dtype=np.float64,
        )
        bounds = bounds_from_learned_scores(ids, learned_scores, self.config)
        decision = select_opportunity_candidate(
            values,
            bounds,
            self.config,
            baseline_index=baseline_index,
        )
        selected = decision.selected_index
        ranking = np.argsort(-values, kind="stable")
        audit = {
            "selected_candidate_id": ids[selected],
            "selected_index": decision.selected_index,
            "baseline_index": decision.baseline_index,
            "intervention": decision.intervention,
            "fallback_used": False,
            "reason": f"oc_cowam:{decision.reason}",
            "score_margin": decision.score_margin,
            "intervention_margin": self.config.intervention_margin,
            "min_intervention_utility_lcb": self.config.min_intervention_utility_lcb,
            "admissible_indices": list(decision.admissible_indices),
            "ranking": [ids[int(index)] for index in ranking],
            "candidate_scores": {
                candidate_id: float(values[index])
                for index, candidate_id in enumerate(ids)
            },
            "risk_ucb": {
                candidate_id: float(bounds.risk_ucb[index])
                for index, candidate_id in enumerate(ids)
            },
            "utility_lcb": {
                candidate_id: float(bounds.utility_lcb[index])
                for index, candidate_id in enumerate(ids)
            },
            "modalities": list(self.config.modalities),
        }
        return ids[selected], audit


def select_guided_expansion(
    candidate_ids: Sequence[str],
    learned_scores: Mapping[str, Any],
    initial_cross_modal_score_by_candidate: Mapping[str, float],
    expanded_cross_modal_score_by_candidate: Mapping[str, float],
    config: OpportunityConstraintConfig,
    *,
    initial_candidate_count: int,
    strict_extra_utility_floor: float,
    strict_extra_score_margin: float,
    baseline_index: int = 0,
) -> tuple[str, dict[str, Any]]:
    """Preserve exact initial-pool OC selection and strictly gate guided extras."""
    ids = tuple(str(value) for value in candidate_ids)
    if not 0 < initial_candidate_count < len(ids):
        raise ValueError("Guided expansion requires an initial candidate prefix")
    if not 0 <= baseline_index < initial_candidate_count:
        raise ValueError("Guided expansion baseline must belong to the initial pool")
    initial_ids = ids[:initial_candidate_count]
    if set(initial_ids) != set(initial_cross_modal_score_by_candidate):
        raise ValueError("Initial cross-modal scores do not match the initial prefix")
    if set(ids) != set(expanded_cross_modal_score_by_candidate):
        raise ValueError("Expanded cross-modal scores do not match candidates")
    if set(ids) != set(learned_scores):
        raise ValueError("Guided learned-score identities do not match candidates")
    strict_values = np.asarray(
        (strict_extra_utility_floor, strict_extra_score_margin),
        dtype=np.float64,
    )
    if not np.isfinite(strict_values).all() or min(strict_values) < 0.0:
        raise ValueError("Guided extra gates must be finite and non-negative")

    initial_values = np.asarray(
        [
            float(initial_cross_modal_score_by_candidate[candidate_id])
            for candidate_id in initial_ids
        ],
        dtype=np.float64,
    )
    expanded_values = np.asarray(
        [
            float(expanded_cross_modal_score_by_candidate[candidate_id])
            for candidate_id in ids
        ],
        dtype=np.float64,
    )
    bounds = bounds_from_learned_scores(ids, learned_scores, config)
    initial_bounds = CandidateBounds(
        risk_ucb=np.asarray(bounds.risk_ucb[:initial_candidate_count]),
        utility_lcb=np.asarray(bounds.utility_lcb[:initial_candidate_count]),
    )
    initial_decision = select_opportunity_candidate(
        initial_values,
        initial_bounds,
        config,
        baseline_index=baseline_index,
    )
    selected = initial_decision.selected_index
    expansion_triggered = False
    extra_admissible = np.asarray([], dtype=np.int64)
    reason = f"initial_pool:{initial_decision.reason}"
    trigger_reasons = {
        "preserve_no_admissible_alternative",
        "preserve_below_absolute_opportunity_utility",
    }
    if not initial_decision.intervention and initial_decision.reason in trigger_reasons:
        expansion_triggered = True
        extra_indices = np.arange(initial_candidate_count, len(ids))
        extra_mask = (
            (bounds.risk_ucb[extra_indices] <= config.max_risk_ucb)
            & (bounds.utility_lcb[extra_indices] >= strict_extra_utility_floor)
            & (
                bounds.utility_lcb[extra_indices]
                >= bounds.utility_lcb[baseline_index] - config.utility_drop_tolerance
            )
            & (
                expanded_values[extra_indices] - expanded_values[baseline_index]
                > strict_extra_score_margin
            )
        )
        extra_admissible = extra_indices[extra_mask]
        if extra_admissible.size:
            selected = int(
                extra_admissible[
                    np.argmax(expanded_values[extra_admissible])
                ]
            )
            reason = "expanded_pool:select_strict_guided_opportunity"
        else:
            selected = baseline_index
            reason = "expanded_pool:preserve_no_strict_guided_opportunity"

    ranking = np.argsort(-expanded_values, kind="stable")
    audit = {
        "selected_candidate_id": ids[selected],
        "selected_index": selected,
        "baseline_index": baseline_index,
        "intervention": selected != baseline_index,
        "fallback_used": False,
        "reason": f"oc_cowam_guided:{reason}",
        "expansion_triggered": expansion_triggered,
        "initial_decision": {
            "selected_candidate_id": initial_ids[initial_decision.selected_index],
            "selected_index": initial_decision.selected_index,
            "intervention": initial_decision.intervention,
            "reason": f"oc_cowam:{initial_decision.reason}",
            "score_margin": initial_decision.score_margin,
            "admissible_indices": list(initial_decision.admissible_indices),
        },
        "initial_candidate_count": initial_candidate_count,
        "strict_extra_utility_floor": strict_extra_utility_floor,
        "strict_extra_score_margin": strict_extra_score_margin,
        "extra_admissible_indices": [
            int(value) for value in extra_admissible
        ],
        "ranking": [ids[int(index)] for index in ranking],
        "candidate_scores": {
            candidate_id: float(expanded_values[index])
            for index, candidate_id in enumerate(ids)
        },
        "risk_ucb": {
            candidate_id: float(bounds.risk_ucb[index])
            for index, candidate_id in enumerate(ids)
        },
        "utility_lcb": {
            candidate_id: float(bounds.utility_lcb[index])
            for index, candidate_id in enumerate(ids)
        },
        "modalities": list(config.modalities),
    }
    return ids[selected], audit


def select_opportunity_candidate(
    scores: np.ndarray,
    bounds: CandidateBounds,
    config: OpportunityConstraintConfig,
    *,
    baseline_index: int = 0,
) -> OpportunitySelectionDecision:
    """Apply the frozen v0.3 gates to precomputed candidate evidence."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Candidate scores must be finite and non-empty")
    if len(bounds.risk_ucb) != len(values):
        raise ValueError("Candidate scores and bounds must align")
    if not 0 <= baseline_index < len(values):
        raise ValueError("Baseline index is out of range")
    admissible_mask = (bounds.risk_ucb <= config.max_risk_ucb) & (
        bounds.utility_lcb
        >= bounds.utility_lcb[baseline_index] - config.utility_drop_tolerance
    )
    admissible = np.flatnonzero(admissible_mask)
    alternatives = admissible[admissible != baseline_index]
    if alternatives.size == 0:
        selected = baseline_index
        margin = 0.0
        reason = "preserve_no_admissible_alternative"
    else:
        best = int(alternatives[np.argmax(values[alternatives])])
        margin = float(values[best] - values[baseline_index])
        if bounds.utility_lcb[best] < config.min_intervention_utility_lcb:
            selected = baseline_index
            reason = "preserve_below_absolute_opportunity_utility"
        elif margin <= config.intervention_margin:
            selected = baseline_index
            reason = "preserve_below_selective_margin"
        else:
            selected = best
            reason = "select_admissible_cross_modal_opportunity"
    return OpportunitySelectionDecision(
        selected_index=selected,
        baseline_index=baseline_index,
        intervention=selected != baseline_index,
        reason=reason,
        score_margin=margin,
        admissible_indices=tuple(int(value) for value in admissible),
    )
