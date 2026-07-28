"""Representation-matched future-consensus scoring for candidate pools."""

from __future__ import annotations

import numpy as np


def _validate_mask(mask: np.ndarray, candidate_count: int, horizon: int) -> np.ndarray:
    values = np.asarray(mask, dtype=bool)
    if values.shape != (candidate_count, horizon):
        raise ValueError(
            f"Expected future mask {(candidate_count, horizon)}, got {values.shape}"
        )
    if not values.any(axis=1).all():
        raise ValueError("Every candidate must contain at least one valid future step")
    return values


def _masked_consensus_scores(features: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim < 3:
        raise ValueError("Future features must have candidate, time, and feature axes")
    if not np.isfinite(values).all():
        raise ValueError("Future features must be finite")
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
    mse = (squared_error * weights).sum(axis=(1, 2)) / denominator
    scores = -mse
    if scores.shape != (candidate_count,) or not np.isfinite(scores).all():
        raise ValueError("Future-consensus scores must be finite and candidate-aligned")
    return scores


def structured_future_consensus_scores(
    futures: np.ndarray,
    future_mask: np.ndarray,
    future_mean: np.ndarray,
    future_std: np.ndarray,
) -> np.ndarray:
    """Score normalized structured futures by proximity to their pool consensus."""
    values = np.asarray(futures, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("Structured futures must have shape [candidate, time, feature]")
    mean = np.asarray(future_mean, dtype=np.float64)
    std = np.asarray(future_std, dtype=np.float64)
    if mean.shape != (values.shape[-1],) or std.shape != (values.shape[-1],):
        raise ValueError("Structured normalization must match the future feature width")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Structured normalization must be finite with positive std")
    normalized = (values - mean[None, None, :]) / std[None, None, :]
    return _masked_consensus_scores(normalized, future_mask)


def predicted_structured_future_consensus_scores(
    predicted_futures: np.ndarray,
    action_mask: np.ndarray,
) -> np.ndarray:
    """Average per-model consensus scores over normalized predicted futures."""
    values = np.asarray(predicted_futures, dtype=np.float64)
    if values.ndim != 4:
        raise ValueError(
            "Predicted structured futures must have shape "
            "[model, candidate, time, feature]"
        )
    if values.shape[0] == 0:
        raise ValueError("At least one structured world model is required")
    if not np.isfinite(values).all():
        raise ValueError("Predicted structured futures must be finite")
    per_model = np.stack(
        [_masked_consensus_scores(model_futures, action_mask) for model_futures in values]
    )
    scores = per_model.mean(axis=0)
    if scores.shape != (values.shape[1],) or not np.isfinite(scores).all():
        raise ValueError("Ensemble future-consensus scores must be finite and aligned")
    return scores


def xwam_rgb_future_consensus_scores(
    rgb_features: np.ndarray,
    future_mask: np.ndarray,
) -> np.ndarray:
    """Score X-WAM RGB feature trajectories by proximity to their pool consensus."""
    values = np.asarray(rgb_features, dtype=np.float64)
    if values.ndim != 4:
        raise ValueError(
            "X-WAM RGB features must have shape [candidate, time, view, feature]"
        )
    return _masked_consensus_scores(values, future_mask)


def select_consensus_candidate(scores: np.ndarray) -> int:
    """Select the highest score with the smallest offset as the exact tie break."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Consensus scores must be a nonempty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("Consensus scores must be finite")
    return int(np.argmax(values))
