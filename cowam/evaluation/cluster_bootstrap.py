"""Deterministic task-seed cluster bootstrap utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score


def _validate_inputs(
    target: np.ndarray,
    lhs_score: np.ndarray,
    rhs_score: np.ndarray,
    clusters: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(target, dtype=np.float64)
    lhs_score = np.asarray(lhs_score, dtype=np.float64)
    rhs_score = np.asarray(rhs_score, dtype=np.float64)
    cluster_array = np.asarray(clusters, dtype=str)
    expected = (target.size,)
    if (
        target.ndim != 1
        or lhs_score.shape != expected
        or rhs_score.shape != expected
        or cluster_array.shape != expected
    ):
        raise ValueError("Bootstrap arrays must be aligned one-dimensional vectors")
    if target.size == 0 or not np.isfinite(target).all():
        raise ValueError("Bootstrap target must be nonempty and finite")
    if not np.isin(target, (0.0, 1.0)).all():
        raise ValueError("Bootstrap target must be binary")
    if target.sum() == 0:
        raise ValueError("AUPRC bootstrap requires at least one positive target")
    if not np.isfinite(lhs_score).all() or not np.isfinite(rhs_score).all():
        raise ValueError("Bootstrap scores must be finite")
    if any(not value for value in cluster_array):
        raise ValueError("Bootstrap cluster IDs must be nonempty")
    return target, lhs_score, rhs_score, cluster_array


def cluster_bootstrap_auprc_difference(
    *,
    target: np.ndarray,
    lhs_score: np.ndarray,
    rhs_score: np.ndarray,
    clusters: Sequence[str],
    resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Estimate a paired AUPRC difference by resampling task-seed clusters."""
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between zero and one")
    target, lhs_score, rhs_score, cluster_array = _validate_inputs(
        target,
        lhs_score,
        rhs_score,
        clusters,
    )
    cluster_ids = tuple(dict.fromkeys(cluster_array.tolist()))
    member_indices = {
        cluster: np.flatnonzero(cluster_array == cluster) for cluster in cluster_ids
    }
    observed_lhs = float(average_precision_score(target, lhs_score))
    observed_rhs = float(average_precision_score(target, rhs_score))
    observed_difference = observed_lhs - observed_rhs
    generator = np.random.default_rng(seed)
    differences = []
    skipped_no_positive = 0
    for _ in range(resamples):
        draw = generator.integers(0, len(cluster_ids), size=len(cluster_ids))
        indices = np.concatenate(
            [member_indices[cluster_ids[int(index)]] for index in draw]
        )
        sampled_target = target[indices]
        if sampled_target.sum() == 0:
            skipped_no_positive += 1
            continue
        differences.append(
            float(average_precision_score(sampled_target, lhs_score[indices]))
            - float(average_precision_score(sampled_target, rhs_score[indices]))
        )
    if not differences:
        raise ValueError("Every bootstrap draw lacked a positive target")
    values = np.asarray(differences, dtype=np.float64)
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(values, (alpha / 2.0, 1.0 - alpha / 2.0))
    lower_tail = (1 + int(np.sum(values <= 0.0))) / (len(values) + 1)
    upper_tail = (1 + int(np.sum(values >= 0.0))) / (len(values) + 1)
    return {
        "metric": "coordination_failure_auprc",
        "lhs": observed_lhs,
        "rhs": observed_rhs,
        "difference": observed_difference,
        "confidence_level": confidence_level,
        "confidence_interval": [float(lower), float(upper)],
        "two_sided_sign_tail_p_value": float(
            min(1.0, 2.0 * min(lower_tail, upper_tail))
        ),
        "cluster_count": len(cluster_ids),
        "candidate_count": int(target.size),
        "positive_count": int(target.sum()),
        "requested_resamples": resamples,
        "valid_resamples": len(values),
        "skipped_no_positive": skipped_no_positive,
        "seed": seed,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Return monotone Holm-adjusted p-values keyed like the input mapping."""
    if not p_values:
        raise ValueError("Holm adjustment requires at least one p-value")
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in p_values.values()):
        raise ValueError("Holm p-values must be finite and in [0, 1]")
    ordered = sorted(p_values, key=lambda key: (p_values[key], key))
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(ordered):
        running = max(running, (count - rank) * p_values[key])
        adjusted[key] = min(1.0, running)
    return adjusted
