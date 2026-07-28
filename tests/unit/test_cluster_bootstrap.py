from __future__ import annotations

import numpy as np
import pytest

from cowam.evaluation.cluster_bootstrap import (
    cluster_bootstrap_auprc_difference,
    holm_adjust,
)
from scripts.analysis.aggregate_evidence_ranking import _claim_wording


def test_cluster_bootstrap_auprc_difference_is_deterministic() -> None:
    target = np.asarray([0, 1, 0, 1] * 4, dtype=np.float64)
    clusters = [f"task:{index // 4}" for index in range(16)]
    lhs = target + np.linspace(0.0, 0.01, 16)
    rhs = 1.0 - target + np.linspace(0.0, 0.01, 16)
    first = cluster_bootstrap_auprc_difference(
        target=target,
        lhs_score=lhs,
        rhs_score=rhs,
        clusters=clusters,
        resamples=1000,
        seed=7,
    )
    second = cluster_bootstrap_auprc_difference(
        target=target,
        lhs_score=lhs,
        rhs_score=rhs,
        clusters=clusters,
        resamples=1000,
        seed=7,
    )
    assert first == second
    assert first["difference"] > 0.0
    assert first["confidence_interval"][0] > 0.0


def test_cluster_bootstrap_rejects_candidate_level_cluster_mismatch() -> None:
    with pytest.raises(ValueError, match="aligned"):
        cluster_bootstrap_auprc_difference(
            target=np.asarray([0.0, 1.0]),
            lhs_score=np.asarray([0.1, 0.9]),
            rhs_score=np.asarray([0.2, 0.8]),
            clusters=["only-one"],
            resamples=10,
            seed=1,
        )


def test_holm_adjust_is_monotone_in_sorted_order() -> None:
    adjusted = holm_adjust({"structured": 0.01, "xwam": 0.04})
    assert adjusted == {"structured": 0.02, "xwam": 0.04}


@pytest.mark.parametrize(
    ("g1_passed", "g2_passed", "expected"),
    [
        (False, False, "no confirmatory coordination-ranking claim"),
        (False, True, "no confirmatory coordination-ranking claim"),
        (True, False, "world-model-augmented coordination ranking"),
        (True, True, "future-conditioned coordination ranking"),
    ],
)
def test_claim_wording_requires_primary_ranking_gate(
    g1_passed: bool,
    g2_passed: bool,
    expected: str,
) -> None:
    assert _claim_wording(g1_passed=g1_passed, g2_passed=g2_passed) == expected
