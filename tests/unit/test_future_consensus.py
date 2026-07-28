from __future__ import annotations

import inspect

import numpy as np
import pytest

from cowam.evaluation.future_consensus import (
    predicted_structured_future_consensus_scores,
    select_consensus_candidate,
    structured_future_consensus_scores,
    xwam_rgb_future_consensus_scores,
)


def test_structured_consensus_selects_central_future_and_respects_mask() -> None:
    futures = np.asarray(
        [
            [[-2.0], [100.0]],
            [[0.0], [200.0]],
            [[2.0], [300.0]],
        ]
    )
    mask = np.asarray([[1, 0], [1, 0], [1, 0]], dtype=bool)
    scores = structured_future_consensus_scores(
        futures,
        mask,
        future_mean=np.asarray([0.0]),
        future_std=np.asarray([2.0]),
    )

    assert np.array_equal(scores, np.asarray([-1.0, 0.0, -1.0]))
    assert select_consensus_candidate(scores) == 1


def test_xwam_consensus_is_deterministic_and_breaks_exact_ties_by_offset() -> None:
    features = np.asarray(
        [
            [[[-1.0, 0.0]]],
            [[[1.0, 0.0]]],
        ]
    )
    mask = np.ones((2, 1), dtype=bool)

    first = xwam_rgb_future_consensus_scores(features, mask)
    second = xwam_rgb_future_consensus_scores(features, mask)

    assert np.array_equal(first, second)
    assert first[0] == first[1]
    assert select_consensus_candidate(first) == 0


def test_predicted_structured_consensus_averages_per_model_scores() -> None:
    predictions = np.asarray(
        [
            [[[-2.0]], [[0.0]], [[2.0]]],
            [[[-3.0]], [[0.0]], [[3.0]]],
        ]
    )
    mask = np.ones((3, 1), dtype=bool)

    scores = predicted_structured_future_consensus_scores(predictions, mask)
    expected = np.mean(
        [
            np.asarray([-4.0, 0.0, -4.0]),
            np.asarray([-9.0, 0.0, -9.0]),
        ],
        axis=0,
    )

    assert np.array_equal(scores, expected)
    assert select_consensus_candidate(scores) == 1


def test_predicted_structured_consensus_uses_action_mask() -> None:
    predictions = np.asarray(
        [
            [
                [[-2.0], [1000.0]],
                [[0.0], [-1000.0]],
                [[2.0], [500.0]],
            ]
        ]
    )
    action_mask = np.asarray([[1, 0], [1, 0], [1, 0]], dtype=bool)

    scores = predicted_structured_future_consensus_scores(
        predictions,
        action_mask,
    )

    assert np.array_equal(scores, np.asarray([-4.0, 0.0, -4.0]))


def test_future_consensus_rejects_nonfinite_or_empty_candidates() -> None:
    with pytest.raises(ValueError, match="finite"):
        xwam_rgb_future_consensus_scores(
            np.asarray([[[[np.nan]]]]),
            np.ones((1, 1), dtype=bool),
        )
    with pytest.raises(ValueError, match="at least one valid"):
        structured_future_consensus_scores(
            np.zeros((1, 1, 1)),
            np.zeros((1, 1), dtype=bool),
            np.zeros(1),
            np.ones(1),
        )
    with pytest.raises(ValueError, match="nonempty"):
        select_consensus_candidate(np.asarray([]))


def test_score_api_cannot_receive_labels_or_outcomes() -> None:
    for function in (
        predicted_structured_future_consensus_scores,
        structured_future_consensus_scores,
        xwam_rgb_future_consensus_scores,
    ):
        parameters = set(inspect.signature(function).parameters)
        assert not parameters & {
            "labels",
            "progress",
            "outcomes",
            "probabilities",
            "calibration",
        }
