from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cowam.learned.evaluation import (  # noqa: E402
    binary_metrics,
    expected_calibration_error,
    fit_temperature_map,
    prediction_records,
)
from cowam.learned.training import status_to_event_targets  # noqa: E402


def test_status_to_event_targets_inverts_safety_but_not_success() -> None:
    status = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]])
    target = status_to_event_targets(status)
    assert target.tolist() == [[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]]


def test_binary_metrics_and_ece_are_finite() -> None:
    target = np.asarray([0.0, 0.0, 1.0, 1.0])
    probability = np.asarray([0.1, 0.2, 0.8, 0.9])
    metrics = binary_metrics(target, probability)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert expected_calibration_error(target, probability) >= 0.0


def test_temperature_map_preserves_single_class_events() -> None:
    targets = np.zeros((4, 8), dtype=np.float32)
    targets[:, 0] = np.asarray([0.0, 0.0, 1.0, 1.0])
    logits = np.zeros((4, 8), dtype=np.float32)
    temperatures = fit_temperature_map(
        {"targets": targets, "logits": {"model": logits}}
    )
    assert len(temperatures["model"]) == 8
    assert temperatures["model"][0] > 0.0
    assert temperatures["model"][1:] == [1.0] * 7


def test_prediction_records_preserve_candidate_identity_and_probabilities() -> None:
    payload = {
        "targets": np.zeros((1, 8), dtype=np.float32),
        "origins": np.asarray(["timing_boundary"]),
        "ivji": np.asarray([True]),
        "candidate_ids": ["candidate-1"],
        "group_ids": ["group-1"],
        "probabilities": {"learned_future": np.full((1, 8), 0.25)},
    }
    records = prediction_records(payload)
    assert records[0]["group_id"] == "group-1"
    assert records[0]["candidate_id"] == "candidate-1"
    assert records[0]["ivji"] is True
    assert records[0]["probabilities"]["learned_future"]["coordination_failure"] == 0.25
