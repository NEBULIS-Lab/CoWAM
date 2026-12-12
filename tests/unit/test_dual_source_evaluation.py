from __future__ import annotations

import numpy as np
import pytest
import torch

from cowam.learned.dual_source import (
    DualSourceCoordinationVerifier,
    DualSourceVerifierConfig,
    structured_inference_mask,
)
from cowam.learned.dual_source_evaluation import (
    collect_dual_source_predictions,
    evaluate_dual_source_split,
)
from cowam.learned.evaluation import binary_metrics, prediction_records
from cowam.learned.model import LearnedCoWAMConfig, LeWorldModelCoWAM


@pytest.mark.filterwarnings("error:No positive class")
def test_event_without_positives_keeps_first_threshold_on_f1_tie() -> None:
    metrics = binary_metrics(np.zeros(3), np.array([0.7, 0.2, 0.4]))
    assert metrics["auroc"] is None and metrics["auprc"] is None
    assert metrics["threshold"] == 0.2
    assert metrics["f1"] == 0.0
    assert metrics["false_positive_rate"] == 1.0


class _Groups:
    def __init__(self, group: dict[str, object]) -> None:
        self.group = group
        self.boundary_pairs = [
            {
                "group_id": group["group_id"],
                "positive_candidate_id": "candidate-0",
                "negative_candidate_id": "candidate-3",
            }
        ]

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, object]:
        if index != 0:
            raise IndexError(index)
        return self.group


def _labels() -> torch.Tensor:
    status = torch.ones(4, 8)
    status[3, 0] = 0.0
    status[3, 5] = 0.0
    status[:2, -1] = 0.0
    return status


def _common_group() -> dict[str, object]:
    return {
        "group_id": "group-0",
        "candidate_ids": [f"candidate-{index}" for index in range(4)],
        "labels": _labels(),
        "progress_delta": torch.tensor([0.2, -0.1, 0.0, -0.4]),
    }


def _structured_group(visual_dim: int, future_dim: int) -> dict[str, object]:
    generator = torch.Generator().manual_seed(31)
    return {
        **_common_group(),
        "observation_state": torch.randn(4, 14, generator=generator),
        "visual_features": torch.randn(4, 4, visual_dim, generator=generator),
        "task_index": torch.zeros(4, dtype=torch.long),
        "actions": torch.randn(4, 3, 14, generator=generator),
        "action_mask": torch.ones(4, 3, dtype=torch.bool),
        "future": torch.randn(4, 3, future_dim, generator=generator),
        "future_mask": torch.ones(4, 3, dtype=torch.bool),
    }


def _xwam_group(visual_dim: int) -> dict[str, object]:
    generator = torch.Generator().manual_seed(37)
    return {
        **_common_group(),
        "observation_state": torch.randn(4, 14, generator=generator),
        "current_rgb_features": torch.randn(4, 3, visual_dim, generator=generator),
        "actions": torch.randn(4, 3, 14, generator=generator),
        "action_mask": torch.ones(4, 3, dtype=torch.bool),
        "rgb_features": torch.randn(4, 2, 3, visual_dim, generator=generator),
        "depth_features": torch.randn(4, 2, 3, visual_dim, generator=generator),
        "depth_geometry": torch.randn(4, 2, 3, 8, generator=generator),
        "predicted_proprios": torch.randn(4, 2, 16, generator=generator),
        "future_mask": torch.ones(4, 2, dtype=torch.bool),
    }


def test_collects_all_persisted_pool_ablations_for_both_sources() -> None:
    visual_dim, future_dim = 8, 65
    world = LeWorldModelCoWAM(
        LearnedCoWAMConfig(
            visual_dim=visual_dim,
            camera_count=4,
            future_dim=future_dim,
            task_count=1,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    verifier = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            depth_geometry_dim=8,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    expected = {
        "learned_future",
        "current_only",
        "action_only",
        "future_shuffled",
        "no_future",
        "action_shuffled",
        "no_action",
        "left_only",
        "right_only",
    }
    for source, group in (
        ("structured", _structured_group(visual_dim, future_dim)),
        ("xwam", _xwam_group(visual_dim)),
    ):
        result = collect_dual_source_predictions(
            world_model=world,
            verifier=verifier,
            dataset=_Groups(group),
            source=source,
            device=torch.device("cpu"),
        )
        assert expected <= set(result["probabilities"])
        assert set(result["selection_rows"]) >= expected | {
            "policy_top1",
            "oracle_selector_ineligible",
        }
        assert result["targets"].shape == (4, 8)
        assert result["candidate_ids"] == group["candidate_ids"]
        assert np.allclose(result["progress_delta"], group["progress_delta"].numpy())
        records = prediction_records(result)
        assert [record["progress_delta"] for record in records] == [
            pytest.approx(value) for value in group["progress_delta"].tolist()
        ]
        assert expected <= set(result["predicted_progress"])
        assert expected <= set(result["aleatoric_uncertainty"])
        assert expected <= set(records[0]["predicted_progress"])
        assert expected <= set(records[0]["aleatoric_uncertainty"])
        assert np.all(result["aleatoric_uncertainty"]["learned_future"] >= 0.0)
        assert np.array_equal(
            result["aleatoric_uncertainty"]["current_only"], np.zeros(4)
        )
        assert all(
            probability.shape == (4, 8) and np.isfinite(probability).all()
            for probability in result["probabilities"].values()
        )


def test_structured_predictions_ignore_realized_rollout_mask() -> None:
    visual_dim, future_dim = 8, 65
    world = LeWorldModelCoWAM(
        LearnedCoWAMConfig(
            visual_dim=visual_dim,
            camera_count=4,
            future_dim=future_dim,
            task_count=1,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    verifier = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            depth_geometry_dim=8,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    full = _structured_group(visual_dim, future_dim)
    truncated = dict(full)
    truncated["future_mask"] = torch.zeros_like(full["future_mask"])
    truncated["future_mask"][:, 0] = True

    full_result = collect_dual_source_predictions(
        world_model=world,
        verifier=verifier,
        dataset=_Groups(full),
        source="structured",
        device=torch.device("cpu"),
    )
    truncated_result = collect_dual_source_predictions(
        world_model=world,
        verifier=verifier,
        dataset=_Groups(truncated),
        source="structured",
        device=torch.device("cpu"),
    )

    deployment_variants = set(full_result["logits"]) - {
        "oracle_future_ineligible"
    }
    for name in deployment_variants:
        assert np.array_equal(
            full_result["logits"][name], truncated_result["logits"][name]
        )
    assert np.array_equal(
        full_result["aleatoric_uncertainty"]["learned_future"],
        truncated_result["aleatoric_uncertainty"]["learned_future"],
    )
    assert torch.equal(
        structured_inference_mask(full["action_mask"], full["future"]),
        full["action_mask"],
    )
    with pytest.raises(ValueError, match="dimensions do not match"):
        structured_inference_mask(full["action_mask"][:, :-1], full["future"])


def test_heldout_evaluation_can_apply_exact_frozen_temperatures() -> None:
    visual_dim, future_dim = 8, 65
    world = LeWorldModelCoWAM(
        LearnedCoWAMConfig(
            visual_dim=visual_dim,
            camera_count=4,
            future_dim=future_dim,
            task_count=1,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    verifier = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            depth_geometry_dim=8,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    dataset = _Groups(_structured_group(visual_dim, future_dim))
    raw = collect_dual_source_predictions(
        world_model=world,
        verifier=verifier,
        dataset=dataset,
        source="structured",
        device=torch.device("cpu"),
    )
    temperatures = {name: [1.0] * 8 for name in raw["logits"]}
    report = evaluate_dual_source_split(
        world_model=world,
        verifier=verifier,
        validation_dataset=dataset,
        evaluation_dataset=dataset,
        source="structured",
        device=torch.device("cpu"),
        frozen_temperatures=temperatures,
    )

    assert report["calibration"]["temperature_source"] == "frozen_manifest"
    assert report["calibration"]["temperatures"] == temperatures


def test_residual_future_perturbations_reuse_identical_current_baseline() -> None:
    visual_dim, future_dim = 8, 65
    world = LeWorldModelCoWAM(
        LearnedCoWAMConfig(
            visual_dim=visual_dim,
            camera_count=4,
            future_dim=future_dim,
            task_count=1,
            hidden_dim=16,
            dropout=0.0,
        )
    )
    verifier = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            depth_geometry_dim=8,
            hidden_dim=16,
            dropout=0.0,
            future_action_residual_weight=0.0,
            independent_baseline_action_adapters=True,
            method_current_residual_fusion=True,
        )
    )
    for source, group in (
        ("structured", _structured_group(visual_dim, future_dim)),
        ("xwam", _xwam_group(visual_dim)),
    ):
        result = collect_dual_source_predictions(
            world_model=world,
            verifier=verifier,
            dataset=_Groups(group),
            source=source,
            device=torch.device("cpu"),
        )
        current = result["probabilities"]["current_only"]
        assert np.array_equal(result["probabilities"]["learned_future"], current)
        assert np.array_equal(result["probabilities"]["future_shuffled"], current)
        assert np.array_equal(result["probabilities"]["no_future"], current)
