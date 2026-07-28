from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from cowam.evaluation.future_consensus import (
    predicted_structured_future_consensus_scores,
    xwam_rgb_future_consensus_scores,
)
from cowam.learned.dual_source import (
    DualSourceCoordinationVerifier,
    DualSourceVerifierConfig,
    extract_xwam_future_features,
)
from cowam.learned.dual_source_runtime import (
    DualSourceOnlineEnsemble,
    _normalized_actions,
)
from cowam.learned.model import LearnedCoWAMConfig, LeWorldModelCoWAM
from cowam.proposers.xwam import XWAMObservation
from cowam.schemas import JointActionCandidate, Observation
from cowam.xwam_runtime import XWAMGeneratedSample, build_candidate_pool


class _FakeVisualEncoder(nn.Module):
    def forward(self, images: torch.Tensor, **_: object) -> SimpleNamespace:
        pooled = images.mean(dim=(2, 3))
        features = torch.cat((pooled, pooled, pooled[:, :2]), dim=1)
        return SimpleNamespace(last_hidden_state=features[:, None, :])


def _normalization(dimension: int, prefix: str) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_mean": np.zeros(dimension, dtype=np.float32),
        f"{prefix}_std": np.ones(dimension, dtype=np.float32),
    }


def _ensemble(*, residual_fusion: bool = False) -> DualSourceOnlineEnsemble:
    world_config = LearnedCoWAMConfig(
        visual_dim=8,
        camera_count=4,
        future_dim=65,
        task_count=1,
        hidden_dim=16,
        dropout=0.0,
    )
    verifier_config = DualSourceVerifierConfig(
        structured_dim=65,
        visual_dim=8,
        hidden_dim=16,
        dropout=0.0,
        future_action_residual_weight=0.0 if residual_fusion else 1.0,
        independent_baseline_action_adapters=residual_fusion,
        method_current_residual_fusion=residual_fusion,
    )
    ensemble = object.__new__(DualSourceOnlineEnsemble)
    ensemble.device = torch.device("cpu")
    ensemble.visual_encoder = _FakeVisualEncoder().eval()
    ensemble.structured_normalization = {
        **_normalization(14, "observation"),
        **_normalization(14, "action"),
    }
    ensemble.xwam_normalization = {
        **_normalization(14, "observation"),
        **_normalization(14, "action"),
        **_normalization(16, "proprio"),
    }
    ensemble.xwam_feature_normalization = {**_normalization(8, "depth_geometry")}
    ensemble.world_config = world_config
    ensemble.verifier_config = verifier_config
    temperatures = {
        source: {variant: torch.ones(8) for variant in ("learned_future", "current_only")}
        for source in ("structured", "xwam")
    }
    ensemble.seed_models = [
        {
            "seed": seed,
            "world": LeWorldModelCoWAM(world_config).eval(),
            "verifier": DualSourceCoordinationVerifier(verifier_config).eval(),
            "temperatures": temperatures,
        }
        for seed in (11, 29)
    ]
    return ensemble


def _observation() -> Observation:
    sensors = {
        name: {"rgb": np.full((8, 8, 3), index * 31, dtype=np.uint8)}
        for index, name in enumerate(
            ("front_camera", "head_camera", "left_camera", "right_camera"),
            start=1,
        )
    }
    return Observation(
        episode_id="runtime-test",
        step=0,
        instruction="lift the pot",
        state=tuple(np.linspace(-0.2, 0.2, 14)),
        sensors=sensors,
    )


def _xwam_pool():
    observation = XWAMObservation(
        video=np.zeros((3, 8, 8, 3), dtype=np.float32),
        proprio=np.array(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5] * 2,
            dtype=np.float64,
        ),
        prompt="lift the pot",
    )
    samples = []
    for index in range(4):
        samples.append(
            XWAMGeneratedSample(
                generation_seed=100 + index,
                relative_actions=np.full((3, 14), 0.01 * index, dtype=np.float32),
                predicted_proprios=np.full((2, 16), 0.02 * index, dtype=np.float32),
                rgb_futures=np.full((2, 3, 8, 8, 3), 20 + 10 * index, dtype=np.uint8),
                depth_futures=np.full((2, 3, 8, 8, 3), 70 + 10 * index, dtype=np.uint8),
            )
        )
    return build_candidate_pool(observation, samples)


def _assert_scores(scores, diagnostics, expected_source: str) -> None:
    assert len(scores) == 4
    assert diagnostics["source"] == expected_source
    assert diagnostics["ensemble_seeds"] == [11, 29]
    for candidate_id, score in scores.items():
        assert score.candidate_id == candidate_id
        assert len(score.event_probabilities) == 8
        assert len(score.per_seed_probabilities) == 2
        assert np.isfinite(
            [
                *score.event_probabilities,
                score.expected_progress,
                score.epistemic_uncertainty,
                score.aleatoric_uncertainty,
                score.uncertainty,
            ]
        ).all()


def test_dual_source_online_ensemble_scores_both_sources_and_variants() -> None:
    torch.manual_seed(7)
    ensemble = _ensemble()
    observation = _observation()
    structured = tuple(
        JointActionCandidate.from_sequence(
            f"structured-{index}",
            np.full((3, 14), 0.01 * index, dtype=np.float32),
        )
        for index in range(4)
    )
    xwam = _xwam_pool()

    for variant in ("learned_future", "current_only"):
        scores, diagnostics = ensemble.score_structured_variant(
            observation, structured, verifier=variant
        )
        _assert_scores(scores, diagnostics, "structured")

        scores, diagnostics = ensemble.score_xwam_variant(observation, xwam, verifier=variant)
        _assert_scores(scores, diagnostics, "xwam")


def test_future_consensus_runtime_uses_source_predictions_without_verifier() -> None:
    torch.manual_seed(13)
    ensemble = _ensemble()
    observation = _observation()
    structured = tuple(
        JointActionCandidate.from_sequence(
            f"structured-{index}",
            np.full((3, 14), 0.01 * index, dtype=np.float32),
        )
        for index in range(4)
    )
    for item in ensemble.seed_models:
        item["verifier"] = object()

    structured_scores, structured_diagnostics = (
        ensemble.score_structured_future_consensus(observation, structured)
    )
    pool = _xwam_pool()
    xwam_scores, xwam_diagnostics = ensemble.score_xwam_future_consensus(pool)

    for scores, diagnostics, source in (
        (structured_scores, structured_diagnostics, "structured"),
        (xwam_scores, xwam_diagnostics, "xwam"),
    ):
        assert list(scores) == [
            candidate.candidate_id
            for candidate in (structured if source == "structured" else pool.candidates)
        ]
        assert np.isfinite(list(scores.values())).all()
        assert diagnostics["source"] == source
        assert diagnostics["score_variant"] == "future_consensus"
        assert diagnostics["candidate_scores"] == scores
        assert diagnostics["oracle_consumed_by_score"] is False

    actions, action_mask = _normalized_actions(
        structured,
        ensemble.structured_normalization,
        maximum_horizon=ensemble.verifier_config.max_action_horizon,
    )
    visual = ensemble._visual(
        observation,
        ("front_camera", "head_camera", "left_camera", "right_camera"),
    )
    inputs = {
        "observation_state": ensemble._state(observation, "structured", len(structured)),
        "visual_features": visual.unsqueeze(0).repeat(len(structured), 1, 1),
        "task_index": torch.zeros(len(structured), dtype=torch.long),
        "actions": torch.from_numpy(actions),
        "action_mask": torch.from_numpy(action_mask),
    }
    predictions = np.stack(
        [item["world"](**inputs)["future"].detach().numpy() for item in ensemble.seed_models]
    )
    expected_structured = predicted_structured_future_consensus_scores(
        predictions,
        action_mask,
    )
    assert np.array_equal(
        np.asarray(list(structured_scores.values())),
        expected_structured,
    )

    features = extract_xwam_future_features(
        ensemble.visual_encoder,
        pool.samples,
        device=ensemble.device,
    )
    expected_xwam = xwam_rgb_future_consensus_scores(
        features["rgb_features"],
        features["future_mask"],
    )
    assert np.array_equal(np.asarray(list(xwam_scores.values())), expected_xwam)


def test_xwam_online_uncertainty_uses_offline_corrected_variance() -> None:
    torch.manual_seed(17)
    ensemble = _ensemble()
    pool = _xwam_pool()
    for sample_index, sample in enumerate(pool.samples):
        for view_index in range(3):
            sample.rgb_futures[:, view_index] = 20 + 10 * sample_index + 40 * view_index
            sample.depth_futures[:, view_index] = 60 + 10 * sample_index + 45 * view_index
    features = extract_xwam_future_features(
        ensemble.visual_encoder,
        pool.samples,
        device=ensemble.device,
    )
    rgb = torch.from_numpy(features["rgb_features"])
    depth = torch.from_numpy(features["depth_features"])
    corrected = (
        rgb.var(dim=2, unbiased=True).mean(dim=(1, 2))
        + depth.var(dim=2, unbiased=True).mean(dim=(1, 2))
    )
    corrected = corrected / (1.0 + corrected)
    uncorrected = (
        rgb.var(dim=2, unbiased=False).mean(dim=(1, 2))
        + depth.var(dim=2, unbiased=False).mean(dim=(1, 2))
    )
    uncorrected = uncorrected / (1.0 + uncorrected)

    scores, _ = ensemble.score_xwam_variant(
        _observation(),
        pool,
        verifier="learned_future",
    )
    observed = torch.tensor(
        [scores[candidate.candidate_id].aleatoric_uncertainty for candidate in pool.candidates]
    )
    assert torch.allclose(observed, corrected, atol=1e-7, rtol=0.0)
    assert torch.max(torch.abs(observed - uncorrected)) > 1e-4


def test_zero_residual_online_scores_equal_current_baseline() -> None:
    torch.manual_seed(43)
    ensemble = _ensemble(residual_fusion=True)
    observation = _observation()
    structured = tuple(
        JointActionCandidate.from_sequence(
            f"structured-{index}",
            np.full((3, 14), 0.01 * index, dtype=np.float32),
        )
        for index in range(4)
    )
    for source, pool in (("structured", structured), ("xwam", _xwam_pool())):
        score = (
            ensemble.score_structured_variant
            if source == "structured"
            else ensemble.score_xwam_variant
        )
        learned, _ = score(observation, pool, verifier="learned_future")
        current, _ = score(observation, pool, verifier="current_only")
        assert learned.keys() == current.keys()
        for candidate_id in learned:
            assert (
                learned[candidate_id].event_probabilities
                == current[candidate_id].event_probabilities
            )
            assert (
                learned[candidate_id].expected_progress == current[candidate_id].expected_progress
            )
