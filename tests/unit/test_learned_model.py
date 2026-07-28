from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cowam.learned import (  # noqa: E402
    ActionOnlyVerifier,
    CurrentOnlyVerifier,
    FutureVerifier,
    JointActionEncoder,
    LearnedCoWAMConfig,
    LeWorldModelCoWAM,
)


def _inputs(config: LearnedCoWAMConfig, batch: int = 3, horizon: int = 8):
    return {
        "observation_state": torch.randn(batch, config.state_dim),
        "visual_features": torch.randn(batch, config.camera_count, config.visual_dim),
        "task_index": torch.arange(batch) % config.task_count,
        "actions": torch.randn(batch, horizon, config.action_dim),
        "action_mask": torch.ones(batch, horizon, dtype=torch.bool),
    }


def test_joint_action_encoder_uses_agent_identity_and_horizon() -> None:
    config = LearnedCoWAMConfig(hidden_dim=32, visual_dim=16, max_horizon=8)
    encoder = JointActionEncoder(config)
    actions = torch.zeros(2, 8, 14)
    encoded = encoder(actions)
    assert encoded.shape == (2, 8, 32)
    assert not torch.equal(encoder.agent_identity[0], encoder.agent_identity[1])
    assert not torch.equal(encoded[:, 0], encoded[:, 1])


def test_leworldmodel_cowam_rolls_out_structured_multistep_future() -> None:
    config = LearnedCoWAMConfig(hidden_dim=32, visual_dim=16, max_horizon=8)
    model = LeWorldModelCoWAM(config)
    inputs = _inputs(config)
    output = model(**inputs)
    assert output["latent"].shape == (3, 8, 32)
    assert output["future"].shape == (3, 8, 49)
    assert output["future_log_variance"].shape == (3, 8, 49)
    assert output["event_logits"].shape == (3, 8)
    assert output["progress_delta"].shape == (3,)


def test_model_is_action_sensitive_and_supports_agent_ablations() -> None:
    config = LearnedCoWAMConfig(hidden_dim=32, visual_dim=16, max_horizon=8, dropout=0.0)
    model = LeWorldModelCoWAM(config).eval()
    inputs = _inputs(config, batch=1)
    baseline = model(**inputs)["future"]
    changed_inputs = dict(inputs)
    changed_inputs["actions"] = inputs["actions"] + 1.0
    changed = model(**changed_inputs)["future"]
    left_only = model.rollout(
        **inputs,
        agent_mask=torch.tensor([[1.0, 0.0]]),
    )["future"]
    assert not torch.allclose(baseline, changed)
    assert not torch.allclose(baseline, left_only)


def test_verifier_baselines_share_label_contract() -> None:
    config = LearnedCoWAMConfig(hidden_dim=32, visual_dim=16, max_horizon=8)
    inputs = _inputs(config)
    current = CurrentOnlyVerifier(config)(**inputs)
    action = ActionOnlyVerifier(config)(**inputs)
    future = FutureVerifier(config)(
        torch.randn(3, 8, config.future_dim),
        inputs["action_mask"],
        inputs["actions"],
        inputs["task_index"],
    )
    assert current.shape == action.shape == future.shape == (3, config.label_dim)


def test_main_future_verifier_has_no_direct_action_shortcut() -> None:
    config = LearnedCoWAMConfig(
        hidden_dim=32, visual_dim=16, max_horizon=8, dropout=0.0
    )
    inputs = _inputs(config)
    future = torch.randn(3, 8, config.future_dim)
    verifier = FutureVerifier(config, use_action=False).eval()
    direct_action_ablation = FutureVerifier(config, use_action=True).eval()

    baseline = verifier(
        future, inputs["action_mask"], inputs["actions"], inputs["task_index"]
    )
    changed = verifier(
        future,
        inputs["action_mask"],
        inputs["actions"] + 10.0,
        inputs["task_index"],
    )
    direct_baseline = direct_action_ablation(
        future, inputs["action_mask"], inputs["actions"], inputs["task_index"]
    )
    direct_changed = direct_action_ablation(
        future,
        inputs["action_mask"],
        inputs["actions"] + 10.0,
        inputs["task_index"],
    )

    assert torch.equal(baseline, changed)
    assert not torch.allclose(direct_baseline, direct_changed)
