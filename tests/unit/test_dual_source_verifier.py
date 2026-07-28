from __future__ import annotations

import numpy as np
import pytest
import torch

from cowam.learned.dual_source import (
    DualSourceCoordinationVerifier,
    DualSourceVerifierConfig,
    depth_geometry_descriptors,
)


def test_depth_geometry_descriptors_are_finite_and_sensitive() -> None:
    depth = np.zeros((2, 4, 3, 8, 10, 3), dtype=np.uint8)
    depth[1, ..., :, 5:, :] = 255
    descriptor = depth_geometry_descriptors(depth)
    assert descriptor.shape == (2, 4, 3, 8)
    assert np.isfinite(descriptor).all()
    assert not np.array_equal(descriptor[0], descriptor[1])


def test_dual_sources_share_output_contract_and_head() -> None:
    torch.manual_seed(3)
    config = DualSourceVerifierConfig(hidden_dim=32, visual_dim=12)
    model = DualSourceCoordinationVerifier(config).eval()
    batch, action_time, future_time = 3, 5, 4
    actions = torch.randn(batch, action_time, config.action_dim)
    action_mask = torch.ones(batch, action_time, dtype=torch.bool)
    future_mask = torch.ones(batch, future_time, dtype=torch.bool)

    structured = model.forward_structured(
        torch.randn(batch, future_time, config.structured_dim),
        future_mask,
        actions,
        action_mask,
    )
    xwam = model.forward_xwam(
        torch.randn(batch, future_time, config.xwam_view_count, config.visual_dim),
        torch.randn(batch, future_time, config.xwam_view_count, config.visual_dim),
        torch.randn(
            batch,
            future_time,
            config.xwam_view_count,
            config.depth_geometry_dim,
        ),
        torch.randn(batch, future_time, config.xwam_proprio_dim),
        future_mask,
        actions,
        action_mask,
    )
    current = model.forward_current_action(
        torch.randn(batch, config.state_dim),
        torch.randn(batch, config.xwam_view_count, config.visual_dim),
        actions,
        action_mask,
    )
    action_only = model.forward_action_only(
        actions,
        action_mask,
        source="xwam",
    )
    for output in (structured, xwam, current, action_only):
        assert output["event_logits"].shape == (batch, config.label_dim)
        assert output["progress_delta"].shape == (batch,)


def test_xwam_future_changes_shared_head_scores_and_rejects_bad_views() -> None:
    torch.manual_seed(11)
    config = DualSourceVerifierConfig(hidden_dim=24, visual_dim=10, dropout=0.0)
    model = DualSourceCoordinationVerifier(config).eval()
    actions = torch.zeros(2, 3, config.action_dim)
    action_mask = torch.ones(2, 3, dtype=torch.bool)
    future_mask = torch.ones(2, 2, dtype=torch.bool)
    rgb = torch.zeros(2, 2, 3, config.visual_dim)
    rgb[1] = 2.0
    kwargs = {
        "rgb_features": rgb,
        "depth_features": torch.zeros_like(rgb),
        "depth_geometry": torch.zeros(2, 2, 3, config.depth_geometry_dim),
        "predicted_proprios": torch.zeros(2, 2, config.xwam_proprio_dim),
        "future_mask": future_mask,
        "actions": actions,
        "action_mask": action_mask,
    }
    logits = model.forward_xwam(**kwargs)["event_logits"]
    assert not torch.allclose(logits[0], logits[1])
    with pytest.raises(ValueError, match="feature shape"):
        model.forward_xwam(
            **{
                **kwargs,
                "rgb_features": torch.zeros(2, 2, 2, config.visual_dim),
            }
        )


def test_source_specific_actions_and_agent_masks_are_effective() -> None:
    torch.manual_seed(19)
    config = DualSourceVerifierConfig(hidden_dim=20, visual_dim=8, dropout=0.0)
    model = DualSourceCoordinationVerifier(config).eval()
    actions = torch.randn(2, 4, 14)
    action_mask = torch.ones(2, 4, dtype=torch.bool)
    both = torch.ones(2, 2)
    left_only = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    structured = model.forward_action_only(
        actions, action_mask, source="structured", agent_mask=both
    )["event_logits"]
    xwam = model.forward_action_only(actions, action_mask, source="xwam", agent_mask=both)[
        "event_logits"
    ]
    masked = model.forward_action_only(
        actions, action_mask, source="structured", agent_mask=left_only
    )["event_logits"]
    assert not torch.allclose(structured, xwam)
    assert not torch.allclose(structured, masked)
    with pytest.raises(ValueError, match="source"):
        model.forward_action_only(actions, action_mask, source="unknown")


def test_zero_future_action_residual_removes_method_shortcut_only() -> None:
    torch.manual_seed(23)
    config = DualSourceVerifierConfig(
        hidden_dim=20,
        visual_dim=8,
        dropout=0.0,
        future_action_residual_weight=0.0,
    )
    model = DualSourceCoordinationVerifier(config).eval()
    future = torch.randn(2, 3, config.structured_dim)
    future_mask = torch.ones(2, 3, dtype=torch.bool)
    action_mask = torch.ones(2, 4, dtype=torch.bool)
    actions = torch.randn(2, 4, config.action_dim)
    replacement = torch.randn_like(actions)

    method = model.forward_structured(future, future_mask, actions, action_mask)["event_logits"]
    replaced = model.forward_structured(future, future_mask, replacement, action_mask)[
        "event_logits"
    ]
    assert torch.equal(method, replaced)

    state = torch.randn(2, config.state_dim)
    visual = torch.randn(2, config.xwam_view_count, config.visual_dim)
    current = model.forward_current_action(
        state,
        visual,
        actions,
        action_mask,
    )["event_logits"]
    current_replaced = model.forward_current_action(
        state,
        visual,
        replacement,
        action_mask,
    )["event_logits"]
    assert not torch.equal(current, current_replaced)


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_future_action_residual_weight_is_bounded(weight: float) -> None:
    with pytest.raises(ValueError, match="future_action_residual_weight"):
        DualSourceVerifierConfig(future_action_residual_weight=weight)


def test_independent_baseline_adapters_isolate_method_parameters() -> None:
    torch.manual_seed(29)
    config = DualSourceVerifierConfig(
        hidden_dim=20,
        visual_dim=8,
        dropout=0.0,
        independent_baseline_action_adapters=True,
    )
    model = DualSourceCoordinationVerifier(config).eval()
    actions = torch.randn(2, 4, config.action_dim)
    action_mask = torch.ones(2, 4, dtype=torch.bool)
    state = torch.randn(2, config.state_dim)
    visual = torch.randn(2, config.xwam_view_count, config.visual_dim)
    before = model.forward_current_action(state, visual, actions, action_mask, source="structured")[
        "event_logits"
    ]

    with torch.no_grad():
        for parameter in model.structured_actions.parameters():
            parameter.add_(3.0)
        model.source_identity[0].add_(3.0)
    after = model.forward_current_action(state, visual, actions, action_mask, source="structured")[
        "event_logits"
    ]

    assert torch.equal(before, after)
    assert model.current_actions is not None
    assert model.action_only_actions is not None
    assert model.current_actions["structured"] is not model.structured_actions
    assert model.action_only_actions["structured"] is not model.structured_actions


def test_zero_initialized_future_correction_equals_current_baseline() -> None:
    torch.manual_seed(41)
    config = DualSourceVerifierConfig(
        hidden_dim=20,
        visual_dim=8,
        dropout=0.0,
        future_action_residual_weight=0.0,
        independent_baseline_action_adapters=True,
        method_current_residual_fusion=True,
    )
    model = DualSourceCoordinationVerifier(config).eval()
    actions = torch.randn(2, 4, config.action_dim)
    action_mask = torch.ones(2, 4, dtype=torch.bool)
    future_output = model.forward_structured(
        torch.randn(2, 3, config.structured_dim),
        torch.ones(2, 3, dtype=torch.bool),
        actions,
        action_mask,
    )
    current_output = model.forward_current_action(
        torch.randn(2, config.state_dim),
        torch.randn(2, config.xwam_view_count, config.visual_dim),
        actions,
        action_mask,
        source="structured",
    )
    combined = model.combine_with_current(future_output, current_output, source="structured")

    assert torch.count_nonzero(future_output["event_logits"]) == 0
    assert torch.count_nonzero(future_output["progress_delta"]) == 0
    assert torch.equal(combined["event_logits"], current_output["event_logits"])
    assert torch.equal(combined["progress_delta"], current_output["progress_delta"])


def test_source_reliability_fusion_applies_frozen_source_weights() -> None:
    config = DualSourceVerifierConfig(
        hidden_dim=20,
        visual_dim=8,
        future_action_residual_weight=0.0,
        independent_baseline_action_adapters=True,
        method_current_residual_fusion=True,
        zero_initialize_future_correction_output=False,
        structured_current_fusion_weight=0.0,
        structured_future_fusion_weight=1.0,
        xwam_current_fusion_weight=1.0,
        xwam_future_fusion_weight=4.0,
    )
    model = DualSourceCoordinationVerifier(config)
    future = {
        "event_logits": torch.tensor([[1.0, -2.0]]),
        "progress_delta": torch.tensor([0.25]),
    }
    current = {
        "event_logits": torch.tensor([[3.0, 5.0]]),
        "progress_delta": torch.tensor([-0.5]),
    }

    structured = model.combine_with_current(future, current, source="structured")
    xwam = model.combine_with_current(future, current, source="xwam")

    assert torch.equal(structured["event_logits"], future["event_logits"])
    assert torch.equal(structured["progress_delta"], future["progress_delta"])
    assert torch.equal(xwam["event_logits"], current["event_logits"] + 4.0 * future["event_logits"])
    assert torch.equal(
        xwam["progress_delta"], current["progress_delta"] + 4.0 * future["progress_delta"]
    )


def test_current_residual_fusion_requires_independent_baselines() -> None:
    with pytest.raises(ValueError, match="requires independent baseline"):
        DualSourceVerifierConfig(method_current_residual_fusion=True)
