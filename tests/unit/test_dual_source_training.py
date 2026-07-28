from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from cowam.learned.dual_source import DualSourceVerifierConfig
from cowam.learned.dual_source_training import (
    DualSourceTrainingConfig,
    _contrastive_permutation,
    _future_contrastive_loss,
    load_dual_source_bundle,
    train_dual_source_bundle,
)
from cowam.learned.model import LearnedCoWAMConfig


class _Groups:
    def __init__(self, groups: list[dict[str, object]]) -> None:
        self.groups = groups

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self.groups[index]


def _labels() -> torch.Tensor:
    valid = torch.ones(8)
    valid[-1] = 0.0
    collision = torch.ones(8)
    collision[0] = 0.0
    collision[1] = 0.0
    no_progress = torch.ones(8)
    no_progress[0] = 0.0
    no_progress[6] = 0.0
    success = torch.ones(8)
    return torch.stack((valid, collision, no_progress, success))


def _structured_group(visual_dim: int, future_dim: int) -> dict[str, object]:
    generator = torch.Generator().manual_seed(7)
    candidate_count, horizon = 4, 3
    return {
        "source": "structured",
        "observation_state": torch.randn(candidate_count, 14, generator=generator),
        "visual_features": torch.randn(candidate_count, 4, visual_dim, generator=generator),
        "task_index": torch.zeros(candidate_count, dtype=torch.long),
        "actions": torch.randn(candidate_count, horizon, 14, generator=generator),
        "action_mask": torch.ones(candidate_count, horizon, dtype=torch.bool),
        "future": torch.randn(candidate_count, horizon, future_dim, generator=generator),
        "future_mask": torch.ones(candidate_count, horizon, dtype=torch.bool),
        "labels": _labels(),
        "progress_delta": torch.tensor([0.1, -0.2, 0.0, 0.5]),
    }


def _xwam_group(visual_dim: int) -> dict[str, object]:
    generator = torch.Generator().manual_seed(9)
    candidate_count, action_horizon, future_horizon = 4, 3, 2
    return {
        "source": "xwam",
        "observation_state": torch.randn(candidate_count, 14, generator=generator),
        "current_rgb_features": torch.randn(candidate_count, 3, visual_dim, generator=generator),
        "actions": torch.randn(candidate_count, action_horizon, 14, generator=generator),
        "action_mask": torch.ones(candidate_count, action_horizon, dtype=torch.bool),
        "rgb_features": torch.randn(
            candidate_count, future_horizon, 3, visual_dim, generator=generator
        ),
        "depth_features": torch.randn(
            candidate_count, future_horizon, 3, visual_dim, generator=generator
        ),
        "depth_geometry": torch.randn(candidate_count, future_horizon, 3, 8, generator=generator),
        "predicted_proprios": torch.randn(candidate_count, future_horizon, 16, generator=generator),
        "future_mask": torch.ones(candidate_count, future_horizon, dtype=torch.bool),
        "labels": _labels(),
        "progress_delta": torch.tensor([0.1, -0.2, 0.0, 0.5]),
    }


def test_dual_source_bundle_trains_and_reloads(tmp_path: Path) -> None:
    visual_dim, future_dim = 8, 65
    structured = _Groups([_structured_group(visual_dim, future_dim)])
    xwam = _Groups([_xwam_group(visual_dim)])
    summary = train_dual_source_bundle(
        structured_train=structured,
        structured_validation=structured,
        xwam_train=xwam,
        xwam_validation=xwam,
        world_config=LearnedCoWAMConfig(
            visual_dim=visual_dim,
            camera_count=4,
            future_dim=future_dim,
            task_count=1,
            hidden_dim=16,
            dropout=0.0,
        ),
        verifier_config=DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            hidden_dim=16,
            dropout=0.0,
            independent_baseline_action_adapters=True,
        ),
        training_config=DualSourceTrainingConfig(
            seed=4,
            epochs=2,
            patience=2,
            future_contrastive_weight=0.5,
            future_contrastive_margin=0.25,
        ),
        output_dir=tmp_path / "bundle",
        device=torch.device("cpu"),
        data_contract={"heldout_used": False},
    )
    assert summary["ok"] is True
    assert summary["epochs_completed"] == 2
    checkpoint = Path(summary["checkpoint"])
    world, verifier, payload = load_dual_source_bundle(checkpoint, device=torch.device("cpu"))
    assert world.config.future_dim == future_dim
    assert verifier.config.visual_dim == visual_dim
    assert verifier.config.independent_baseline_action_adapters is True
    assert payload["data_contract"]["heldout_used"] is False
    assert payload["input_contracts"]["future_contrastive_weight"] == 0.5
    assert "structured_current_action_coordination_auprc" in summary["validation"]


def test_contrastive_permutation_and_signed_hinge() -> None:
    targets = torch.zeros(4, 8)
    targets[:, 0] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    targets[:, -1] = 1.0 - targets[:, 0]
    permutation = _contrastive_permutation(targets)
    assert permutation.tolist() == [3, 0, 1, 2]

    matched = torch.zeros_like(targets)
    matched[:, 0] = torch.tensor([-2.0, 2.0, -2.0, 2.0])
    matched[:, -1] = -matched[:, 0]
    shuffled = -matched
    good = _future_contrastive_loss(
        matched,
        shuffled,
        targets,
        targets[permutation],
        margin=0.25,
    )
    bad = _future_contrastive_loss(
        torch.zeros_like(targets),
        torch.zeros_like(targets),
        targets,
        targets[permutation],
        margin=0.25,
    )
    assert good == 0.0
    assert bad == 0.25


def test_frozen_baseline_residual_training_preserves_anchor(tmp_path: Path) -> None:
    visual_dim, future_dim = 8, 65
    structured = _Groups([_structured_group(visual_dim, future_dim)])
    xwam = _Groups([_xwam_group(visual_dim)])
    world_config = LearnedCoWAMConfig(
        visual_dim=visual_dim,
        camera_count=4,
        future_dim=future_dim,
        task_count=1,
        hidden_dim=16,
        dropout=0.0,
    )
    source_summary = train_dual_source_bundle(
        structured_train=structured,
        structured_validation=structured,
        xwam_train=xwam,
        xwam_validation=xwam,
        world_config=world_config,
        verifier_config=DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            hidden_dim=16,
            dropout=0.0,
            independent_baseline_action_adapters=True,
        ),
        training_config=DualSourceTrainingConfig(seed=11, epochs=1, patience=1),
        output_dir=tmp_path / "source",
        device=torch.device("cpu"),
        data_contract={"heldout_used": False},
    )
    source_path = Path(source_summary["checkpoint"])
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    residual_summary = train_dual_source_bundle(
        structured_train=structured,
        structured_validation=structured,
        xwam_train=xwam,
        xwam_validation=xwam,
        world_config=world_config,
        verifier_config=DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            hidden_dim=16,
            dropout=0.0,
            future_action_residual_weight=0.0,
            independent_baseline_action_adapters=True,
            method_current_residual_fusion=True,
        ),
        training_config=DualSourceTrainingConfig(
            seed=13,
            epochs=1,
            patience=1,
            current_baseline_weight=0.0,
            action_baseline_weight=0.0,
            future_contrastive_weight=1.0,
            future_contrastive_margin=0.5,
        ),
        output_dir=tmp_path / "residual",
        device=torch.device("cpu"),
        data_contract={"heldout_used": False},
        frozen_baseline_checkpoint=source_path,
        frozen_baseline_checkpoint_sha256=source_sha256,
    )
    source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
    residual_payload = torch.load(
        residual_summary["checkpoint"], map_location="cpu", weights_only=False
    )
    anchor = residual_payload["frozen_baseline_anchor"]
    assert anchor["checkpoint_sha256"] == source_sha256
    assert anchor["exact_tensor_identity"] is True
    assert anchor["post_training_exact_tensor_identity"] is True
    assert residual_payload["input_contracts"]["method_current_residual_fusion"]
    history = json.loads((tmp_path / "residual" / "training_history.json").read_text())
    assert history[0]["epoch"] == -1
    assert history[0]["stage"] == "zero_update_frozen_baseline_anchor"
    prefixes = tuple(anchor["prefixes"])
    source_state = source_payload["state_dicts"]["dual_source_verifier"]
    residual_state = residual_payload["state_dicts"]["dual_source_verifier"]
    for name, source_value in source_state.items():
        if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes):
            assert torch.equal(source_value, residual_state[name])

    fusion_summary = train_dual_source_bundle(
        structured_train=structured,
        structured_validation=structured,
        xwam_train=xwam,
        xwam_validation=xwam,
        world_config=world_config,
        verifier_config=DualSourceVerifierConfig(
            structured_dim=future_dim,
            visual_dim=visual_dim,
            hidden_dim=16,
            dropout=0.0,
            future_action_residual_weight=0.0,
            independent_baseline_action_adapters=True,
            method_current_residual_fusion=True,
            zero_initialize_future_correction_output=False,
            structured_current_fusion_weight=0.0,
            structured_future_fusion_weight=1.0,
            xwam_current_fusion_weight=1.0,
            xwam_future_fusion_weight=4.0,
        ),
        training_config=DualSourceTrainingConfig(
            seed=17,
            epochs=1,
            patience=1,
            current_baseline_weight=0.0,
            action_baseline_weight=0.0,
        ),
        output_dir=tmp_path / "fusion",
        device=torch.device("cpu"),
        data_contract={"heldout_used": False},
        frozen_baseline_checkpoint=source_path,
        frozen_baseline_checkpoint_sha256=source_sha256,
    )
    fusion_history = json.loads((tmp_path / "fusion" / "training_history.json").read_text())
    assert fusion_history[0]["stage"] == "initial_frozen_baseline_anchor"
    assert fusion_history[0]["selection_eligible"] is False
    assert fusion_summary["best_epoch"] == 0
