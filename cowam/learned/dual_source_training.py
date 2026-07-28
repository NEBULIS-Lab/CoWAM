"""Joint training for the v0.3.1 structured/X-WAM shared-head verifier."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from .dual_source import (
    DualSourceCoordinationVerifier,
    DualSourceVerifierConfig,
    structured_inference_mask,
)
from .model import LearnedCoWAMConfig, LeWorldModelCoWAM
from .training import EVENT_NAMES, status_to_event_targets

_CURRENT_BASELINE_PREFIXES = (
    "current_state",
    "current_visual",
    "current_view_identity",
    "current_fuse",
    "current_head",
    "current_actions",
    "current_source_identity",
)
_ACTION_BASELINE_PREFIXES = (
    "action_head",
    "action_only_actions",
    "action_source_identity",
)
_FROZEN_BASELINE_PREFIXES = (
    *_CURRENT_BASELINE_PREFIXES,
    *_ACTION_BASELINE_PREFIXES,
)
_UNUSED_METHOD_ACTION_PREFIXES = ("structured_actions", "xwam_actions")


@dataclass(frozen=True, slots=True)
class DualSourceTrainingConfig:
    seed: int = 20260723
    epochs: int = 120
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    world_future_weight: float = 1.0
    world_event_weight: float = 0.3
    world_progress_weight: float = 0.1
    world_sensitivity_weight: float = 0.05
    verifier_event_weight: float = 1.0
    verifier_progress_weight: float = 0.2
    verifier_ranking_weight: float = 0.1
    structured_oracle_aux_weight: float = 0.25
    current_baseline_weight: float = 0.5
    action_baseline_weight: float = 0.25
    future_contrastive_weight: float = 0.0
    future_contrastive_margin: float = 0.25
    ranking_margin: float = 0.5
    gradient_clip: float = 1.0
    patience: int = 25

    def __post_init__(self) -> None:
        if self.seed < 0 or self.epochs <= 0 or self.patience <= 0:
            raise ValueError("seed/epochs/patience violate the training contract")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning rate and weight decay must be non-negative")
        if self.gradient_clip <= 0.0 or self.ranking_margin < 0.0:
            raise ValueError("gradient clip must be positive and margin non-negative")
        if self.future_contrastive_weight < 0.0:
            raise ValueError("future_contrastive_weight must be non-negative")
        if self.future_contrastive_margin < 0.0:
            raise ValueError("future_contrastive_margin must be non-negative")


def _to_device(group: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        name: value.to(device) if torch.is_tensor(value) else value for name, value in group.items()
    }


def _pairwise_ranking_loss(
    coordination_risk: torch.Tensor,
    target: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    valid = coordination_risk[target < 0.5]
    invalid = coordination_risk[target >= 0.5]
    if valid.numel() == 0 or invalid.numel() == 0:
        return coordination_risk.new_zeros(())
    return F.relu(margin - (invalid[:, None] - valid[None, :])).mean()


def _contrastive_permutation(event_targets: torch.Tensor) -> torch.Tensor:
    if event_targets.ndim != 2 or event_targets.shape[1] != len(EVENT_NAMES):
        raise ValueError("Contrastive targets violate the event contract")
    count = event_targets.shape[0]
    if count < 2:
        return torch.arange(count, device=event_targets.device)
    primary = event_targets[:, [0, -1]]
    indices = torch.arange(count, device=event_targets.device)
    best = torch.roll(indices, shifts=1)
    best_disagreement = -1
    for shift in range(1, count):
        permutation = torch.roll(indices, shifts=shift)
        disagreement = int((primary != primary[permutation]).sum().item())
        if disagreement > best_disagreement:
            best = permutation
            best_disagreement = disagreement
    return best


def _future_contrastive_loss(
    matched_logits: torch.Tensor,
    shuffled_logits: torch.Tensor,
    event_targets: torch.Tensor,
    shuffled_targets: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    if matched_logits.shape != shuffled_logits.shape or matched_logits.shape != event_targets.shape:
        raise ValueError("Contrastive logits and targets must have identical shapes")
    event_indices = torch.tensor((0, len(EVENT_NAMES) - 1), device=matched_logits.device)
    target_delta = event_targets[:, event_indices] - shuffled_targets[:, event_indices]
    supported = target_delta.abs() > 0.5
    if not torch.any(supported):
        return matched_logits.new_zeros(())
    logit_delta = matched_logits[:, event_indices] - shuffled_logits[:, event_indices]
    signed_margin = target_delta * logit_delta
    return F.relu(margin - signed_margin)[supported].mean()


def _future_nll(
    predicted: torch.Tensor,
    log_variance: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    loss = 0.5 * (torch.exp(-log_variance) * (predicted - target).square() + log_variance)
    expanded_mask = mask[..., None].to(loss.dtype)
    denominator = expanded_mask.sum().clamp_min(1.0) * predicted.shape[-1]
    return (loss * expanded_mask).sum() / denominator


def _sensitivity_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if predicted.shape[0] < 2:
        return predicted.new_zeros(())
    predicted_distance = torch.pdist((predicted * mask[..., None]).flatten(1))
    target_distance = torch.pdist((target * mask[..., None]).flatten(1))
    predicted_distance = predicted_distance / predicted_distance.mean().clamp_min(1e-6)
    target_distance = target_distance / target_distance.mean().clamp_min(1e-6)
    return F.mse_loss(predicted_distance, target_distance)


def _head_loss(
    output: Mapping[str, torch.Tensor],
    event_targets: torch.Tensor,
    progress_target: torch.Tensor,
    pos_weight: torch.Tensor,
    config: DualSourceTrainingConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    event = F.binary_cross_entropy_with_logits(
        output["event_logits"], event_targets, pos_weight=pos_weight
    )
    progress = F.mse_loss(output["progress_delta"], progress_target)
    ranking = _pairwise_ranking_loss(
        output["event_logits"][:, 0],
        event_targets[:, 0],
        margin=config.ranking_margin,
    )
    total = (
        config.verifier_event_weight * event
        + config.verifier_progress_weight * progress
        + config.verifier_ranking_weight * ranking
    )
    return total, {"event": event, "progress": progress, "ranking": ranking}


def _collect_pos_weight(datasets: Sequence[Any]) -> torch.Tensor:
    targets = []
    for dataset in datasets:
        for index in range(len(dataset)):
            targets.append(status_to_event_targets(dataset[index]["labels"]))
    stacked = torch.cat(targets)
    positive = stacked.sum(dim=0)
    negative = stacked.shape[0] - positive
    weight = negative / positive.clamp_min(1.0)
    weight[positive == 0] = 1.0
    return weight.clamp(0.25, 30.0)


def _fast_current_features(group: Mapping[str, Any]) -> torch.Tensor:
    features = group["visual_features"]
    if features.ndim != 3 or features.shape[1] != 4:
        raise ValueError("Structured groups must preserve front/head/left/right features")
    return features[:, 1:]


def _world_forward(
    world_model: LeWorldModelCoWAM,
    group: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    return world_model(
        group["observation_state"],
        group["visual_features"],
        group["task_index"],
        group["actions"],
        group["action_mask"],
    )


def _auprc(targets: list[np.ndarray], scores: list[np.ndarray]) -> float:
    target = np.concatenate(targets)
    score = np.concatenate(scores)
    if len(np.unique(target)) < 2:
        return 0.0
    return float(average_precision_score(target, score))


def _state_subset(
    module: torch.nn.Module,
    prefixes: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    return {
        name: copy.deepcopy(value)
        for name, value in module.state_dict().items()
        if name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes)
    }


def _matches_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _install_frozen_baselines(
    verifier: DualSourceCoordinationVerifier,
    checkpoint_path: Path,
    *,
    expected_sha256: str | None,
) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    actual_sha256 = _sha256(checkpoint_path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError("Frozen baseline checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema_version") != "0.3.1":
        raise ValueError("Frozen baseline checkpoint is not v0.3.1")
    source_config = DualSourceVerifierConfig(**checkpoint["verifier_config"])
    if not source_config.independent_baseline_action_adapters:
        raise ValueError("Frozen baseline checkpoint lacks independent adapters")
    for name in (
        "state_dim",
        "action_dim",
        "agent_action_dim",
        "visual_dim",
        "xwam_view_count",
        "label_dim",
        "hidden_dim",
        "max_action_horizon",
    ):
        if getattr(source_config, name) != getattr(verifier.config, name):
            raise ValueError(f"Frozen baseline config mismatch for {name}")
    source_state = checkpoint["state_dicts"]["dual_source_verifier"]
    target_state = verifier.state_dict()
    expected_names = {
        name for name in target_state if _matches_prefix(name, _FROZEN_BASELINE_PREFIXES)
    }
    missing = sorted(expected_names - set(source_state))
    if missing:
        raise ValueError(f"Frozen baseline checkpoint is missing tensors: {missing}")
    for name in expected_names:
        source_value = source_state[name]
        if source_value.shape != target_state[name].shape:
            raise ValueError(f"Frozen baseline tensor shape mismatch for {name}")
        target_state[name] = source_value.detach().clone()
    verifier.load_state_dict(target_state, strict=True)
    installed_state = verifier.state_dict()
    exact = all(
        torch.equal(installed_state[name].cpu(), source_state[name].cpu())
        for name in expected_names
    )
    if not exact:
        raise RuntimeError("Frozen baseline tensor import was not exact")
    frozen_parameter_count = 0
    for name, parameter in verifier.named_parameters():
        if _matches_prefix(
            name,
            (*_FROZEN_BASELINE_PREFIXES, *_UNUSED_METHOD_ACTION_PREFIXES),
        ):
            parameter.requires_grad_(False)
            frozen_parameter_count += parameter.numel()
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": actual_sha256,
        "source_best_current_baseline_epoch": checkpoint.get("best_current_baseline_epoch"),
        "source_best_action_baseline_epoch": checkpoint.get("best_action_baseline_epoch"),
        "prefixes": list(_FROZEN_BASELINE_PREFIXES),
        "imported_tensor_count": len(expected_names),
        "frozen_parameter_count": frozen_parameter_count,
        "exact_tensor_identity": exact,
    }


def _set_frozen_baselines_eval(verifier: DualSourceCoordinationVerifier) -> None:
    for name in (
        "current_state",
        "current_visual",
        "current_fuse",
        "current_head",
        "current_actions",
        "action_head",
        "action_only_actions",
        "structured_actions",
        "xwam_actions",
    ):
        module = getattr(verifier, name, None)
        if module is not None:
            module.eval()


def _validation_selection_key(
    validation: Mapping[str, float],
    *,
    residual_fusion: bool,
) -> tuple[float, ...]:
    if residual_fusion:
        gains = (
            validation["structured_coordination_auprc"]
            - validation["structured_current_action_coordination_auprc"],
            validation["xwam_coordination_auprc"]
            - validation["xwam_current_action_coordination_auprc"],
        )
        return (
            min(gains),
            0.5 * sum(gains),
            validation["mean_future_coordination_auprc"],
        )
    return (
        validation["mean_future_coordination_auprc"] - 1e-4 * validation["structured_future_mse"],
    )


@torch.inference_mode()
def validate_dual_source_models(
    *,
    world_model: LeWorldModelCoWAM,
    verifier: DualSourceCoordinationVerifier,
    structured_dataset: Any,
    xwam_dataset: Any,
    device: torch.device,
) -> dict[str, float]:
    world_model.eval()
    verifier.eval()
    structured_targets: list[np.ndarray] = []
    structured_scores: list[np.ndarray] = []
    structured_current_scores: list[np.ndarray] = []
    structured_action_scores: list[np.ndarray] = []
    xwam_targets: list[np.ndarray] = []
    xwam_scores: list[np.ndarray] = []
    xwam_current_scores: list[np.ndarray] = []
    xwam_action_scores: list[np.ndarray] = []
    current_targets: list[np.ndarray] = []
    current_scores: list[np.ndarray] = []
    future_mse = []
    for index in range(len(structured_dataset)):
        group = _to_device(structured_dataset[index], device)
        target = status_to_event_targets(group["labels"])
        world = _world_forward(world_model, group)
        prediction_mask = structured_inference_mask(
            group["action_mask"], world["future"]
        )
        future_output = verifier.forward_structured(
            world["future"],
            prediction_mask,
            group["actions"],
            group["action_mask"],
        )
        current = verifier.forward_current_action(
            group["observation_state"],
            _fast_current_features(group),
            group["actions"],
            group["action_mask"],
            source="structured",
        )
        output = verifier.combine_with_current(future_output, current, source="structured")
        action = verifier.forward_action_only(
            group["actions"], group["action_mask"], source="structured"
        )
        structured_targets.append(target[:, 0].cpu().numpy())
        structured_scores.append(output["event_logits"][:, 0].sigmoid().cpu().numpy())
        structured_current_scores.append(current["event_logits"][:, 0].sigmoid().cpu().numpy())
        structured_action_scores.append(action["event_logits"][:, 0].sigmoid().cpu().numpy())
        current_targets.append(target[:, 0].cpu().numpy())
        current_scores.append(current["event_logits"][:, 0].sigmoid().cpu().numpy())
        mask = group["future_mask"][..., None]
        denominator = mask.sum().clamp_min(1) * world["future"].shape[-1]
        future_mse.append(
            float(((world["future"] - group["future"]).square() * mask).sum() / denominator)
        )
    for index in range(len(xwam_dataset)):
        group = _to_device(xwam_dataset[index], device)
        target = status_to_event_targets(group["labels"])
        future_output = verifier.forward_xwam(
            group["rgb_features"],
            group["depth_features"],
            group["depth_geometry"],
            group["predicted_proprios"],
            group["future_mask"],
            group["actions"],
            group["action_mask"],
        )
        current = verifier.forward_current_action(
            group["observation_state"],
            group["current_rgb_features"],
            group["actions"],
            group["action_mask"],
            source="xwam",
        )
        output = verifier.combine_with_current(future_output, current, source="xwam")
        action = verifier.forward_action_only(group["actions"], group["action_mask"], source="xwam")
        xwam_targets.append(target[:, 0].cpu().numpy())
        xwam_scores.append(output["event_logits"][:, 0].sigmoid().cpu().numpy())
        xwam_current_scores.append(current["event_logits"][:, 0].sigmoid().cpu().numpy())
        xwam_action_scores.append(action["event_logits"][:, 0].sigmoid().cpu().numpy())
        current_targets.append(target[:, 0].cpu().numpy())
        current_scores.append(current["event_logits"][:, 0].sigmoid().cpu().numpy())
    structured_auprc = _auprc(structured_targets, structured_scores)
    xwam_auprc = _auprc(xwam_targets, xwam_scores)
    return {
        "structured_coordination_auprc": structured_auprc,
        "xwam_coordination_auprc": xwam_auprc,
        "mean_future_coordination_auprc": 0.5 * (structured_auprc + xwam_auprc),
        "structured_current_action_coordination_auprc": _auprc(
            structured_targets, structured_current_scores
        ),
        "xwam_current_action_coordination_auprc": _auprc(xwam_targets, xwam_current_scores),
        "structured_action_only_coordination_auprc": _auprc(
            structured_targets, structured_action_scores
        ),
        "xwam_action_only_coordination_auprc": _auprc(xwam_targets, xwam_action_scores),
        "current_action_coordination_auprc": _auprc(current_targets, current_scores),
        "structured_future_mse": float(np.mean(future_mse)),
    }


def train_dual_source_bundle(
    *,
    structured_train: Any,
    structured_validation: Any,
    xwam_train: Any,
    xwam_validation: Any,
    world_config: LearnedCoWAMConfig,
    verifier_config: DualSourceVerifierConfig,
    training_config: DualSourceTrainingConfig,
    output_dir: Path,
    device: torch.device,
    data_contract: Mapping[str, Any],
    frozen_baseline_checkpoint: Path | None = None,
    frozen_baseline_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Fit one task-agnostic world predictor and one dual-source shared head."""
    random.seed(training_config.seed)
    np.random.seed(training_config.seed)
    torch.manual_seed(training_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(training_config.seed)
    if world_config.future_dim != verifier_config.structured_dim:
        raise ValueError("World future and structured adapter dimensions must match")
    if world_config.visual_dim != verifier_config.visual_dim:
        raise ValueError("World and verifier visual dimensions must match")
    if world_config.task_count != 1:
        raise ValueError("v0.3.1 requires one shared task-agnostic world-model index")
    residual_fusion = verifier_config.method_current_residual_fusion
    if residual_fusion:
        if not verifier_config.independent_baseline_action_adapters:
            raise ValueError("Residual fusion requires independent baseline adapters")
        if verifier_config.future_action_residual_weight != 0.0:
            raise ValueError("Residual fusion requires a zero direct-action residual")
        if frozen_baseline_checkpoint is None:
            raise ValueError("Residual fusion requires a frozen baseline checkpoint")
        if (
            training_config.current_baseline_weight != 0.0
            or training_config.action_baseline_weight != 0.0
        ):
            raise ValueError("Frozen baseline loss weights must be zero")
    elif frozen_baseline_checkpoint is not None:
        raise ValueError("A frozen baseline checkpoint requires residual fusion")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    world_model = LeWorldModelCoWAM(world_config).to(device)
    verifier = DualSourceCoordinationVerifier(verifier_config).to(device)
    baseline_anchor = None
    if frozen_baseline_checkpoint is not None:
        baseline_anchor = _install_frozen_baselines(
            verifier,
            frozen_baseline_checkpoint,
            expected_sha256=frozen_baseline_checkpoint_sha256,
        )
    parameters = [
        parameter
        for parameter in (*world_model.parameters(), *verifier.parameters())
        if parameter.requires_grad
    ]
    if not parameters:
        raise RuntimeError("Dual-source training has no trainable parameters")
    optimizer = torch.optim.AdamW(
        parameters,
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    pos_weight = _collect_pos_weight((structured_train, xwam_train)).to(device)
    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_selection_key: tuple[float, ...] | None = None
    best_epoch = -1
    best_states: dict[str, dict[str, torch.Tensor]] | None = None
    best_current_baseline_score = -float("inf")
    best_current_baseline_epoch = -1
    best_current_baseline_state: dict[str, torch.Tensor] | None = None
    best_action_baseline_score = -float("inf")
    best_action_baseline_epoch = -1
    best_action_baseline_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    if residual_fusion:
        initial_validation = validate_dual_source_models(
            world_model=world_model,
            verifier=verifier,
            structured_dataset=structured_validation,
            xwam_dataset=xwam_validation,
            device=device,
        )
        initial_selection_key = _validation_selection_key(initial_validation, residual_fusion=True)
        initial_selection_eligible = verifier_config.zero_initialize_future_correction_output
        if initial_selection_eligible:
            best_selection_key = initial_selection_key
            best_score = best_selection_key[0]
            best_states = {
                "world_model": copy.deepcopy(world_model.state_dict()),
                "dual_source_verifier": copy.deepcopy(verifier.state_dict()),
            }
        best_current_baseline_score = 0.5 * (
            initial_validation["structured_current_action_coordination_auprc"]
            + initial_validation["xwam_current_action_coordination_auprc"]
        )
        best_action_baseline_score = 0.5 * (
            initial_validation["structured_action_only_coordination_auprc"]
            + initial_validation["xwam_action_only_coordination_auprc"]
        )
        best_current_baseline_epoch = -1
        best_action_baseline_epoch = -1
        best_current_baseline_state = _state_subset(verifier, _CURRENT_BASELINE_PREFIXES)
        best_action_baseline_state = _state_subset(verifier, _ACTION_BASELINE_PREFIXES)
        history.append(
            {
                "epoch": -1,
                "stage": (
                    "zero_update_frozen_baseline_anchor"
                    if verifier_config.zero_initialize_future_correction_output
                    else "initial_frozen_baseline_anchor"
                ),
                **{f"validation_{name}": value for name, value in initial_validation.items()},
                "validation_selection_key": list(initial_selection_key),
                "selection_eligible": initial_selection_eligible,
            }
        )

    for epoch in range(training_config.epochs):
        world_model.train()
        verifier.train()
        if residual_fusion:
            _set_frozen_baselines_eval(verifier)
        schedule = [
            *(("structured", index) for index in range(len(structured_train))),
            *(("xwam", index) for index in range(len(xwam_train))),
        ]
        random.Random(training_config.seed + epoch).shuffle(schedule)
        running: dict[str, list[float]] = {
            "total": [],
            "world": [],
            "future_head": [],
            "future_contrastive": [],
            "current": [],
            "action": [],
        }
        for source, index in schedule:
            dataset = structured_train if source == "structured" else xwam_train
            group = _to_device(dataset[index], device)
            targets = status_to_event_targets(group["labels"])
            contrastive_permutation = _contrastive_permutation(targets)
            optimizer.zero_grad(set_to_none=True)
            if source == "structured":
                world = _world_forward(world_model, group)
                prediction_mask = structured_inference_mask(
                    group["action_mask"], world["future"]
                )
                future_nll = _future_nll(
                    world["future"],
                    world["future_log_variance"],
                    group["future"],
                    group["future_mask"],
                )
                world_event = F.binary_cross_entropy_with_logits(
                    world["event_logits"], targets, pos_weight=pos_weight
                )
                world_progress = F.mse_loss(world["progress_delta"], group["progress_delta"])
                sensitivity = _sensitivity_loss(
                    world["future"], group["future"], group["future_mask"]
                )
                world_loss = (
                    training_config.world_future_weight * future_nll
                    + training_config.world_event_weight * world_event
                    + training_config.world_progress_weight * world_progress
                    + training_config.world_sensitivity_weight * sensitivity
                )
                future_output = verifier.forward_structured(
                    world["future"],
                    prediction_mask,
                    group["actions"],
                    group["action_mask"],
                )
                shuffled_output = verifier.forward_structured(
                    world["future"][contrastive_permutation],
                    prediction_mask[contrastive_permutation],
                    group["actions"],
                    group["action_mask"],
                )
                oracle_aux = verifier.forward_structured(
                    group["future"],
                    group["future_mask"],
                    group["actions"],
                    group["action_mask"],
                )
                current_features = _fast_current_features(group)
            else:
                world_loss = group["actions"].new_zeros(())
                future_output = verifier.forward_xwam(
                    group["rgb_features"],
                    group["depth_features"],
                    group["depth_geometry"],
                    group["predicted_proprios"],
                    group["future_mask"],
                    group["actions"],
                    group["action_mask"],
                )
                shuffled_output = verifier.forward_xwam(
                    group["rgb_features"][contrastive_permutation],
                    group["depth_features"][contrastive_permutation],
                    group["depth_geometry"][contrastive_permutation],
                    group["predicted_proprios"][contrastive_permutation],
                    group["future_mask"][contrastive_permutation],
                    group["actions"],
                    group["action_mask"],
                )
                oracle_aux = None
                current_features = group["current_rgb_features"]
            current = verifier.forward_current_action(
                group["observation_state"],
                current_features,
                group["actions"],
                group["action_mask"],
                source=source,
            )
            future_output = verifier.combine_with_current(future_output, current, source=source)
            shuffled_output = verifier.combine_with_current(shuffled_output, current, source=source)
            if oracle_aux is not None:
                oracle_aux = verifier.combine_with_current(oracle_aux, current, source=source)
            future_loss, _ = _head_loss(
                future_output,
                targets,
                group["progress_delta"],
                pos_weight,
                training_config,
            )
            future_contrastive = _future_contrastive_loss(
                future_output["event_logits"],
                shuffled_output["event_logits"],
                targets,
                targets[contrastive_permutation],
                margin=training_config.future_contrastive_margin,
            )
            if oracle_aux is not None:
                oracle_loss, _ = _head_loss(
                    oracle_aux,
                    targets,
                    group["progress_delta"],
                    pos_weight,
                    training_config,
                )
                future_loss = (
                    future_loss + training_config.structured_oracle_aux_weight * oracle_loss
                )
            current_loss, _ = _head_loss(
                current,
                targets,
                group["progress_delta"],
                pos_weight,
                training_config,
            )
            action = verifier.forward_action_only(
                group["actions"], group["action_mask"], source=source
            )
            action_loss, _ = _head_loss(
                action,
                targets,
                group["progress_delta"],
                pos_weight,
                training_config,
            )
            total = (
                world_loss
                + future_loss
                + training_config.future_contrastive_weight * future_contrastive
                + training_config.current_baseline_weight * current_loss
                + training_config.action_baseline_weight * action_loss
            )
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, training_config.gradient_clip)
            optimizer.step()
            running["total"].append(float(total.detach()))
            running["world"].append(float(world_loss.detach()))
            running["future_head"].append(float(future_loss.detach()))
            running["future_contrastive"].append(float(future_contrastive.detach()))
            running["current"].append(float(current_loss.detach()))
            running["action"].append(float(action_loss.detach()))

        validation = validate_dual_source_models(
            world_model=world_model,
            verifier=verifier,
            structured_dataset=structured_validation,
            xwam_dataset=xwam_validation,
            device=device,
        )
        selection_key = _validation_selection_key(validation, residual_fusion=residual_fusion)
        row = {
            "epoch": epoch,
            **{f"train_{name}_loss": float(np.mean(values)) for name, values in running.items()},
            **{f"validation_{name}": value for name, value in validation.items()},
            "validation_selection_key": list(selection_key),
        }
        history.append(row)
        if verifier_config.independent_baseline_action_adapters and not residual_fusion:
            current_score = 0.5 * (
                validation["structured_current_action_coordination_auprc"]
                + validation["xwam_current_action_coordination_auprc"]
            )
            if current_score > best_current_baseline_score:
                best_current_baseline_score = current_score
                best_current_baseline_epoch = epoch
                best_current_baseline_state = _state_subset(
                    verifier,
                    (
                        "current_state",
                        "current_visual",
                        "current_view_identity",
                        "current_fuse",
                        "current_head",
                        "current_actions",
                        "current_source_identity",
                    ),
                )
            action_score = 0.5 * (
                validation["structured_action_only_coordination_auprc"]
                + validation["xwam_action_only_coordination_auprc"]
            )
            if action_score > best_action_baseline_score:
                best_action_baseline_score = action_score
                best_action_baseline_epoch = epoch
                best_action_baseline_state = _state_subset(
                    verifier,
                    (
                        "action_head",
                        "action_only_actions",
                        "action_source_identity",
                    ),
                )
        if best_selection_key is None or selection_key > best_selection_key:
            best_selection_key = selection_key
            best_score = selection_key[0]
            best_epoch = epoch
            best_states = {
                "world_model": copy.deepcopy(world_model.state_dict()),
                "dual_source_verifier": copy.deepcopy(verifier.state_dict()),
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(json.dumps(row), flush=True)
        if stale_epochs >= training_config.patience:
            break
    if best_states is None:
        raise RuntimeError("Dual-source training did not produce a checkpoint")
    world_model.load_state_dict(best_states["world_model"])
    verifier.load_state_dict(best_states["dual_source_verifier"])
    if verifier_config.independent_baseline_action_adapters:
        if best_current_baseline_state is None or best_action_baseline_state is None:
            raise RuntimeError("Independent baselines did not produce checkpoints")
        combined_state = verifier.state_dict()
        combined_state.update(best_current_baseline_state)
        combined_state.update(best_action_baseline_state)
        verifier.load_state_dict(combined_state)
        best_states["dual_source_verifier"] = copy.deepcopy(verifier.state_dict())
    if baseline_anchor is not None:
        source_checkpoint = torch.load(
            baseline_anchor["checkpoint"], map_location="cpu", weights_only=False
        )
        source_state = source_checkpoint["state_dicts"]["dual_source_verifier"]
        final_state = verifier.state_dict()
        exact_after_training = all(
            torch.equal(final_state[name].cpu(), source_state[name].cpu())
            for name in final_state
            if _matches_prefix(name, _FROZEN_BASELINE_PREFIXES)
        )
        baseline_anchor["post_training_exact_tensor_identity"] = exact_after_training
        if not exact_after_training:
            raise RuntimeError("Frozen baseline tensors changed during training")
    final_validation = validate_dual_source_models(
        world_model=world_model,
        verifier=verifier,
        structured_dataset=structured_validation,
        xwam_dataset=xwam_validation,
        device=device,
    )
    checkpoint = {
        "schema_version": "0.3.1",
        "experiment_id": "Learned-CoWAM-dual-source-training",
        "world_model_config": world_config.to_dict(),
        "verifier_config": verifier_config.to_dict(),
        "training_config": asdict(training_config),
        "event_names": EVENT_NAMES,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_selection_key": (
            list(best_selection_key) if best_selection_key is not None else None
        ),
        "best_current_baseline_epoch": (
            best_current_baseline_epoch
            if verifier_config.independent_baseline_action_adapters
            else None
        ),
        "best_current_baseline_score": (
            best_current_baseline_score
            if verifier_config.independent_baseline_action_adapters
            else None
        ),
        "best_action_baseline_epoch": (
            best_action_baseline_epoch
            if verifier_config.independent_baseline_action_adapters
            else None
        ),
        "best_action_baseline_score": (
            best_action_baseline_score
            if verifier_config.independent_baseline_action_adapters
            else None
        ),
        "validation": final_validation,
        "pos_weight": pos_weight.cpu(),
        "data_contract": dict(data_contract),
        "frozen_baseline_anchor": baseline_anchor,
        "input_contracts": {
            "structured": "predicted_65d_future+qpos14_action",
            "xwam": "paired_rgb_depth_geometry_proprio_future+relative_ee14_action",
            "current_action": "current_qpos14+three_view_rgb+source_action",
            "execution": "candidate_id_paired_absolute_ee16_for_xwam_only",
            "task_index": "shared_zero_no_task_embedding_transfer",
            "future_action_residual_weight": verifier_config.future_action_residual_weight,
            "independent_baseline_action_adapters": (
                verifier_config.independent_baseline_action_adapters
            ),
            "method_current_residual_fusion": (verifier_config.method_current_residual_fusion),
            "zero_initialize_future_correction_output": (
                verifier_config.zero_initialize_future_correction_output
            ),
            "structured_current_fusion_weight": (verifier_config.structured_current_fusion_weight),
            "structured_future_fusion_weight": (verifier_config.structured_future_fusion_weight),
            "xwam_current_fusion_weight": verifier_config.xwam_current_fusion_weight,
            "xwam_future_fusion_weight": verifier_config.xwam_future_fusion_weight,
            "future_contrastive_weight": training_config.future_contrastive_weight,
            "future_contrastive_margin": training_config.future_contrastive_margin,
        },
        "state_dicts": best_states,
    }
    checkpoint_path = output_dir / "learned_cowam_dual_source.pt"
    temporary = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "schema_version": "0.3.1",
        "experiment_id": "Learned-CoWAM-dual-source-training",
        "training_seed": training_config.seed,
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_selection_key": (
            list(best_selection_key) if best_selection_key is not None else None
        ),
        "epochs_completed": sum(int(row["epoch"] >= 0) for row in history),
        "structured_train_groups": len(structured_train),
        "structured_validation_groups": len(structured_validation),
        "xwam_train_groups": len(xwam_train),
        "xwam_validation_groups": len(xwam_validation),
        "validation": final_validation,
        "frozen_baseline_anchor": baseline_anchor,
        "event_names": list(EVENT_NAMES),
        "ok": True,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def load_dual_source_bundle(
    checkpoint_path: Path,
    *,
    device: torch.device,
) -> tuple[LeWorldModelCoWAM, DualSourceCoordinationVerifier, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path.expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint.get("schema_version") != "0.3.1":
        raise ValueError("Not a v0.3.1 dual-source checkpoint")
    world = LeWorldModelCoWAM(LearnedCoWAMConfig(**checkpoint["world_model_config"]))
    verifier = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(**checkpoint["verifier_config"])
    )
    world.load_state_dict(checkpoint["state_dicts"]["world_model"], strict=True)
    verifier.load_state_dict(checkpoint["state_dicts"]["dual_source_verifier"], strict=True)
    world.to(device).eval()
    verifier.to(device).eval()
    return world, verifier, checkpoint
