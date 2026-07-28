"""Training loop for the Learned-CoWAM predictor and verifier baselines."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from .dataset import CounterfactualGroupDataset
from .model import (
    ActionOnlyVerifier,
    CurrentOnlyVerifier,
    FutureVerifier,
    LearnedCoWAMConfig,
    LeWorldModelCoWAM,
)

EVENT_NAMES = (
    "coordination_failure",
    "collision",
    "synchronization_failure",
    "object_consistency_failure",
    "role_failure",
    "irrecoverable",
    "no_progress",
    "task_success",
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 20260722
    epochs: int = 120
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    future_weight: float = 1.0
    event_weight: float = 0.3
    progress_weight: float = 0.1
    ranking_weight: float = 0.1
    sensitivity_weight: float = 0.05
    ranking_margin: float = 0.5
    gradient_clip: float = 1.0
    patience: int = 25


def status_to_event_targets(status: torch.Tensor) -> torch.Tensor:
    if status.ndim != 2 or status.shape[1] != len(EVENT_NAMES):
        raise ValueError(f"Expected status [batch, {len(EVENT_NAMES)}]")
    targets = 1.0 - status
    targets = targets.clone()
    targets[:, -1] = status[:, -1]
    return targets


def _to_device(group: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in group.items()
    }


def _pairwise_ranking_loss(
    coordination_risk: torch.Tensor,
    targets: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    positive = coordination_risk[targets < 0.5]
    negative = coordination_risk[targets >= 0.5]
    if positive.numel() == 0 or negative.numel() == 0:
        return coordination_risk.new_zeros(())
    return F.relu(margin - (negative[:, None] - positive[None, :])).mean()


def _sensitivity_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if predicted.shape[0] < 2:
        return predicted.new_zeros(())
    masked_prediction = predicted * mask[..., None]
    masked_target = target * mask[..., None]
    prediction_distance = torch.pdist(masked_prediction.flatten(1))
    target_distance = torch.pdist(masked_target.flatten(1))
    prediction_distance = prediction_distance / prediction_distance.mean().clamp_min(1e-6)
    target_distance = target_distance / target_distance.mean().clamp_min(1e-6)
    return F.mse_loss(prediction_distance, target_distance)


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


def _collect_pos_weight(dataset: CounterfactualGroupDataset) -> torch.Tensor:
    targets = torch.cat(
        [status_to_event_targets(dataset[index]["labels"]) for index in range(len(dataset))]
    )
    positive = targets.sum(dim=0)
    negative = targets.shape[0] - positive
    weight = negative / positive.clamp_min(1.0)
    weight[positive == 0] = 1.0
    return weight.clamp(0.25, 30.0)


def _validation_score(
    world_model: LeWorldModelCoWAM,
    learned_verifier: FutureVerifier,
    dataset: CounterfactualGroupDataset,
    device: torch.device,
) -> tuple[float, float]:
    world_model.eval()
    learned_verifier.eval()
    targets: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    future_losses: list[float] = []
    with torch.inference_mode():
        for raw_group in dataset:
            group = _to_device(raw_group, device)
            output = world_model(
                group["observation_state"],
                group["visual_features"],
                group["task_index"],
                group["actions"],
                group["action_mask"],
            )
            logits = learned_verifier(
                output["future"],
                group["future_mask"],
                group["actions"],
                group["task_index"],
            )
            event_targets = status_to_event_targets(group["labels"])
            targets.append(event_targets[:, 0].cpu().numpy())
            scores.append(logits[:, 0].sigmoid().cpu().numpy())
            mask = group["future_mask"][..., None]
            squared_error = (output["future"] - group["future"]).square() * mask
            denominator = mask.sum().clamp_min(1) * output["future"].shape[-1]
            future_losses.append(float(squared_error.sum() / denominator))
    target = np.concatenate(targets)
    score = np.concatenate(scores)
    auprc = float(average_precision_score(target, score)) if len(np.unique(target)) > 1 else 0.0
    return auprc, float(np.mean(future_losses))


def train_model_bundle(
    *,
    train_dataset: CounterfactualGroupDataset,
    validation_dataset: CounterfactualGroupDataset,
    model_config: LearnedCoWAMConfig,
    training_config: TrainingConfig,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    random.seed(training_config.seed)
    np.random.seed(training_config.seed)
    torch.manual_seed(training_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(training_config.seed)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, torch.nn.Module] = {
        "world_model": LeWorldModelCoWAM(model_config).to(device),
        "learned_verifier": FutureVerifier(model_config, use_action=False).to(device),
        "oracle_verifier": FutureVerifier(model_config, use_action=False).to(device),
        "future_action_verifier": FutureVerifier(model_config, use_action=True).to(device),
        "current_verifier": CurrentOnlyVerifier(model_config).to(device),
        "action_verifier": ActionOnlyVerifier(model_config).to(device),
    }
    world_model = models["world_model"]
    learned_verifier = models["learned_verifier"]
    world_optimizer = torch.optim.AdamW(
        world_model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    verifier_parameters = [
        parameter
        for name, model in models.items()
        if name != "world_model"
        for parameter in model.parameters()
    ]
    verifier_optimizer = torch.optim.AdamW(
        verifier_parameters,
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    pos_weight = _collect_pos_weight(train_dataset).to(device)
    history: list[dict[str, float | int]] = []
    best_score = -float("inf")
    best_epoch = -1
    best_states: dict[str, dict[str, torch.Tensor]] | None = None
    stale_epochs = 0

    for epoch in range(training_config.epochs):
        for model in models.values():
            model.train()
        order = torch.randperm(len(train_dataset)).tolist()
        running: dict[str, list[float]] = {
            "world": [],
            "future": [],
            "events": [],
            "verifiers": [],
        }
        for index in order:
            group = _to_device(train_dataset[index], device)
            event_targets = status_to_event_targets(group["labels"])

            world_optimizer.zero_grad(set_to_none=True)
            output = world_model(
                group["observation_state"],
                group["visual_features"],
                group["task_index"],
                group["actions"],
                group["action_mask"],
            )
            future_loss = _future_nll(
                output["future"],
                output["future_log_variance"],
                group["future"],
                group["future_mask"],
            )
            event_loss = F.binary_cross_entropy_with_logits(
                output["event_logits"], event_targets, pos_weight=pos_weight
            )
            progress_loss = F.mse_loss(output["progress_delta"], group["progress_delta"])
            ranking_loss = _pairwise_ranking_loss(
                output["event_logits"][:, 0],
                event_targets[:, 0],
                margin=training_config.ranking_margin,
            )
            sensitivity_loss = _sensitivity_loss(
                output["future"], group["future"], group["future_mask"]
            )
            world_loss = (
                training_config.future_weight * future_loss
                + training_config.event_weight * event_loss
                + training_config.progress_weight * progress_loss
                + training_config.ranking_weight * ranking_loss
                + training_config.sensitivity_weight * sensitivity_loss
            )
            world_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                world_model.parameters(), training_config.gradient_clip
            )
            world_optimizer.step()

            verifier_optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                predicted_future = world_model(
                    group["observation_state"],
                    group["visual_features"],
                    group["task_index"],
                    group["actions"],
                    group["action_mask"],
                )["future"]
            logits = {
                "learned": learned_verifier(
                    predicted_future,
                    group["future_mask"],
                    group["actions"],
                    group["task_index"],
                ),
                "oracle": models["oracle_verifier"](
                    group["future"],
                    group["future_mask"],
                    group["actions"],
                    group["task_index"],
                ),
                "future_action": models["future_action_verifier"](
                    predicted_future,
                    group["future_mask"],
                    group["actions"],
                    group["task_index"],
                ),
                "current": models["current_verifier"](
                    group["observation_state"],
                    group["visual_features"],
                    group["task_index"],
                    group["actions"],
                    group["action_mask"],
                ),
                "action": models["action_verifier"](
                    group["observation_state"],
                    group["visual_features"],
                    group["task_index"],
                    group["actions"],
                    group["action_mask"],
                ),
            }
            verifier_loss = sum(
                F.binary_cross_entropy_with_logits(
                    value, event_targets, pos_weight=pos_weight
                )
                + training_config.ranking_weight
                * _pairwise_ranking_loss(
                    value[:, 0],
                    event_targets[:, 0],
                    margin=training_config.ranking_margin,
                )
                for value in logits.values()
            )
            verifier_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                verifier_parameters, training_config.gradient_clip
            )
            verifier_optimizer.step()
            running["world"].append(float(world_loss.detach()))
            running["future"].append(float(future_loss.detach()))
            running["events"].append(float(event_loss.detach()))
            running["verifiers"].append(float(verifier_loss.detach()))

        validation_auprc, validation_future_mse = _validation_score(
            world_model, learned_verifier, validation_dataset, device
        )
        epoch_row: dict[str, float | int] = {
            "epoch": epoch,
            "world_loss": float(np.mean(running["world"])),
            "future_loss": float(np.mean(running["future"])),
            "event_loss": float(np.mean(running["events"])),
            "verifier_loss": float(np.mean(running["verifiers"])),
            "validation_coordination_auprc": validation_auprc,
            "validation_future_mse": validation_future_mse,
        }
        history.append(epoch_row)
        score = validation_auprc - 1e-4 * validation_future_mse
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_states = {
                name: copy.deepcopy(model.state_dict()) for name, model in models.items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(json.dumps(epoch_row), flush=True)
        if stale_epochs >= training_config.patience:
            break

    if best_states is None:
        raise RuntimeError("Training did not produce a checkpoint")
    for name, model in models.items():
        model.load_state_dict(best_states[name])
    checkpoint = {
        "schema_version": "0.2.0",
        "model_config": model_config.to_dict(),
        "training_config": asdict(training_config),
        "event_names": EVENT_NAMES,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "pos_weight": pos_weight.cpu(),
        "verifier_input_contracts": {
            "learned_verifier": "predicted_future+task",
            "oracle_verifier": "oracle_future+task",
            "future_action_verifier": "predicted_future+joint_action+task",
            "current_verifier": "current_observation+joint_action+task",
            "action_verifier": "joint_action",
        },
        "state_dicts": best_states,
    }
    checkpoint_path = output_dir / "learned_cowam.pt"
    temporary = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "epochs_completed": len(history),
        "train_group_count": len(train_dataset),
        "validation_group_count": len(validation_dataset),
        "event_names": EVENT_NAMES,
        "pos_weight": pos_weight.cpu().tolist(),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def load_model_bundle(
    checkpoint_path: Path,
    *,
    device: torch.device,
) -> tuple[LearnedCoWAMConfig, dict[str, torch.nn.Module], dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = LearnedCoWAMConfig(**checkpoint["model_config"])
    state_dicts = checkpoint["state_dicts"]
    contracts = checkpoint.get("verifier_input_contracts", {})
    legacy_action_input = not contracts
    models: dict[str, torch.nn.Module] = {
        "world_model": LeWorldModelCoWAM(config),
        "learned_verifier": FutureVerifier(config, use_action=legacy_action_input),
        "oracle_verifier": FutureVerifier(config, use_action=legacy_action_input),
        "current_verifier": CurrentOnlyVerifier(config),
        "action_verifier": ActionOnlyVerifier(config),
    }
    if "future_action_verifier" in state_dicts:
        models["future_action_verifier"] = FutureVerifier(config, use_action=True)
    for name, model in models.items():
        model.load_state_dict(state_dicts[name])
        model.to(device).eval()
    return config, models, checkpoint
