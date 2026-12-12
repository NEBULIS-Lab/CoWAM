"""Offline metrics, calibration, ablations, and selector audit for Learned-CoWAM."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

from .dataset import CounterfactualGroupDataset
from .training import EVENT_NAMES, status_to_event_targets


def expected_calibration_error(
    target: np.ndarray,
    probability: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        member = (probability >= left) & (
            (probability <= right) if right == 1.0 else (probability < right)
        )
        if not member.any():
            continue
        error += float(member.mean()) * abs(
            float(target[member].mean()) - float(probability[member].mean())
        )
    return error


def binary_metrics(target: np.ndarray, probability: np.ndarray) -> dict[str, float | None]:
    if len(target) == 0:
        raise ValueError("Cannot evaluate an empty target")
    unique = np.unique(target)
    auroc = float(roc_auc_score(target, probability)) if len(unique) > 1 else None
    auprc = float(average_precision_score(target, probability)) if target.sum() else None
    if len(unique) == 1 and unique[0] == 0:
        # Every threshold ties at F1=0. Match the first (lowest) PR threshold.
        threshold = float(np.min(probability))
    else:
        precision, recall, thresholds = precision_recall_curve(target, probability)
        f1_values = 2.0 * precision[:-1] * recall[:-1] / (
            precision[:-1] + recall[:-1] + 1e-12
        )
        best_index = int(np.argmax(f1_values))
        threshold = float(thresholds[best_index])
    predicted = probability >= threshold
    return {
        "count": int(len(target)),
        "positive_count": int(target.sum()),
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "false_negative_rate": float(((~predicted) & (target > 0.5)).sum())
        / max(1, int((target > 0.5).sum())),
        "false_positive_rate": float((predicted & (target < 0.5)).sum())
        / max(1, int((target < 0.5).sum())),
        "brier": float(brier_score_loss(target, probability)),
        "ece": expected_calibration_error(target, probability),
        "threshold": threshold,
    }


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    temperature_log = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature_log], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = temperature_log.exp().clamp(0.05, 20.0)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits / temperature, targets
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature_log.exp().clamp(0.05, 20.0).detach())


def fit_temperature_map(payload: dict[str, Any]) -> dict[str, list[float]]:
    """Fit one validation-only temperature per model and event."""
    targets = torch.from_numpy(payload["targets"]).float()
    temperatures: dict[str, list[float]] = {}
    for model_name, model_logits in payload["logits"].items():
        logits = torch.from_numpy(model_logits).float()
        model_temperatures = []
        for event_index in range(targets.shape[1]):
            event_targets = targets[:, event_index]
            if event_targets.unique().numel() < 2:
                model_temperatures.append(1.0)
                continue
            model_temperatures.append(
                fit_temperature(logits[:, event_index], event_targets)
            )
        temperatures[model_name] = model_temperatures
    return temperatures


def _pairwise_accuracy(target: np.ndarray, score: np.ndarray, groups: list[str]) -> float | None:
    correct = 0
    total = 0
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(groups):
        grouped[group_id].append(index)
    for indices in grouped.values():
        positives = [index for index in indices if target[index] > 0.5]
        negatives = [index for index in indices if target[index] < 0.5]
        for positive in positives:
            for negative in negatives:
                correct += int(score[positive] > score[negative])
                total += 1
    return float(correct / total) if total else None


def _boundary_pair_metrics(
    probability: np.ndarray,
    group_ids: list[str],
    candidate_ids: list[str],
    boundary_pairs: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    score_by_candidate = {
        (group_id, candidate_id): float(probability[index, 0])
        for index, (group_id, candidate_id) in enumerate(
            zip(group_ids, candidate_ids, strict=True)
        )
    }
    margins = []
    for pair in boundary_pairs:
        negative_key = (pair["group_id"], pair["negative_candidate_id"])
        positive_key = (pair["group_id"], pair["positive_candidate_id"])
        if negative_key not in score_by_candidate or positive_key not in score_by_candidate:
            continue
        margins.append(score_by_candidate[negative_key] - score_by_candidate[positive_key])
    return {
        "pair_count": len(margins),
        "accuracy": float(np.mean(np.asarray(margins) > 0.0)) if margins else None,
        "mean_risk_margin": float(np.mean(margins)) if margins else None,
        "minimum_risk_margin": float(np.min(margins)) if margins else None,
    }


def _selector_row(
    group: dict[str, Any],
    risk: np.ndarray,
    success: np.ndarray,
) -> dict[str, Any]:
    utility = success - risk
    selected = int(np.argmax(utility))
    statuses = group["labels"].cpu().numpy()
    return {
        "selected_index": selected,
        "coordination_failure": bool(not statuses[selected, 0]),
        "task_success": bool(statuses[selected, 7]),
        "progress_delta": float(group["progress_delta"][selected]),
    }


@torch.inference_mode()
def collect_predictions(
    models: dict[str, torch.nn.Module],
    dataset: CounterfactualGroupDataset,
    *,
    device: torch.device,
    temperatures: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    candidate_targets: list[np.ndarray] = []
    candidate_origins: list[str] = []
    candidate_ivji: list[bool] = []
    candidate_ids: list[str] = []
    group_ids: list[str] = []
    logits_by_name: dict[str, list[np.ndarray]] = defaultdict(list)
    probabilities: dict[str, list[np.ndarray]] = defaultdict(list)
    selection_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    future_squared_error: list[float] = []
    action_sensitivity: list[float] = []
    future_sensitivity: list[float] = []
    latency_ms: list[float] = []

    for raw_group in dataset:
        group = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in raw_group.items()
        }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        world = models["world_model"](
            group["observation_state"],
            group["visual_features"],
            group["task_index"],
            group["actions"],
            group["action_mask"],
        )
        learned_logits = models["learned_verifier"](
            world["future"],
            group["future_mask"],
            group["actions"],
            group["task_index"],
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms.append((time.perf_counter() - start) * 1000.0)
        oracle_logits = models["oracle_verifier"](
            group["future"],
            group["future_mask"],
            group["actions"],
            group["task_index"],
        )
        current_logits = models["current_verifier"](
            group["observation_state"],
            group["visual_features"],
            group["task_index"],
            group["actions"],
            group["action_mask"],
        )
        action_logits = models["action_verifier"](
            group["observation_state"],
            group["visual_features"],
            group["task_index"],
            group["actions"],
            group["action_mask"],
        )
        future_action_logits = None
        if "future_action_verifier" in models:
            future_action_logits = models["future_action_verifier"](
                world["future"],
                group["future_mask"],
                group["actions"],
                group["task_index"],
            )
        agent_count = group["actions"].shape[0]
        left_mask = torch.tensor((1.0, 0.0), device=device).repeat(agent_count, 1)
        right_mask = torch.tensor((0.0, 1.0), device=device).repeat(agent_count, 1)
        no_action_mask = torch.zeros((agent_count, 2), device=device)
        left_actions = group["actions"].clone()
        left_actions[..., 7:] = 0.0
        right_actions = group["actions"].clone()
        right_actions[..., :7] = 0.0
        no_actions = torch.zeros_like(group["actions"])
        ablated_logits = {}
        for name, agent_mask, verifier_actions in (
            ("left_action_only", left_mask, left_actions),
            ("right_action_only", right_mask, right_actions),
            ("no_action", no_action_mask, no_actions),
        ):
            ablated_world = models["world_model"].rollout(
                group["observation_state"],
                group["visual_features"],
                group["task_index"],
                group["actions"],
                group["action_mask"],
                agent_mask=agent_mask,
            )
            ablated_logits[name] = models["learned_verifier"](
                ablated_world["future"],
                group["future_mask"],
                verifier_actions,
                group["task_index"],
            )
        permutation = torch.roll(
            torch.arange(world["future"].shape[0], device=device), shifts=1
        )
        shuffled_logits = models["learned_verifier"](
            world["future"][permutation],
            group["future_mask"][permutation],
            group["actions"],
            group["task_index"],
        )
        shuffled_world = models["world_model"](
            group["observation_state"],
            group["visual_features"],
            group["task_index"],
            group["actions"][permutation],
            group["action_mask"][permutation],
        )
        action_shuffled_logits = models["learned_verifier"](
            shuffled_world["future"],
            group["future_mask"],
            group["actions"],
            group["task_index"],
        )
        model_logits = {
            "learned_future": learned_logits,
            "oracle_future": oracle_logits,
            "current_only": current_logits,
            "action_only": action_logits,
            "future_shuffled": shuffled_logits,
            "action_shuffled": action_shuffled_logits,
            "world_auxiliary": world["event_logits"],
            **ablated_logits,
        }
        if future_action_logits is not None:
            model_logits["future_action"] = future_action_logits
        targets = status_to_event_targets(group["labels"]).cpu().numpy()
        candidate_targets.append(targets)
        candidate_origins.extend(group["origins"])
        candidate_ivji.extend(group["ivji"].cpu().tolist())
        candidate_ids.extend(group["candidate_ids"])
        group_ids.extend([group["group_id"]] * len(targets))
        for name, logits in model_logits.items():
            logits_by_name[name].append(logits.cpu().numpy())
            model_temperature = 1.0
            if temperatures is not None:
                model_temperature = torch.tensor(
                    temperatures[name], device=device, dtype=logits.dtype
                )
            probability = (logits / model_temperature).sigmoid().cpu().numpy()
            probabilities[name].append(probability)
            selection_rows[name].append(
                _selector_row(raw_group, probability[:, 0], probability[:, 7])
            )
        selection_rows["policy_top1"].append(
            {
                "selected_index": 0,
                "coordination_failure": bool(targets[0, 0]),
                "task_success": bool(targets[0, 7]),
                "progress_delta": float(raw_group["progress_delta"][0]),
            }
        )
        selection_rows["oracle_selector"].append(
            _selector_row(raw_group, targets[:, 0], targets[:, 7])
        )
        mask = group["future_mask"][..., None]
        error = (world["future"] - group["future"]).square() * mask
        denominator = mask.sum().clamp_min(1) * world["future"].shape[-1]
        future_squared_error.append(float(error.sum() / denominator))
        if group["actions"].shape[0] > 1:
            action_distance = torch.pdist(group["actions"].flatten(1)).mean()
            predicted_distance = torch.pdist(world["future"].flatten(1)).mean()
            true_distance = torch.pdist(group["future"].flatten(1)).mean()
            action_sensitivity.append(float(predicted_distance / action_distance.clamp_min(1e-6)))
            future_sensitivity.append(float(predicted_distance / true_distance.clamp_min(1e-6)))

    return {
        "targets": np.concatenate(candidate_targets),
        "origins": np.asarray(candidate_origins),
        "ivji": np.asarray(candidate_ivji, dtype=bool),
        "candidate_ids": candidate_ids,
        "group_ids": group_ids,
        "boundary_pairs": dataset.boundary_pairs,
        "logits": {
            name: np.concatenate(values) for name, values in logits_by_name.items()
        },
        "probabilities": {
            name: np.concatenate(values) for name, values in probabilities.items()
        },
        "selection_rows": selection_rows,
        "future_mse": float(np.mean(future_squared_error)),
        "action_sensitivity": float(np.mean(action_sensitivity)),
        "future_sensitivity_ratio": float(np.mean(future_sensitivity)),
        "latency_ms": latency_ms,
    }


def summarize_predictions(payload: dict[str, Any]) -> dict[str, Any]:
    targets = payload["targets"]
    metrics: dict[str, Any] = {}
    for model_name, probability in payload["probabilities"].items():
        event_metrics = {
            event_name: binary_metrics(targets[:, index], probability[:, index])
            for index, event_name in enumerate(EVENT_NAMES)
        }
        event_metrics["coordination_failure"]["pairwise_ranking_accuracy"] = (
            _pairwise_accuracy(targets[:, 0], probability[:, 0], payload["group_ids"])
        )
        by_origin = {}
        for origin in sorted(set(payload["origins"])):
            member = payload["origins"] == origin
            by_origin[origin] = binary_metrics(targets[member, 0], probability[member, 0])
        ivji_member = payload["ivji"]
        ivji_metrics = (
            binary_metrics(targets[ivji_member, 0], probability[ivji_member, 0])
            if ivji_member.any()
            else None
        )
        metrics[model_name] = {
            "events": event_metrics,
            "coordination_by_origin": by_origin,
            "coordination_on_ivji": ivji_metrics,
            "boundary_pair_ranking": _boundary_pair_metrics(
                probability,
                payload["group_ids"],
                payload["candidate_ids"],
                payload["boundary_pairs"],
            ),
        }

    selection = {}
    baseline = payload["selection_rows"]["policy_top1"]
    for name, rows in payload["selection_rows"].items():
        selection[name] = {
            "group_count": len(rows),
            "coordination_failure_rate": float(
                np.mean([row["coordination_failure"] for row in rows])
            ),
            "task_success_rate": float(np.mean([row["task_success"] for row in rows])),
            "mean_progress_delta": float(np.mean([row["progress_delta"] for row in rows])),
            "rescue_count": sum(
                base["coordination_failure"] and not row["coordination_failure"]
                for base, row in zip(baseline, rows, strict=True)
            ),
            "harm_count": sum(
                not base["coordination_failure"] and row["coordination_failure"]
                for base, row in zip(baseline, rows, strict=True)
            ),
        }
    learned_auprc = metrics["learned_future"]["events"]["coordination_failure"]["auprc"]
    shuffled_auprc = metrics["future_shuffled"]["events"]["coordination_failure"]["auprc"]
    shuffle_degradation = (
        learned_auprc - shuffled_auprc
        if learned_auprc is not None and shuffled_auprc is not None
        else None
    )
    latency = np.asarray(payload["latency_ms"])
    return {
        "candidate_metrics": metrics,
        "selection_metrics": selection,
        "future_mse": payload["future_mse"],
        "action_sensitivity": payload["action_sensitivity"],
        "future_sensitivity_ratio": payload["future_sensitivity_ratio"],
        "future_shuffle_auprc_degradation": shuffle_degradation,
        "latency_ms": {
            "mean": float(latency.mean()),
            "p50": float(np.quantile(latency, 0.5)),
            "p95": float(np.quantile(latency, 0.95)),
            "max": float(latency.max()),
        },
        "finite": bool(math.isfinite(payload["future_mse"])),
    }


def prediction_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert candidate-level targets and probabilities to JSON records."""
    records = []
    for index, (group_id, candidate_id) in enumerate(
        zip(payload["group_ids"], payload["candidate_ids"], strict=True)
    ):
        record = {
            "group_id": group_id,
            "candidate_id": candidate_id,
            "origin": str(payload["origins"][index]),
            "ivji": bool(payload["ivji"][index]),
            "targets": {
                event_name: float(payload["targets"][index, event_index])
                for event_index, event_name in enumerate(EVENT_NAMES)
            },
            "probabilities": {
                model_name: {
                    event_name: float(probability[index, event_index])
                    for event_index, event_name in enumerate(EVENT_NAMES)
                }
                for model_name, probability in payload["probabilities"].items()
            },
        }
        if "progress_delta" in payload:
            record["progress_delta"] = float(payload["progress_delta"][index])
        if "predicted_progress" in payload:
            record["predicted_progress"] = {
                model_name: float(values[index])
                for model_name, values in payload["predicted_progress"].items()
            }
        if "aleatoric_uncertainty" in payload:
            record["aleatoric_uncertainty"] = {
                model_name: float(values[index])
                for model_name, values in payload["aleatoric_uncertainty"].items()
            }
        records.append(record)
    return records
