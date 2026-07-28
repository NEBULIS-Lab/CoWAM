"""Calibration, persisted-pool ablations, and metrics for dual-source CoWAM."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from .dual_source import DualSourceCoordinationVerifier, structured_inference_mask
from .evaluation import fit_temperature_map, prediction_records, summarize_predictions
from .model import LeWorldModelCoWAM
from .training import EVENT_NAMES, status_to_event_targets


def _to_device(group: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        name: value.to(device) if torch.is_tensor(value) else value for name, value in group.items()
    }


def _selector_row(
    raw_group: Mapping[str, Any],
    risk: np.ndarray,
    success: np.ndarray,
) -> dict[str, Any]:
    selected = int(np.argmax(success - risk))
    labels = raw_group["labels"].cpu().numpy()
    return {
        "selected_index": selected,
        "coordination_failure": bool(not labels[selected, 0]),
        "task_success": bool(labels[selected, 7]),
        "progress_delta": float(raw_group["progress_delta"][selected]),
    }


def _agent_mask(
    candidate_count: int,
    values: tuple[float, float],
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(values, device=device).repeat(candidate_count, 1)


def _xwam_future(
    verifier: DualSourceCoordinationVerifier,
    group: Mapping[str, torch.Tensor],
    *,
    actions: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    permutation: torch.Tensor | None = None,
    zero_future: bool = False,
    agent_mask: torch.Tensor | None = None,
    keep_side: str | None = None,
) -> dict[str, torch.Tensor]:
    rgb = group["rgb_features"]
    depth = group["depth_features"]
    geometry = group["depth_geometry"]
    proprios = group["predicted_proprios"]
    future_mask = group["future_mask"]
    if permutation is not None:
        rgb = rgb[permutation]
        depth = depth[permutation]
        geometry = geometry[permutation]
        proprios = proprios[permutation]
        future_mask = future_mask[permutation]
    if zero_future:
        rgb = torch.zeros_like(rgb)
        depth = torch.zeros_like(depth)
        geometry = torch.zeros_like(geometry)
        proprios = torch.zeros_like(proprios)
    if keep_side is not None:
        if keep_side not in {"left", "right"}:
            raise ValueError("keep_side must be left or right")
        rgb = rgb.clone()
        depth = depth.clone()
        geometry = geometry.clone()
        proprios = proprios.clone()
        removed_view = 2 if keep_side == "left" else 1
        rgb[:, :, removed_view] = 0.0
        depth[:, :, removed_view] = 0.0
        geometry[:, :, removed_view] = 0.0
        if keep_side == "left":
            proprios[..., 8:] = 0.0
        else:
            proprios[..., :8] = 0.0
    return verifier.forward_xwam(
        rgb,
        depth,
        geometry,
        proprios,
        future_mask,
        group["actions"] if actions is None else actions,
        group["action_mask"] if action_mask is None else action_mask,
        agent_mask=agent_mask,
    )


def _structured_logits(
    world_model: LeWorldModelCoWAM,
    verifier: DualSourceCoordinationVerifier,
    group: Mapping[str, torch.Tensor],
) -> tuple[dict[str, dict[str, torch.Tensor]], float, float, float, torch.Tensor]:
    world = world_model(
        group["observation_state"],
        group["visual_features"],
        group["task_index"],
        group["actions"],
        group["action_mask"],
    )
    prediction_mask = structured_inference_mask(
        group["action_mask"], world["future"]
    )
    count = group["actions"].shape[0]
    device = group["actions"].device
    permutation = torch.roll(torch.arange(count, device=device), shifts=1)
    zero = _agent_mask(count, (0.0, 0.0), device)
    left = _agent_mask(count, (1.0, 0.0), device)
    right = _agent_mask(count, (0.0, 1.0), device)
    no_action_world = world_model.rollout(
        group["observation_state"],
        group["visual_features"],
        group["task_index"],
        group["actions"],
        group["action_mask"],
        agent_mask=zero,
    )
    left_world = world_model.rollout(
        group["observation_state"],
        group["visual_features"],
        group["task_index"],
        group["actions"],
        group["action_mask"],
        agent_mask=left,
    )
    right_world = world_model.rollout(
        group["observation_state"],
        group["visual_features"],
        group["task_index"],
        group["actions"],
        group["action_mask"],
        agent_mask=right,
    )
    current = verifier.forward_current_action(
        group["observation_state"],
        group["visual_features"][:, 1:],
        group["actions"],
        group["action_mask"],
        source="structured",
    )
    action_shuffled_current = verifier.forward_current_action(
        group["observation_state"],
        group["visual_features"][:, 1:],
        group["actions"][permutation],
        group["action_mask"][permutation],
        source="structured",
    )
    no_action_current = verifier.forward_current_action(
        group["observation_state"],
        group["visual_features"][:, 1:],
        group["actions"],
        group["action_mask"],
        source="structured",
        agent_mask=zero,
    )
    left_current = verifier.forward_current_action(
        group["observation_state"],
        group["visual_features"][:, 1:],
        group["actions"],
        group["action_mask"],
        source="structured",
        agent_mask=left,
    )
    right_current = verifier.forward_current_action(
        group["observation_state"],
        group["visual_features"][:, 1:],
        group["actions"],
        group["action_mask"],
        source="structured",
        agent_mask=right,
    )
    logits = {
        "learned_future": verifier.combine_with_current(
            verifier.forward_structured(
                world["future"],
                prediction_mask,
                group["actions"],
                group["action_mask"],
            ),
            current,
            source="structured",
        ),
        "oracle_future_ineligible": verifier.combine_with_current(
            verifier.forward_structured(
                group["future"],
                group["future_mask"],
                group["actions"],
                group["action_mask"],
            ),
            current,
            source="structured",
        ),
        "current_only": current,
        "action_only": verifier.forward_action_only(
            group["actions"], group["action_mask"], source="structured"
        ),
        "future_shuffled": verifier.combine_with_current(
            verifier.forward_structured(
                world["future"][permutation],
                prediction_mask[permutation],
                group["actions"],
                group["action_mask"],
            ),
            current,
            source="structured",
        ),
        "no_future": verifier.combine_with_current(
            verifier.forward_structured(
                torch.zeros_like(world["future"]),
                prediction_mask,
                group["actions"],
                group["action_mask"],
            ),
            current,
            source="structured",
        ),
        "action_shuffled": verifier.combine_with_current(
            verifier.forward_structured(
                world["future"],
                prediction_mask,
                group["actions"][permutation],
                group["action_mask"][permutation],
            ),
            action_shuffled_current,
            source="structured",
        ),
        "no_action": verifier.combine_with_current(
            verifier.forward_structured(
                no_action_world["future"],
                prediction_mask,
                group["actions"],
                group["action_mask"],
                agent_mask=zero,
            ),
            no_action_current,
            source="structured",
        ),
        "left_only": verifier.combine_with_current(
            verifier.forward_structured(
                left_world["future"],
                prediction_mask,
                group["actions"],
                group["action_mask"],
                agent_mask=left,
            ),
            left_current,
            source="structured",
        ),
        "right_only": verifier.combine_with_current(
            verifier.forward_structured(
                right_world["future"],
                prediction_mask,
                group["actions"],
                group["action_mask"],
                agent_mask=right,
            ),
            right_current,
            source="structured",
        ),
        "world_auxiliary": {
            "event_logits": world["event_logits"],
            "progress_delta": world["progress_delta"],
        },
    }
    uncertainty_mask = prediction_mask[..., None]
    variance = world["future_log_variance"].exp()
    mean_variance = (variance * uncertainty_mask).sum(dim=(1, 2)) / (
        uncertainty_mask.sum(dim=(1, 2)).clamp_min(1) * variance.shape[-1]
    )
    source_aleatoric = mean_variance / (1.0 + mean_variance)
    target_mask = group["future_mask"][..., None]
    denominator = target_mask.sum().clamp_min(1) * world["future"].shape[-1]
    future_mse = float(
        ((world["future"] - group["future"]).square() * target_mask).sum()
        / denominator
    )
    action_distance = torch.pdist(group["actions"].flatten(1)).mean()
    predicted_distance = torch.pdist(world["future"].flatten(1)).mean()
    target_distance = torch.pdist(group["future"].flatten(1)).mean()
    action_sensitivity = float(predicted_distance / action_distance.clamp_min(1e-6))
    future_sensitivity = float(predicted_distance / target_distance.clamp_min(1e-6))
    return logits, future_mse, action_sensitivity, future_sensitivity, source_aleatoric


def _xwam_logits(
    verifier: DualSourceCoordinationVerifier,
    group: Mapping[str, torch.Tensor],
) -> tuple[dict[str, dict[str, torch.Tensor]], torch.Tensor]:
    count = group["actions"].shape[0]
    device = group["actions"].device
    permutation = torch.roll(torch.arange(count, device=device), shifts=1)
    zero = _agent_mask(count, (0.0, 0.0), device)
    left = _agent_mask(count, (1.0, 0.0), device)
    right = _agent_mask(count, (0.0, 1.0), device)
    current = verifier.forward_current_action(
        group["observation_state"],
        group["current_rgb_features"],
        group["actions"],
        group["action_mask"],
        source="xwam",
    )
    action_shuffled_current = verifier.forward_current_action(
        group["observation_state"],
        group["current_rgb_features"],
        group["actions"][permutation],
        group["action_mask"][permutation],
        source="xwam",
    )
    no_action_current = verifier.forward_current_action(
        group["observation_state"],
        group["current_rgb_features"],
        group["actions"],
        group["action_mask"],
        source="xwam",
        agent_mask=zero,
    )
    left_current = verifier.forward_current_action(
        group["observation_state"],
        group["current_rgb_features"],
        group["actions"],
        group["action_mask"],
        source="xwam",
        agent_mask=left,
    )
    right_current = verifier.forward_current_action(
        group["observation_state"],
        group["current_rgb_features"],
        group["actions"],
        group["action_mask"],
        source="xwam",
        agent_mask=right,
    )
    logits = {
        "learned_future": verifier.combine_with_current(
            _xwam_future(verifier, group), current, source="xwam"
        ),
        "current_only": current,
        "action_only": verifier.forward_action_only(
            group["actions"], group["action_mask"], source="xwam"
        ),
        "future_shuffled": verifier.combine_with_current(
            _xwam_future(verifier, group, permutation=permutation),
            current,
            source="xwam",
        ),
        "no_future": verifier.combine_with_current(
            _xwam_future(verifier, group, zero_future=True),
            current,
            source="xwam",
        ),
        "action_shuffled": verifier.combine_with_current(
            _xwam_future(
                verifier,
                group,
                actions=group["actions"][permutation],
                action_mask=group["action_mask"][permutation],
            ),
            action_shuffled_current,
            source="xwam",
        ),
        "no_action": verifier.combine_with_current(
            _xwam_future(verifier, group, agent_mask=zero),
            no_action_current,
            source="xwam",
        ),
        "left_only": verifier.combine_with_current(
            _xwam_future(verifier, group, agent_mask=left, keep_side="left"),
            left_current,
            source="xwam",
        ),
        "right_only": verifier.combine_with_current(
            _xwam_future(verifier, group, agent_mask=right, keep_side="right"),
            right_current,
            source="xwam",
        ),
    }
    rgb_disagreement = group["rgb_features"].var(dim=2).mean(dim=(1, 2))
    depth_disagreement = group["depth_features"].var(dim=2).mean(dim=(1, 2))
    disagreement = (rgb_disagreement + depth_disagreement).clamp_min(0.0)
    source_aleatoric = disagreement / (1.0 + disagreement)
    return logits, source_aleatoric


@torch.inference_mode()
def collect_dual_source_predictions(
    *,
    world_model: LeWorldModelCoWAM,
    verifier: DualSourceCoordinationVerifier,
    dataset: Any,
    source: str,
    device: torch.device,
    temperatures: Mapping[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Collect every preregistered candidate-level ablation from fixed pools."""
    if source not in {"structured", "xwam"}:
        raise ValueError("source must be structured or xwam")
    world_model.eval()
    verifier.eval()
    targets_rows: list[np.ndarray] = []
    candidate_ids: list[str] = []
    group_ids: list[str] = []
    origins: list[str] = []
    logits_by_name: dict[str, list[np.ndarray]] = defaultdict(list)
    probabilities: dict[str, list[np.ndarray]] = defaultdict(list)
    predicted_progress: dict[str, list[np.ndarray]] = defaultdict(list)
    aleatoric_uncertainty: dict[str, list[np.ndarray]] = defaultdict(list)
    selection_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    future_mse: list[float] = []
    action_sensitivity: list[float] = []
    future_sensitivity: list[float] = []
    source_uncertainty: list[float] = []
    latency_ms: list[float] = []
    progress_delta_rows: list[np.ndarray] = []
    for index in range(len(dataset)):
        raw_group = dataset[index]
        group = _to_device(raw_group, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        if source == "structured":
            (
                model_outputs,
                mse,
                action_ratio,
                future_ratio,
                source_aleatoric,
            ) = _structured_logits(world_model, verifier, group)
            future_mse.append(mse)
            action_sensitivity.append(action_ratio)
            future_sensitivity.append(future_ratio)
        else:
            model_outputs, source_aleatoric = _xwam_logits(verifier, group)
            source_uncertainty.append(float(source_aleatoric.mean()))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms.append((time.perf_counter() - started) * 1000.0)
        targets = status_to_event_targets(group["labels"]).cpu().numpy()
        targets_rows.append(targets)
        progress_delta_rows.append(raw_group["progress_delta"].cpu().numpy())
        group_id = str(raw_group["group_id"])
        ids = list(raw_group["candidate_ids"])
        candidate_ids.extend(ids)
        group_ids.extend([group_id] * len(ids))
        origins.extend([source] * len(ids))
        for name, output in model_outputs.items():
            logits = output["event_logits"]
            logits_by_name[name].append(logits.cpu().numpy())
            temperature: float | torch.Tensor = 1.0
            if temperatures is not None:
                temperature = torch.tensor(temperatures[name], device=device, dtype=logits.dtype)
            probability = (logits / temperature).sigmoid().cpu().numpy()
            probabilities[name].append(probability)
            predicted_progress[name].append(output["progress_delta"].cpu().numpy())
            aleatoric_uncertainty[name].append(
                (
                    source_aleatoric
                    if name == "learned_future"
                    else torch.zeros_like(source_aleatoric)
                )
                .cpu()
                .numpy()
            )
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
        selection_rows["oracle_selector_ineligible"].append(
            _selector_row(raw_group, targets[:, 0], targets[:, 7])
        )
    result = {
        "source": source,
        "targets": np.concatenate(targets_rows),
        "origins": np.asarray(origins),
        "ivji": np.zeros(len(origins), dtype=bool),
        "candidate_ids": candidate_ids,
        "group_ids": group_ids,
        "boundary_pairs": dataset.boundary_pairs,
        "logits": {name: np.concatenate(values) for name, values in logits_by_name.items()},
        "probabilities": {name: np.concatenate(values) for name, values in probabilities.items()},
        "predicted_progress": {
            name: np.concatenate(values) for name, values in predicted_progress.items()
        },
        "aleatoric_uncertainty": {
            name: np.concatenate(values)
            for name, values in aleatoric_uncertainty.items()
        },
        "selection_rows": selection_rows,
        "future_mse": float(np.mean(future_mse)) if future_mse else 0.0,
        "action_sensitivity": (float(np.mean(action_sensitivity)) if action_sensitivity else 0.0),
        "future_sensitivity_ratio": (
            float(np.mean(future_sensitivity)) if future_sensitivity else 0.0
        ),
        "source_uncertainty": (float(np.mean(source_uncertainty)) if source_uncertainty else 0.0),
        "progress_delta": np.concatenate(progress_delta_rows),
        "latency_ms": latency_ms,
    }
    if not all(math.isfinite(value) for value in latency_ms):
        raise ValueError("Dual-source evaluation produced non-finite latency")
    return result


def evaluate_dual_source_split(
    *,
    world_model: LeWorldModelCoWAM,
    verifier: DualSourceCoordinationVerifier,
    validation_dataset: Any,
    evaluation_dataset: Any,
    source: str,
    device: torch.device,
    frozen_temperatures: Mapping[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Apply validation calibration and summarize one immutable split."""
    validation_raw = collect_dual_source_predictions(
        world_model=world_model,
        verifier=verifier,
        dataset=validation_dataset,
        source=source,
        device=device,
    )
    if frozen_temperatures is None:
        temperatures = fit_temperature_map(validation_raw)
        temperature_source = "fit_validation"
    else:
        temperatures = {
            str(name): [float(value) for value in values]
            for name, values in frozen_temperatures.items()
        }
        expected_variants = set(validation_raw["logits"])
        if set(temperatures) != expected_variants:
            raise ValueError("Frozen calibration variants do not match evaluation variants")
        if any(
            len(values) != len(EVENT_NAMES)
            or any(not math.isfinite(value) or value <= 0.0 for value in values)
            for values in temperatures.values()
        ):
            raise ValueError("Frozen calibration temperatures are invalid")
        temperature_source = "frozen_manifest"
    validation_calibrated = collect_dual_source_predictions(
        world_model=world_model,
        verifier=verifier,
        dataset=validation_dataset,
        source=source,
        device=device,
        temperatures=temperatures,
    )
    evaluation_raw = collect_dual_source_predictions(
        world_model=world_model,
        verifier=verifier,
        dataset=evaluation_dataset,
        source=source,
        device=device,
    )
    evaluation_calibrated = collect_dual_source_predictions(
        world_model=world_model,
        verifier=verifier,
        dataset=evaluation_dataset,
        source=source,
        device=device,
        temperatures=temperatures,
    )
    uncalibrated_summary = summarize_predictions(evaluation_raw)
    calibrated_summary = summarize_predictions(evaluation_calibrated)
    return {
        "schema_version": "0.3.1",
        "experiment_id": "Learned-CoWAM-dual-source-offline-evaluation",
        "source": source,
        "calibration": {
            "fit_split": "validation",
            "heldout_used": False,
            "temperature_source": temperature_source,
            "temperatures": temperatures,
            "validation_uncalibrated": summarize_predictions(validation_raw),
            "validation_calibrated": summarize_predictions(validation_calibrated),
        },
        "uncalibrated": uncalibrated_summary,
        "calibrated": calibrated_summary,
        "prediction_records": prediction_records(evaluation_calibrated),
        "source_uncertainty": evaluation_calibrated["source_uncertainty"],
        "required_ablations": sorted(evaluation_calibrated["probabilities"]),
        "ok": bool(calibrated_summary["finite"]),
    }
