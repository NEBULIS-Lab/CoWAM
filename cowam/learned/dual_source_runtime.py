"""Online calibrated scoring for the v0.3.1 dual-source verifier ensemble."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

from ..evaluation.future_consensus import (
    predicted_structured_future_consensus_scores,
    xwam_rgb_future_consensus_scores,
)
from ..proposers.xwam import XWAM_VIEW_ORDER
from ..schemas import JointActionCandidate, Observation
from ..xwam_runtime import XWAMCandidatePool
from .dual_source import extract_xwam_future_features, structured_inference_mask
from .dual_source_training import load_dual_source_bundle
from .lewm_encoder import extract_visual_features
from .runtime import CAMERA_SENSOR_KEYS, LearnedCandidateScore
from .training import EVENT_NAMES


def _load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path.expanduser().resolve(), allow_pickle=False) as payload:
        return {name: np.asarray(payload[name]) for name in payload.files}


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _resolve_checkpoint(report_path: Path, configured: str) -> Path:
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = report_path.parent / path
    return path.resolve()


def _reports_by_seed(paths: Sequence[Path], *, source: str) -> dict[int, dict[str, Any]]:
    reports: dict[int, dict[str, Any]] = {}
    for configured_path in paths:
        path = configured_path.expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("source") != source:
            raise ValueError(f"Expected {source} calibration report: {path}")
        calibration = payload.get("calibration", {})
        if calibration.get("fit_split") != "validation" or calibration.get("heldout_used"):
            raise ValueError(f"Calibration report violates heldout isolation: {path}")
        seed = int(payload["training_seed"])
        if seed in reports:
            raise ValueError(f"Duplicate {source} calibration seed: {seed}")
        payload["_report_path"] = str(path)
        payload["_checkpoint_path"] = str(_resolve_checkpoint(path, str(payload["checkpoint"])))
        reports[seed] = payload
    if not reports:
        raise ValueError(f"At least one {source} calibration report is required")
    return reports


def _images(observation: Observation, names: Sequence[str]) -> np.ndarray:
    images = []
    for name in names:
        payload = observation.sensors.get(name)
        if not isinstance(payload, Mapping) or "rgb" not in payload:
            raise ValueError(f"Observation is missing {name}.rgb")
        image = np.asarray(payload["rgb"], dtype=np.uint8)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Observation {name}.rgb has an invalid shape")
        images.append(image)
    return np.stack(images)


def _normalized_actions(
    candidates: Sequence[JointActionCandidate],
    normalization: Mapping[str, np.ndarray],
    *,
    maximum_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not candidates:
        raise ValueError("Cannot score an empty candidate pool")
    horizon = max(candidate.horizon for candidate in candidates)
    if horizon > maximum_horizon:
        raise ValueError("Candidate horizon exceeds the verifier maximum")
    action_dim = int(np.asarray(normalization["action_mean"]).shape[0])
    actions = np.zeros((len(candidates), horizon, action_dim), dtype=np.float32)
    mask = np.zeros((len(candidates), horizon), dtype=bool)
    for index, candidate in enumerate(candidates):
        values = np.asarray(candidate.actions, dtype=np.float32)
        if values.shape != (candidate.horizon, action_dim):
            raise ValueError("Candidate actions violate the source normalization shape")
        actions[index, : candidate.horizon] = values
        mask[index, : candidate.horizon] = True
    actions = (actions - normalization["action_mean"]) / normalization["action_std"]
    actions *= mask[..., None]
    return np.ascontiguousarray(actions), mask


def _score_rows(
    candidates: Sequence[JointActionCandidate],
    probability_tensor: torch.Tensor,
    progress_tensor: torch.Tensor,
    aleatoric_tensor: torch.Tensor,
) -> dict[str, LearnedCandidateScore]:
    if probability_tensor.ndim != 3 or probability_tensor.shape[-1] != len(EVENT_NAMES):
        raise ValueError("Ensemble probabilities violate the event contract")
    if progress_tensor.shape != probability_tensor.shape[:2]:
        raise ValueError("Ensemble progress predictions are misaligned")
    if aleatoric_tensor.shape != probability_tensor.shape[:2]:
        raise ValueError("Ensemble aleatoric predictions are misaligned")
    mean_probability = probability_tensor.mean(dim=0)
    epistemic = probability_tensor.std(dim=0, unbiased=False).amax(dim=-1)
    aleatoric = aleatoric_tensor.mean(dim=0).clamp(0.0, 1.0)
    uncertainty = (epistemic + 0.5 * aleatoric).clamp(0.0, 1.0)
    expected_progress = (
        0.5 * progress_tensor.sigmoid().mean(dim=0) + 0.5 * mean_probability[:, 7]
    ).clamp(0.0, 1.0)
    scores = {}
    for index, candidate in enumerate(candidates):
        scores[candidate.candidate_id] = LearnedCandidateScore(
            candidate_id=candidate.candidate_id,
            event_probabilities=tuple(float(value) for value in mean_probability[index]),
            expected_progress=float(expected_progress[index]),
            task_success_probability=float(mean_probability[index, 7]),
            epistemic_uncertainty=float(epistemic[index]),
            aleatoric_uncertainty=float(aleatoric[index]),
            uncertainty=float(uncertainty[index]),
            per_seed_probabilities=tuple(
                tuple(float(value) for value in seed_probability[index])
                for seed_probability in probability_tensor
            ),
        )
    return scores


class DualSourceOnlineEnsemble:
    """Score FastWAM and paired X-WAM pools through one shared-head ensemble."""

    def __init__(
        self,
        *,
        visual_encoder_dir: Path,
        structured_evaluation_reports: Sequence[Path],
        xwam_evaluation_reports: Sequence[Path],
        structured_normalization_path: Path,
        xwam_normalization_path: Path,
        xwam_feature_normalization_path: Path,
        device: torch.device,
    ) -> None:
        self.device = device
        self.visual_encoder = (
            AutoModel.from_pretrained(
                visual_encoder_dir.expanduser().resolve(), add_pooling_layer=False
            )
            .to(device)
            .eval()
        )
        self.visual_encoder.requires_grad_(False)
        self.structured_normalization = _load_arrays(structured_normalization_path)
        self.xwam_normalization = _load_arrays(xwam_normalization_path)
        self.xwam_feature_normalization = _load_arrays(xwam_feature_normalization_path)
        structured = _reports_by_seed(structured_evaluation_reports, source="structured")
        xwam = _reports_by_seed(xwam_evaluation_reports, source="xwam")
        if set(structured) != set(xwam):
            raise ValueError("Structured and X-WAM reports must contain identical seeds")
        self.seed_models: list[dict[str, Any]] = []
        for seed in sorted(structured):
            structured_report = structured[seed]
            xwam_report = xwam[seed]
            if structured_report["_checkpoint_path"] != xwam_report["_checkpoint_path"]:
                raise ValueError(f"Dual-source reports disagree on checkpoint for seed {seed}")
            world, verifier, checkpoint = load_dual_source_bundle(
                Path(structured_report["_checkpoint_path"]), device=device
            )
            if checkpoint.get("data_contract", {}).get("heldout_used"):
                raise ValueError(f"Dual-source checkpoint used heldout data for seed {seed}")
            temperatures = {}
            for source, report in (
                ("structured", structured_report),
                ("xwam", xwam_report),
            ):
                source_temperatures = {}
                for name in ("learned_future", "current_only"):
                    values = np.asarray(
                        report["calibration"]["temperatures"][name],
                        dtype=np.float32,
                    )
                    if values.shape != (len(EVENT_NAMES),) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {source}/{name} temperatures for seed {seed}")
                    source_temperatures[name] = torch.from_numpy(values).to(device)
                temperatures[source] = source_temperatures
            self.seed_models.append(
                {
                    "seed": seed,
                    "world": world,
                    "verifier": verifier,
                    "temperatures": temperatures,
                    "structured_report": structured_report["_report_path"],
                    "xwam_report": xwam_report["_report_path"],
                }
            )
        reference_world = self.seed_models[0]["world"].config
        reference_verifier = self.seed_models[0]["verifier"].config
        if any(
            item["world"].config != reference_world or item["verifier"].config != reference_verifier
            for item in self.seed_models[1:]
        ):
            raise ValueError("Dual-source ensemble model configurations differ")
        self.world_config = reference_world
        self.verifier_config = reference_verifier

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(int(item["seed"]) for item in self.seed_models)

    def _state(self, observation: Observation, source: str, count: int) -> torch.Tensor:
        normalization = (
            self.structured_normalization if source == "structured" else self.xwam_normalization
        )
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != tuple(np.asarray(normalization["observation_mean"]).shape):
            raise ValueError("Observation state violates the source normalization shape")
        state = (state - normalization["observation_mean"]) / normalization["observation_std"]
        return torch.from_numpy(state.astype(np.float32)).to(self.device).repeat(count, 1)

    def _visual(self, observation: Observation, names: Sequence[str]) -> torch.Tensor:
        features = extract_visual_features(
            self.visual_encoder,
            _images(observation, names),
            device=self.device,
        )
        if features.shape[-1] != self.verifier_config.visual_dim:
            raise ValueError("Online visual features differ from the trained dimension")
        return torch.from_numpy(features.astype(np.float32)).to(self.device)

    @torch.inference_mode()
    def score_structured_variant(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
        *,
        verifier: str,
    ) -> tuple[dict[str, LearnedCandidateScore], dict[str, Any]]:
        if verifier not in {"learned_future", "current_only"}:
            raise ValueError("Structured online verifier must be learned_future/current_only")
        started = time.perf_counter()
        actions, mask = _normalized_actions(
            candidates,
            self.structured_normalization,
            maximum_horizon=self.verifier_config.max_action_horizon,
        )
        count = len(candidates)
        visual = self._visual(observation, CAMERA_SENSOR_KEYS)
        inputs = {
            "observation_state": self._state(observation, "structured", count),
            "visual_features": visual.unsqueeze(0).repeat(count, 1, 1),
            "task_index": torch.zeros(count, dtype=torch.long, device=self.device),
            "actions": torch.from_numpy(actions).to(self.device),
            "action_mask": torch.from_numpy(mask).to(self.device),
        }
        probability_rows = []
        progress_rows = []
        aleatoric_rows = []
        for item in self.seed_models:
            if verifier == "learned_future":
                world = item["world"](**inputs)
                prediction_mask = structured_inference_mask(
                    inputs["action_mask"], world["future"]
                )
                future_output = item["verifier"].forward_structured(
                    world["future"],
                    prediction_mask,
                    inputs["actions"],
                    inputs["action_mask"],
                )
                current_output = item["verifier"].forward_current_action(
                    inputs["observation_state"],
                    inputs["visual_features"][:, 1:],
                    inputs["actions"],
                    inputs["action_mask"],
                    source="structured",
                )
                output = item["verifier"].combine_with_current(
                    future_output, current_output, source="structured"
                )
                variance = world["future_log_variance"].exp()
                expanded_mask = prediction_mask[..., None]
                mean_variance = (variance * expanded_mask).sum(dim=(1, 2)) / (
                    expanded_mask.sum(dim=(1, 2)).clamp_min(1) * variance.shape[-1]
                )
                aleatoric = mean_variance / (1.0 + mean_variance)
            else:
                output = item["verifier"].forward_current_action(
                    inputs["observation_state"],
                    inputs["visual_features"][:, 1:],
                    inputs["actions"],
                    inputs["action_mask"],
                    source="structured",
                )
                aleatoric = inputs["actions"].new_zeros(count)
            temperature = item["temperatures"]["structured"][verifier]
            probability_rows.append((output["event_logits"] / temperature).sigmoid())
            progress_rows.append(output["progress_delta"])
            aleatoric_rows.append(aleatoric)
        scores = _score_rows(
            candidates,
            torch.stack(probability_rows),
            torch.stack(progress_rows),
            torch.stack(aleatoric_rows),
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return scores, {
            "source": "structured",
            "verifier_variant": verifier,
            "ensemble_seeds": list(self.seeds),
            "candidate_count": count,
            "event_names": list(EVENT_NAMES),
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    @torch.inference_mode()
    def score_structured_future_consensus(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Score candidates using only ensemble-predicted structured futures."""
        started = time.perf_counter()
        actions, action_mask = _normalized_actions(
            candidates,
            self.structured_normalization,
            maximum_horizon=self.verifier_config.max_action_horizon,
        )
        count = len(candidates)
        visual = self._visual(observation, CAMERA_SENSOR_KEYS)
        inputs = {
            "observation_state": self._state(observation, "structured", count),
            "visual_features": visual.unsqueeze(0).repeat(count, 1, 1),
            "task_index": torch.zeros(count, dtype=torch.long, device=self.device),
            "actions": torch.from_numpy(actions).to(self.device),
            "action_mask": torch.from_numpy(action_mask).to(self.device),
        }
        predicted_futures = np.stack(
            [
                item["world"](**inputs)["future"].detach().cpu().numpy()
                for item in self.seed_models
            ]
        )
        values = predicted_structured_future_consensus_scores(
            predicted_futures,
            action_mask,
        )
        scores = {
            candidate.candidate_id: float(values[index])
            for index, candidate in enumerate(candidates)
        }
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return scores, {
            "source": "structured",
            "score_variant": "future_consensus",
            "score_input": "frozen_world_model_predictions",
            "prediction_mask": "action_mask",
            "ensemble_seeds": list(self.seeds),
            "candidate_count": count,
            "candidate_scores": scores,
            "predicted_futures_sha256": _array_sha256(predicted_futures),
            "score_input_mask_sha256": _array_sha256(action_mask),
            "realized_future_consumed_by_score": False,
            "oracle_consumed_by_score": False,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }

    @torch.inference_mode()
    def score_xwam_variant(
        self,
        observation: Observation,
        pool: XWAMCandidatePool,
        *,
        verifier: str,
        opportunity_config: Any | None = None,
    ) -> tuple[dict[str, LearnedCandidateScore], dict[str, Any]]:
        if verifier not in {"learned_future", "current_only"}:
            raise ValueError("X-WAM online verifier must be learned_future/current_only")
        started = time.perf_counter()
        candidates = pool.candidates
        source_candidates = tuple(source.source_candidate for source in pool.sources)
        actions, action_mask = _normalized_actions(
            source_candidates,
            self.xwam_normalization,
            maximum_horizon=self.verifier_config.max_action_horizon,
        )
        count = len(candidates)
        future = extract_xwam_future_features(
            self.visual_encoder,
            pool.samples,
            device=self.device,
        )
        proprios = (
            future["predicted_proprios"] - self.xwam_normalization["proprio_mean"]
        ) / self.xwam_normalization["proprio_std"]
        geometry = (
            future["depth_geometry"] - self.xwam_feature_normalization["depth_geometry_mean"]
        ) / self.xwam_feature_normalization["depth_geometry_std"]
        current = self._visual(observation, XWAM_VIEW_ORDER)
        inputs = {
            "observation_state": self._state(observation, "xwam", count),
            "current_rgb_features": current.unsqueeze(0).repeat(count, 1, 1),
            "actions": torch.from_numpy(actions).to(self.device),
            "action_mask": torch.from_numpy(action_mask).to(self.device),
            "rgb_features": torch.from_numpy(future["rgb_features"]).to(self.device),
            "depth_features": torch.from_numpy(future["depth_features"]).to(self.device),
            "depth_geometry": torch.from_numpy(np.ascontiguousarray(geometry, dtype=np.float32)).to(
                self.device
            ),
            "predicted_proprios": torch.from_numpy(
                np.ascontiguousarray(proprios, dtype=np.float32)
            ).to(self.device),
            "future_mask": torch.from_numpy(future["future_mask"]).to(self.device),
        }
        disagreement = (
            inputs["rgb_features"].var(dim=2, unbiased=True).mean(dim=(1, 2))
            + inputs["depth_features"].var(dim=2, unbiased=True).mean(dim=(1, 2))
        ).clamp_min(0.0)
        source_uncertainty = disagreement / (1.0 + disagreement)
        probability_rows = []
        progress_rows = []
        aleatoric_rows = []
        for item in self.seed_models:
            if verifier == "learned_future":
                future_output = item["verifier"].forward_xwam(
                    inputs["rgb_features"],
                    inputs["depth_features"],
                    inputs["depth_geometry"],
                    inputs["predicted_proprios"],
                    inputs["future_mask"],
                    inputs["actions"],
                    inputs["action_mask"],
                )
                current_output = item["verifier"].forward_current_action(
                    inputs["observation_state"],
                    inputs["current_rgb_features"],
                    inputs["actions"],
                    inputs["action_mask"],
                    source="xwam",
                )
                output = item["verifier"].combine_with_current(
                    future_output, current_output, source="xwam"
                )
                aleatoric = source_uncertainty
            else:
                output = item["verifier"].forward_current_action(
                    inputs["observation_state"],
                    inputs["current_rgb_features"],
                    inputs["actions"],
                    inputs["action_mask"],
                    source="xwam",
                )
                aleatoric = inputs["actions"].new_zeros(count)
            temperature = item["temperatures"]["xwam"][verifier]
            probability_rows.append((output["event_logits"] / temperature).sigmoid())
            progress_rows.append(output["progress_delta"])
            aleatoric_rows.append(aleatoric)
        scores = _score_rows(
            candidates,
            torch.stack(probability_rows),
            torch.stack(progress_rows),
            torch.stack(aleatoric_rows),
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        diagnostics = {
            "source": "xwam",
            "verifier_variant": verifier,
            "ensemble_seeds": list(self.seeds),
            "candidate_count": count,
            "event_names": list(EVENT_NAMES),
            "source_uncertainty_mean": float(source_uncertainty.mean()),
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }
        if opportunity_config is not None:
            from .opportunity_selector import cross_modal_scores

            relative_actions = np.stack(
                [sample.relative_actions for sample in pool.samples],
                axis=0,
            )
            relative_action_mask = np.ones(relative_actions.shape[:2], dtype=bool)
            combined, components = cross_modal_scores(
                rgb_features=future["rgb_features"],
                depth_features=future["depth_features"],
                predicted_proprios=future["predicted_proprios"],
                future_mask=future["future_mask"],
                relative_actions=relative_actions,
                action_mask=relative_action_mask,
                modalities=opportunity_config.modalities,
            )
            candidate_ids = tuple(candidate.candidate_id for candidate in candidates)
            diagnostics["opportunity_constrained"] = {
                "modalities": list(opportunity_config.modalities),
                "candidate_scores": {
                    candidate_id: float(combined[index])
                    for index, candidate_id in enumerate(candidate_ids)
                },
                "score_components": {
                    name: {
                        candidate_id: float(values[index])
                        for index, candidate_id in enumerate(candidate_ids)
                    }
                    for name, values in components.items()
                },
                "rgb_features_sha256": _array_sha256(future["rgb_features"]),
                "depth_features_sha256": _array_sha256(future["depth_features"]),
                "predicted_proprios_sha256": _array_sha256(
                    future["predicted_proprios"]
                ),
                "future_mask_sha256": _array_sha256(future["future_mask"]),
                "relative_actions_sha256": _array_sha256(relative_actions),
                "simulator_future_consumed_by_score": False,
                "oracle_consumed_by_score": False,
            }
            diagnostics["latency_ms"] = (time.perf_counter() - started) * 1000.0
        return scores, diagnostics

    @torch.inference_mode()
    def score_xwam_future_consensus(
        self,
        pool: XWAMCandidatePool,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Score generated X-WAM RGB futures without verifier outputs."""
        started = time.perf_counter()
        future = extract_xwam_future_features(
            self.visual_encoder,
            pool.samples,
            device=self.device,
        )
        values = xwam_rgb_future_consensus_scores(
            future["rgb_features"],
            future["future_mask"],
        )
        scores = {
            candidate.candidate_id: float(values[index])
            for index, candidate in enumerate(pool.candidates)
        }
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return scores, {
            "source": "xwam",
            "score_variant": "future_consensus",
            "score_input": "generated_rgb_future_features",
            "prediction_mask": "generated_future_mask",
            "ensemble_seeds": list(self.seeds),
            "candidate_count": len(pool.candidates),
            "candidate_scores": scores,
            "rgb_features_sha256": _array_sha256(future["rgb_features"]),
            "score_input_mask_sha256": _array_sha256(future["future_mask"]),
            "simulator_future_consumed_by_score": False,
            "oracle_consumed_by_score": False,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }


def validate_score_mapping(scores: Mapping[str, LearnedCandidateScore]) -> None:
    """Reject non-finite online scores before selection or persistence."""
    if not scores:
        raise ValueError("Online score mapping must not be empty")
    for candidate_id, score in scores.items():
        if candidate_id != score.candidate_id:
            raise ValueError("Online score key/candidate identity mismatch")
        values = (
            *score.event_probabilities,
            score.expected_progress,
            score.epistemic_uncertainty,
            score.aleatoric_uncertainty,
            score.uncertainty,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite online score for {candidate_id}")
