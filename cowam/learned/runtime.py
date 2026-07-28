"""Online ensemble scoring and conservative selection for Learned-CoWAM."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

from ..schemas import CoordinationScores, JointActionCandidate, Observation
from ..selectors import RiskAwareSelector, RiskAwareSelectorConfig
from .dataset import TASK_TO_INDEX
from .lewm_encoder import extract_visual_features
from .training import EVENT_NAMES, load_model_bundle

CAMERA_SENSOR_KEYS = (
    "front_camera",
    "head_camera",
    "left_camera",
    "right_camera",
)


@dataclass(frozen=True, slots=True)
class LearnedCandidateScore:
    candidate_id: str
    event_probabilities: tuple[float, ...]
    expected_progress: float
    task_success_probability: float
    epistemic_uncertainty: float
    aleatoric_uncertainty: float
    uncertainty: float
    per_seed_probabilities: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if len(self.event_probabilities) != len(EVENT_NAMES):
            raise ValueError("event_probabilities do not match the Learned-CoWAM contract")
        if any(len(values) != len(EVENT_NAMES) for values in self.per_seed_probabilities):
            raise ValueError("per-seed probabilities do not match the event contract")
        for name in (
            "expected_progress",
            "task_success_probability",
            "epistemic_uncertainty",
            "aleatoric_uncertainty",
            "uncertainty",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a probability")

    @property
    def coordination_risk(self) -> float:
        return self.event_probabilities[0]

    def coordination_scores(self) -> CoordinationScores:
        probability = self.event_probabilities
        return CoordinationScores(
            candidate_id=self.candidate_id,
            collision=probability[1],
            synchronization=probability[2],
            object_consistency=probability[3],
            role_compatibility=probability[4],
            irrecoverable=probability[5],
            no_progress=probability[6],
            expected_progress=self.expected_progress,
            uncertainty=self.uncertainty,
            metadata={
                "coordination_risk": self.coordination_risk,
                "task_success_probability": self.task_success_probability,
                "epistemic_uncertainty": self.epistemic_uncertainty,
                "aleatoric_uncertainty": self.aleatoric_uncertainty,
            },
        )


@dataclass(frozen=True, slots=True)
class SafeLearnedSelectorConfig:
    max_coordination_risk: float = 0.5
    max_uncertainty: float = 0.35
    max_subfailure_probability: float = 0.5
    minimum_intervention_margin: float = 0.05
    fallback_wait_steps: int = 1

    def __post_init__(self) -> None:
        for name in (
            "max_coordination_risk",
            "max_uncertainty",
            "max_subfailure_probability",
            "minimum_intervention_margin",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.fallback_wait_steps <= 0:
            raise ValueError("fallback_wait_steps must be positive")


@dataclass(frozen=True, slots=True)
class SafeSelectionDecision:
    selected_candidate_id: str | None
    ranking: tuple[str, ...]
    admissible_candidate_ids: tuple[str, ...]
    fallback_used: bool
    fallback_actions: tuple[tuple[float, ...], ...]
    reason: str
    utility_by_candidate: dict[str, float]
    scores: dict[str, LearnedCandidateScore]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_candidate_id": self.selected_candidate_id,
            "ranking": list(self.ranking),
            "admissible_candidate_ids": list(self.admissible_candidate_ids),
            "fallback_used": self.fallback_used,
            "fallback_actions": [list(action) for action in self.fallback_actions],
            "reason": self.reason,
            "utility_by_candidate": self.utility_by_candidate,
            "scores": {key: asdict(value) for key, value in self.scores.items()},
        }


class SafeLearnedSelector:
    """Preserve an admissible policy top-1 unless a useful intervention is clear."""

    def __init__(
        self,
        config: SafeLearnedSelectorConfig | None = None,
        *,
        risk_config: RiskAwareSelectorConfig | None = None,
    ) -> None:
        self.config = config or SafeLearnedSelectorConfig()
        self.risk_selector = RiskAwareSelector(
            risk_config
            or RiskAwareSelectorConfig(
                max_failure_probability=self.config.max_subfailure_probability
            )
        )

    def _admissible(self, score: LearnedCandidateScore) -> bool:
        subfailures = score.coordination_scores().failure_probabilities
        return bool(
            score.coordination_risk <= self.config.max_coordination_risk
            and score.uncertainty <= self.config.max_uncertainty
            and max(subfailures) <= self.config.max_subfailure_probability
        )

    def select(
        self,
        candidates: Sequence[JointActionCandidate],
        scores: dict[str, LearnedCandidateScore],
        *,
        current_state: Sequence[float],
    ) -> SafeSelectionDecision:
        if not candidates:
            raise ValueError("Cannot select from an empty candidate pool")
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if set(candidate_ids) != set(scores):
            raise ValueError("Candidate and Learned-CoWAM score IDs must match")
        if len(current_state) != candidates[0].action_spec.dimension:
            raise ValueError("Fallback state does not match the candidate action dimension")
        admissible = [
            candidate
            for candidate in candidates
            if self._admissible(scores[candidate.candidate_id])
        ]
        if not admissible:
            fallback_action = tuple(float(value) for value in current_state)
            ranking = tuple(
                sorted(
                    candidate_ids,
                    key=lambda candidate_id: (
                        scores[candidate_id].coordination_risk,
                        scores[candidate_id].uncertainty,
                        candidate_ids.index(candidate_id),
                    ),
                )
            )
            return SafeSelectionDecision(
                selected_candidate_id=None,
                ranking=ranking,
                admissible_candidate_ids=(),
                fallback_used=True,
                fallback_actions=(fallback_action,) * self.config.fallback_wait_steps,
                reason="wait_and_reobserve_no_admissible_candidate",
                utility_by_candidate={},
                scores=scores,
            )

        coordination_scores = {
            candidate.candidate_id: scores[candidate.candidate_id].coordination_scores()
            for candidate in admissible
        }
        selected = self.risk_selector.select(admissible, coordination_scores)
        selected_id = selected.selected_candidate_id
        baseline_id = candidates[0].candidate_id
        reason = selected.reason
        if baseline_id in selected.admissible_candidates and selected_id != baseline_id:
            utility_gain = (
                selected.utility_by_candidate[selected_id]
                - selected.utility_by_candidate[baseline_id]
            )
            if utility_gain < self.config.minimum_intervention_margin:
                selected_id = baseline_id
                reason = "preserve_admissible_top1_below_intervention_margin"

        admissible_ids = tuple(candidate.candidate_id for candidate in admissible)
        utility = dict(selected.utility_by_candidate)
        remaining_admissible = [
            candidate_id for candidate_id in selected.ranking if candidate_id != selected_id
        ]
        excluded = [
            candidate_id
            for candidate_id in candidate_ids
            if candidate_id not in admissible_ids
        ]
        excluded.sort(
            key=lambda candidate_id: (
                scores[candidate_id].coordination_risk,
                scores[candidate_id].uncertainty,
                candidate_ids.index(candidate_id),
            )
        )
        return SafeSelectionDecision(
            selected_candidate_id=selected_id,
            ranking=(selected_id, *remaining_admissible, *excluded),
            admissible_candidate_ids=admissible_ids,
            fallback_used=False,
            fallback_actions=(),
            reason=reason,
            utility_by_candidate=utility,
            scores=scores,
        )


class LearnedCoWAMEnsemble:
    """Run the clean LeWM visual encoder and calibrated Learned-CoWAM seeds."""

    def __init__(
        self,
        *,
        visual_encoder_dir: Path,
        evaluation_reports: Sequence[Path],
        normalization_path: Path,
        device: torch.device,
    ) -> None:
        if not evaluation_reports:
            raise ValueError("At least one evaluation report is required")
        self.device = device
        self.visual_encoder = (
            AutoModel.from_pretrained(
                visual_encoder_dir.expanduser().resolve(), add_pooling_layer=False
            )
            .to(device)
            .eval()
        )
        self.visual_encoder.requires_grad_(False)
        with np.load(normalization_path.expanduser().resolve(), allow_pickle=False) as payload:
            self.normalization = {key: np.asarray(payload[key]) for key in payload.files}
        self.seed_models: list[dict[str, Any]] = []
        for report_path in evaluation_reports:
            report_path = report_path.expanduser().resolve()
            report = json.loads(report_path.read_text(encoding="utf-8"))
            checkpoint_path = Path(report["checkpoint"])
            config, models, checkpoint = load_model_bundle(checkpoint_path, device=device)
            temperatures = np.asarray(
                report["calibration"]["temperatures"]["learned_future"],
                dtype=np.float32,
            )
            if temperatures.shape != (config.label_dim,):
                raise ValueError(f"Invalid temperature vector in {report_path}")
            variant_temperatures = {}
            for variant in ("current_only", "action_only"):
                values = np.asarray(
                    report["calibration"]["temperatures"][variant],
                    dtype=np.float32,
                )
                if values.shape != (config.label_dim,):
                    raise ValueError(
                        f"Invalid {variant} temperature vector in {report_path}"
                    )
                variant_temperatures[variant] = torch.from_numpy(values).to(device)
            self.seed_models.append(
                {
                    "seed": int(checkpoint["training_config"]["seed"]),
                    "world_model": models["world_model"],
                    "learned_verifier": models["learned_verifier"],
                    "current_verifier": models["current_verifier"],
                    "action_verifier": models["action_verifier"],
                    "temperatures": torch.from_numpy(temperatures).to(device),
                    "variant_temperatures": variant_temperatures,
                    "report": str(report_path),
                    "config": config,
                }
            )
        reference = self.seed_models[0]["config"]
        if any(item["config"] != reference for item in self.seed_models[1:]):
            raise ValueError("Ensemble checkpoints do not share one model configuration")
        self.config = reference

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(item["seed"] for item in self.seed_models)

    @staticmethod
    def _images(observation: Observation) -> np.ndarray:
        images = []
        for key in CAMERA_SENSOR_KEYS:
            payload = observation.sensors.get(key)
            if not isinstance(payload, dict) or "rgb" not in payload:
                raise ValueError(f"Observation is missing {key}.rgb")
            images.append(np.asarray(payload["rgb"], dtype=np.uint8))
        return np.stack(images)

    def _task_index(self, task: str) -> int:
        if self.config.task_count == 1:
            return 0
        if task not in TASK_TO_INDEX:
            raise ValueError(f"Learned-CoWAM has no task index for {task!r}")
        task_index = TASK_TO_INDEX[task]
        if task_index >= self.config.task_count:
            raise ValueError(
                f"Task index {task_index} for {task!r} exceeds checkpoint task_count "
                f"{self.config.task_count}"
            )
        return task_index

    def _inputs(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
        *,
        task: str,
    ) -> dict[str, torch.Tensor]:
        task_index = self._task_index(task)
        if not candidates:
            raise ValueError("Cannot score an empty candidate pool")
        if any(candidate.horizon > self.config.max_horizon for candidate in candidates):
            raise ValueError("Candidate horizon exceeds the Learned-CoWAM maximum")
        candidate_count = len(candidates)
        horizon = max(candidate.horizon for candidate in candidates)
        actions = np.zeros((candidate_count, horizon, self.config.action_dim), dtype=np.float32)
        action_mask = np.zeros((candidate_count, horizon), dtype=bool)
        for index, candidate in enumerate(candidates):
            candidate_actions = np.asarray(candidate.actions, dtype=np.float32)
            actions[index, : candidate.horizon] = candidate_actions
            action_mask[index, : candidate.horizon] = True
        observation_state = np.asarray(observation.state, dtype=np.float32)
        observation_state = (
            observation_state - self.normalization["observation_mean"]
        ) / self.normalization["observation_std"]
        actions = (actions - self.normalization["action_mean"]) / self.normalization[
            "action_std"
        ]
        actions *= action_mask[..., None]
        visual_features = extract_visual_features(
            self.visual_encoder,
            self._images(observation),
            device=self.device,
        )
        return {
            "observation_state": torch.from_numpy(observation_state)
            .to(self.device)
            .repeat(candidate_count, 1),
            "visual_features": torch.from_numpy(visual_features)
            .to(self.device)
            .unsqueeze(0)
            .repeat(candidate_count, 1, 1),
            "task_index": torch.full(
                (candidate_count,),
                task_index,
                dtype=torch.long,
                device=self.device,
            ),
            "actions": torch.from_numpy(actions).to(self.device),
            "action_mask": torch.from_numpy(action_mask).to(self.device),
        }

    @torch.inference_mode()
    def score(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
        *,
        task: str,
    ) -> tuple[dict[str, LearnedCandidateScore], dict[str, Any]]:
        start = time.perf_counter()
        inputs = self._inputs(observation, candidates, task=task)
        probabilities = []
        progress = []
        aleatoric = []
        for item in self.seed_models:
            world = item["world_model"](**inputs)
            logits = item["learned_verifier"](
                world["future"],
                inputs["action_mask"],
                inputs["actions"],
                inputs["task_index"],
            )
            probabilities.append((logits / item["temperatures"]).sigmoid())
            progress.append(world["progress_delta"].sigmoid())
            variance = world["future_log_variance"].exp()
            mask = inputs["action_mask"][..., None]
            mean_variance = (variance * mask).sum(dim=(1, 2)) / (
                mask.sum(dim=(1, 2)).clamp_min(1) * variance.shape[-1]
            )
            aleatoric.append(mean_variance / (1.0 + mean_variance))
        probability_tensor = torch.stack(probabilities)
        mean_probability = probability_tensor.mean(dim=0)
        epistemic = probability_tensor.std(dim=0, unbiased=False).amax(dim=-1)
        aleatoric_tensor = torch.stack(aleatoric).mean(dim=0)
        uncertainty = (epistemic + 0.5 * aleatoric_tensor).clamp(0.0, 1.0)
        expected_progress = 0.5 * torch.stack(progress).mean(dim=0) + 0.5 * mean_probability[
            :, 7
        ]
        scores = {}
        for index, candidate in enumerate(candidates):
            scores[candidate.candidate_id] = LearnedCandidateScore(
                candidate_id=candidate.candidate_id,
                event_probabilities=tuple(float(value) for value in mean_probability[index]),
                expected_progress=float(expected_progress[index].clamp(0.0, 1.0)),
                task_success_probability=float(mean_probability[index, 7]),
                epistemic_uncertainty=float(epistemic[index]),
                aleatoric_uncertainty=float(aleatoric_tensor[index]),
                uncertainty=float(uncertainty[index]),
                per_seed_probabilities=tuple(
                    tuple(float(value) for value in seed_probability[index])
                    for seed_probability in probability_tensor
                ),
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        diagnostics = {
            "ensemble_seeds": list(self.seeds),
            "candidate_count": len(candidates),
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "event_names": list(EVENT_NAMES),
        }
        return scores, diagnostics

    @torch.inference_mode()
    def score_variant(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
        *,
        task: str,
        verifier: str,
    ) -> tuple[dict[str, LearnedCandidateScore], dict[str, Any]]:
        """Score a frozen online verifier variant through the common contract."""
        if verifier == "learned_future":
            return self.score(observation, candidates, task=task)
        model_key_by_variant = {
            "current_only": "current_verifier",
            "action_only": "action_verifier",
        }
        if verifier not in model_key_by_variant:
            raise ValueError(f"Unsupported online verifier variant: {verifier}")

        start = time.perf_counter()
        inputs = self._inputs(observation, candidates, task=task)
        probability_batches = []
        model_key = model_key_by_variant[verifier]
        for item in self.seed_models:
            logits = item[model_key](
                inputs["observation_state"],
                inputs["visual_features"],
                inputs["task_index"],
                inputs["actions"],
                inputs["action_mask"],
            )
            temperatures = item["variant_temperatures"][verifier]
            probability_batches.append((logits / temperatures).sigmoid())

        probability_tensor = torch.stack(probability_batches)
        mean_probability = probability_tensor.mean(dim=0)
        epistemic = probability_tensor.std(dim=0, unbiased=False).amax(dim=-1)
        scores = {}
        for index, candidate in enumerate(candidates):
            probabilities = tuple(float(value) for value in mean_probability[index])
            progress_proxy = float(mean_probability[index, 7])
            scores[candidate.candidate_id] = LearnedCandidateScore(
                candidate_id=candidate.candidate_id,
                event_probabilities=probabilities,
                expected_progress=progress_proxy,
                task_success_probability=progress_proxy,
                epistemic_uncertainty=float(epistemic[index]),
                aleatoric_uncertainty=0.0,
                uncertainty=float(epistemic[index].clamp(0.0, 1.0)),
                per_seed_probabilities=tuple(
                    tuple(float(value) for value in seed_probability[index])
                    for seed_probability in probability_tensor
                ),
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        diagnostics = {
            "ensemble_seeds": list(self.seeds),
            "candidate_count": len(candidates),
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "event_names": list(EVENT_NAMES),
            "verifier_variant": verifier,
            "future_rollout_used": False,
            "aleatoric_uncertainty_available": False,
            "progress_source": "task_success_probability_proxy",
        }
        return scores, diagnostics
