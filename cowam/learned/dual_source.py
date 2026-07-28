"""Task-agnostic shared-head verifier for structured and X-WAM futures."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from ..xwam_runtime import XWAMGeneratedSample
from .lewm_encoder import extract_visual_features


@dataclass(frozen=True, slots=True)
class DualSourceVerifierConfig:
    structured_dim: int = 65
    state_dim: int = 14
    action_dim: int = 14
    agent_action_dim: int = 7
    visual_dim: int = 192
    xwam_view_count: int = 3
    xwam_proprio_dim: int = 16
    depth_geometry_dim: int = 8
    label_dim: int = 8
    hidden_dim: int = 192
    max_action_horizon: int = 32
    dropout: float = 0.1
    future_action_residual_weight: float = 1.0
    independent_baseline_action_adapters: bool = False
    method_current_residual_fusion: bool = False
    zero_initialize_future_correction_output: bool = True
    structured_current_fusion_weight: float = 1.0
    structured_future_fusion_weight: float = 1.0
    xwam_current_fusion_weight: float = 1.0
    xwam_future_fusion_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.action_dim != 2 * self.agent_action_dim:
            raise ValueError("action_dim must contain two equal-size agent actions")
        for name, value in asdict(self).items():
            if name in {
                "dropout",
                "future_action_residual_weight",
                "independent_baseline_action_adapters",
                "method_current_residual_fusion",
                "zero_initialize_future_correction_output",
                "structured_current_fusion_weight",
                "structured_future_fusion_weight",
                "xwam_current_fusion_weight",
                "xwam_future_fusion_weight",
            }:
                continue
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.future_action_residual_weight <= 1.0:
            raise ValueError("future_action_residual_weight must be in [0, 1]")
        if not isinstance(self.independent_baseline_action_adapters, bool):
            raise ValueError("independent_baseline_action_adapters must be boolean")
        if not isinstance(self.method_current_residual_fusion, bool):
            raise ValueError("method_current_residual_fusion must be boolean")
        if not isinstance(self.zero_initialize_future_correction_output, bool):
            raise ValueError("zero_initialize_future_correction_output must be boolean")
        if self.method_current_residual_fusion and not (self.independent_baseline_action_adapters):
            raise ValueError(
                "method_current_residual_fusion requires independent baseline adapters"
            )
        for source in ("structured", "xwam"):
            weights = (
                getattr(self, f"{source}_current_fusion_weight"),
                getattr(self, f"{source}_future_fusion_weight"),
            )
            if not np.isfinite(weights).all() or min(weights) < 0.0:
                raise ValueError("Fusion weights must be finite and non-negative")
            if self.method_current_residual_fusion and max(weights) == 0.0:
                raise ValueError(f"{source} fusion must retain at least one input")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _last_valid(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if sequence.ndim != 3 or mask.shape != sequence.shape[:2]:
        raise ValueError("Sequence and mask dimensions do not match")
    lengths = mask.long().sum(dim=1)
    if torch.any(lengths <= 0):
        raise ValueError("Every sequence must contain at least one valid element")
    index = lengths.sub(1).view(-1, 1, 1).expand(-1, 1, sequence.shape[-1])
    return sequence.gather(1, index).squeeze(1)


def structured_inference_mask(
    action_mask: torch.Tensor, predicted_future: torch.Tensor
) -> torch.Tensor:
    """Return the deployment-available validity mask for a predicted future."""
    if action_mask.ndim != 2 or predicted_future.ndim != 3:
        raise ValueError("Structured action mask/future ranks do not match")
    if action_mask.shape != predicted_future.shape[:2]:
        raise ValueError("Structured action mask/future dimensions do not match")
    return action_mask.bool()


def depth_geometry_descriptors(depth: np.ndarray) -> np.ndarray:
    """Extract deterministic per-frame/view geometry proxies from RGB depth maps."""
    depth = np.asarray(depth)
    if depth.ndim != 6 or depth.shape[-1] != 3 or depth.dtype != np.uint8:
        raise ValueError("depth must be uint8 [candidate,time,view,height,width,3]")
    gray = depth.astype(np.float32).mean(axis=-1) / 255.0
    height, width = gray.shape[-2:]
    center = gray[
        ...,
        height // 4 : max(height // 4 + 1, 3 * height // 4),
        width // 4 : max(width // 4 + 1, 3 * width // 4),
    ]
    gradient_x = np.abs(np.diff(gray, axis=-1)).mean(axis=(-2, -1))
    gradient_y = np.abs(np.diff(gray, axis=-2)).mean(axis=(-2, -1))
    flattened = gray.reshape(*gray.shape[:3], -1)
    descriptors = np.stack(
        (
            flattened.mean(axis=-1),
            flattened.std(axis=-1),
            np.quantile(flattened, 0.1, axis=-1),
            np.quantile(flattened, 0.5, axis=-1),
            np.quantile(flattened, 0.9, axis=-1),
            center.mean(axis=(-2, -1)),
            gradient_x,
            gradient_y,
        ),
        axis=-1,
    )
    return np.ascontiguousarray(descriptors, dtype=np.float32)


def _batched_visual_features(
    encoder: nn.Module,
    images: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("Visual feature batch size must be positive")
    batches = [
        extract_visual_features(encoder, images[start : start + batch_size], device=device)
        for start in range(0, len(images), batch_size)
    ]
    return np.concatenate(batches, axis=0)


def extract_xwam_future_features(
    encoder: nn.Module,
    samples: tuple[XWAMGeneratedSample, ...],
    *,
    device: torch.device,
    batch_size: int = 24,
) -> dict[str, np.ndarray]:
    if not samples:
        raise ValueError("At least one X-WAM sample is required")
    rgb = np.stack([sample.rgb_futures for sample in samples])
    depth = np.stack([sample.depth_futures for sample in samples])
    predicted_proprios = np.stack([sample.predicted_proprios for sample in samples])
    if rgb.shape[:3] != depth.shape[:3] or rgb.shape[2] != 3:
        raise ValueError("X-WAM futures must share candidate/time and contain three views")
    candidate_count, frame_count, view_count = rgb.shape[:3]

    def encode(images: np.ndarray) -> np.ndarray:
        flattened = images.reshape(-1, *images.shape[-3:])
        features = _batched_visual_features(
            encoder,
            flattened,
            device=device,
            batch_size=batch_size,
        )
        return np.ascontiguousarray(
            features.reshape(candidate_count, frame_count, view_count, -1),
            dtype=np.float32,
        )

    return {
        "rgb_features": encode(rgb),
        "depth_features": encode(depth),
        "depth_geometry": depth_geometry_descriptors(depth),
        "predicted_proprios": np.ascontiguousarray(predicted_proprios, dtype=np.float32),
        "future_mask": np.ones((candidate_count, frame_count), dtype=bool),
    }


class _ActionAdapter(nn.Module):
    def __init__(self, config: DualSourceVerifierConfig) -> None:
        super().__init__()
        self.config = config
        self.left = nn.Linear(config.agent_action_dim, config.hidden_dim)
        self.right = nn.Linear(config.agent_action_dim, config.hidden_dim)
        self.identity = nn.Parameter(torch.empty(2, config.hidden_dim))
        self.fuse = nn.Sequential(
            nn.Linear(2 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.temporal = nn.GRU(config.hidden_dim, config.hidden_dim, batch_first=True)
        nn.init.normal_(self.identity, std=0.02)

    def forward(
        self,
        actions: torch.Tensor,
        mask: torch.Tensor,
        *,
        agent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if actions.ndim != 3 or actions.shape[-1] != self.config.action_dim:
            raise ValueError("actions must have shape [batch,time,action_dim]")
        if mask.shape != actions.shape[:2] or actions.shape[1] > self.config.max_action_horizon:
            raise ValueError("action mask or horizon violates the verifier contract")
        left, right = actions.split(self.config.agent_action_dim, dim=-1)
        if agent_mask is not None:
            if agent_mask.shape != (actions.shape[0], 2):
                raise ValueError("agent_mask must have shape [batch,2]")
            left = left * agent_mask[:, 0, None, None]
            right = right * agent_mask[:, 1, None, None]
        token = self.fuse(
            torch.cat(
                (
                    self.left(left) + self.identity[0],
                    self.right(right) + self.identity[1],
                ),
                -1,
            )
        )
        encoded, _ = self.temporal(token)
        return _last_valid(encoded, mask.bool())


class _StructuredAdapter(nn.Module):
    def __init__(self, config: DualSourceVerifierConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Sequential(
            nn.Linear(config.structured_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.temporal = nn.GRU(config.hidden_dim, config.hidden_dim, batch_first=True)

    def forward(self, future: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if future.ndim != 3 or future.shape[-1] != self.config.structured_dim:
            raise ValueError("structured future has an incompatible shape")
        encoded, _ = self.temporal(self.projection(future))
        return _last_valid(encoded, mask.bool())


class _XWAMAdapter(nn.Module):
    def __init__(self, config: DualSourceVerifierConfig) -> None:
        super().__init__()
        self.config = config
        self.rgb = nn.Linear(config.visual_dim, config.hidden_dim)
        self.depth = nn.Linear(config.visual_dim, config.hidden_dim)
        self.geometry = nn.Linear(config.depth_geometry_dim, config.hidden_dim)
        self.proprio = nn.Linear(config.xwam_proprio_dim, config.hidden_dim)
        self.view_identity = nn.Parameter(torch.empty(config.xwam_view_count, config.hidden_dim))
        self.fuse = nn.Sequential(
            nn.Linear(4 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.temporal = nn.GRU(config.hidden_dim, config.hidden_dim, batch_first=True)
        nn.init.normal_(self.view_identity, std=0.02)

    def forward(
        self,
        rgb_features: torch.Tensor,
        depth_features: torch.Tensor,
        depth_geometry: torch.Tensor,
        predicted_proprios: torch.Tensor,
        future_mask: torch.Tensor,
    ) -> torch.Tensor:
        prefix = predicted_proprios.shape[:2]
        expected_visual = (*prefix, self.config.xwam_view_count, self.config.visual_dim)
        expected_geometry = (
            *prefix,
            self.config.xwam_view_count,
            self.config.depth_geometry_dim,
        )
        if rgb_features.shape != expected_visual or depth_features.shape != expected_visual:
            raise ValueError("X-WAM RGB/depth feature shape violates the verifier contract")
        if depth_geometry.shape != expected_geometry:
            raise ValueError("X-WAM depth geometry shape violates the verifier contract")
        if predicted_proprios.shape[-1] != self.config.xwam_proprio_dim:
            raise ValueError("X-WAM proprio future has an incompatible shape")
        identity = self.view_identity[None, None]
        rgb = (self.rgb(rgb_features) + identity).mean(dim=2)
        depth = (self.depth(depth_features) + identity).mean(dim=2)
        geometry = (self.geometry(depth_geometry) + identity).mean(dim=2)
        proprio = self.proprio(predicted_proprios)
        encoded, _ = self.temporal(self.fuse(torch.cat((rgb, depth, geometry, proprio), -1)))
        return _last_valid(encoded, future_mask.bool())


class _CoordinationHead(nn.Module):
    def __init__(self, config: DualSourceVerifierConfig) -> None:
        super().__init__()
        self.events = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.label_dim),
        )
        self.progress = nn.Linear(config.hidden_dim, 1)

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "event_logits": self.events(latent),
            "progress_delta": self.progress(latent).squeeze(-1),
        }


class DualSourceCoordinationVerifier(nn.Module):
    """Map both world-model sources through one shared coordination head."""

    def __init__(self, config: DualSourceVerifierConfig) -> None:
        super().__init__()
        self.config = config
        self.structured_actions = _ActionAdapter(config)
        self.xwam_actions = _ActionAdapter(config)
        self.structured = _StructuredAdapter(config)
        self.xwam = _XWAMAdapter(config)
        self.shared_head = _CoordinationHead(config)
        self.source_identity = nn.Parameter(torch.empty(2, config.hidden_dim))
        self.current_state = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.current_visual = nn.Linear(config.visual_dim, config.hidden_dim)
        self.current_view_identity = nn.Parameter(
            torch.empty(config.xwam_view_count, config.hidden_dim)
        )
        self.current_fuse = nn.Sequential(
            nn.Linear(3 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.current_head = _CoordinationHead(config)
        self.action_head = _CoordinationHead(config)
        if config.independent_baseline_action_adapters:
            self.current_actions = nn.ModuleDict(
                {source: _ActionAdapter(config) for source in ("structured", "xwam")}
            )
            self.action_only_actions = nn.ModuleDict(
                {source: _ActionAdapter(config) for source in ("structured", "xwam")}
            )
            self.current_source_identity = nn.Parameter(torch.empty(2, config.hidden_dim))
            self.action_source_identity = nn.Parameter(torch.empty(2, config.hidden_dim))
            nn.init.normal_(self.current_source_identity, std=0.02)
            nn.init.normal_(self.action_source_identity, std=0.02)
        else:
            self.current_actions = None
            self.action_only_actions = None
            self.register_parameter("current_source_identity", None)
            self.register_parameter("action_source_identity", None)
        nn.init.normal_(self.current_view_identity, std=0.02)
        nn.init.normal_(self.source_identity, std=0.02)
        if (
            config.method_current_residual_fusion
            and config.zero_initialize_future_correction_output
        ):
            nn.init.zeros_(self.shared_head.events[-1].weight)
            nn.init.zeros_(self.shared_head.events[-1].bias)
            nn.init.zeros_(self.shared_head.progress.weight)
            nn.init.zeros_(self.shared_head.progress.bias)

    def combine_with_current(
        self,
        future_output: dict[str, torch.Tensor],
        current_output: dict[str, torch.Tensor],
        *,
        source: str,
    ) -> dict[str, torch.Tensor]:
        """Add a future correction to the frozen current baseline when enabled."""
        if not self.config.method_current_residual_fusion:
            return future_output
        if source not in {"structured", "xwam"}:
            raise ValueError("source must be 'structured' or 'xwam'")
        if future_output.keys() != current_output.keys():
            raise ValueError("Future and current outputs must expose identical keys")
        combined = {}
        for name, future_value in future_output.items():
            current_value = current_output[name]
            if future_value.shape != current_value.shape:
                raise ValueError(f"Future/current output shape mismatch for {name}")
            current_weight = getattr(self.config, f"{source}_current_fusion_weight")
            future_weight = getattr(self.config, f"{source}_future_fusion_weight")
            combined[name] = current_weight * current_value + future_weight * future_value
        return combined

    def _source_components(self, source: str) -> tuple[_ActionAdapter, torch.Tensor]:
        if source == "structured":
            return self.structured_actions, self.source_identity[0]
        if source == "xwam":
            return self.xwam_actions, self.source_identity[1]
        raise ValueError("source must be 'structured' or 'xwam'")

    def _baseline_components(
        self,
        source: str,
        *,
        baseline: str,
    ) -> tuple[_ActionAdapter, torch.Tensor]:
        method_adapter, method_identity = self._source_components(source)
        if not self.config.independent_baseline_action_adapters:
            return method_adapter, method_identity
        source_index = 0 if source == "structured" else 1
        if baseline == "current":
            if self.current_actions is None or self.current_source_identity is None:
                raise RuntimeError("Independent current baseline modules are missing")
            return self.current_actions[source], self.current_source_identity[source_index]
        if baseline == "action":
            if self.action_only_actions is None or self.action_source_identity is None:
                raise RuntimeError("Independent action baseline modules are missing")
            return (
                self.action_only_actions[source],
                self.action_source_identity[source_index],
            )
        raise ValueError("baseline must be 'current' or 'action'")

    def _source_output(
        self,
        source_latent: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        source: str,
        agent_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        action_adapter, source_identity = self._source_components(source)
        action_latent = action_adapter(actions, action_mask, agent_mask=agent_mask)
        return self.shared_head(
            source_latent
            + self.config.future_action_residual_weight * action_latent
            + source_identity
        )

    def forward_structured(
        self,
        future: torch.Tensor,
        future_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        agent_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self._source_output(
            self.structured(future, future_mask),
            actions,
            action_mask,
            source="structured",
            agent_mask=agent_mask,
        )

    def forward_xwam(
        self,
        rgb_features: torch.Tensor,
        depth_features: torch.Tensor,
        depth_geometry: torch.Tensor,
        predicted_proprios: torch.Tensor,
        future_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        agent_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        source = self.xwam(
            rgb_features,
            depth_features,
            depth_geometry,
            predicted_proprios,
            future_mask,
        )
        return self._source_output(
            source,
            actions,
            action_mask,
            source="xwam",
            agent_mask=agent_mask,
        )

    def forward_current_action(
        self,
        observation_state: torch.Tensor,
        current_rgb_features: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        source: str = "structured",
        agent_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        expected = (
            observation_state.shape[0],
            self.config.xwam_view_count,
            self.config.visual_dim,
        )
        if observation_state.shape[-1] != self.config.state_dim:
            raise ValueError("Current state has an incompatible shape")
        if current_rgb_features.shape != expected:
            raise ValueError("Current RGB features have an incompatible shape")
        visual = (
            self.current_visual(current_rgb_features) + self.current_view_identity[None]
        ).mean(dim=1)
        action_adapter, source_identity = self._baseline_components(source, baseline="current")
        latent = self.current_fuse(
            torch.cat(
                (
                    self.current_state(observation_state),
                    visual,
                    action_adapter(actions, action_mask, agent_mask=agent_mask) + source_identity,
                ),
                dim=-1,
            )
        )
        return self.current_head(latent)

    def forward_action_only(
        self,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        source: str,
        agent_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        action_adapter, source_identity = self._baseline_components(source, baseline="action")
        latent = action_adapter(actions, action_mask, agent_mask=agent_mask) + source_identity
        return self.action_head(latent)
