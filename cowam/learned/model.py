"""LeWorldModel-derived joint-action latent dynamics for two-arm CoWAM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class LearnedCoWAMConfig:
    state_dim: int = 14
    action_dim: int = 14
    agent_action_dim: int = 7
    visual_dim: int = 192
    camera_count: int = 4
    future_dim: int = 49
    label_dim: int = 8
    task_count: int = 3
    hidden_dim: int = 192
    max_horizon: int = 32
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.action_dim != 2 * self.agent_action_dim:
            raise ValueError("action_dim must contain exactly two equal-size agent actions")
        for name in (
            "state_dim",
            "action_dim",
            "agent_action_dim",
            "visual_dim",
            "camera_count",
            "future_dim",
            "label_dim",
            "task_count",
            "hidden_dim",
            "max_horizon",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JointActionEncoder(nn.Module):
    """Encode left/right actions with explicit identity and temporal position."""

    def __init__(self, config: LearnedCoWAMConfig) -> None:
        super().__init__()
        self.config = config
        self.left_projection = nn.Linear(config.agent_action_dim, config.hidden_dim)
        self.right_projection = nn.Linear(config.agent_action_dim, config.hidden_dim)
        self.agent_identity = nn.Parameter(torch.empty(2, config.hidden_dim))
        self.time_embedding = nn.Parameter(
            torch.empty(config.max_horizon, config.hidden_dim)
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        nn.init.normal_(self.agent_identity, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)

    def forward(
        self,
        actions: torch.Tensor,
        *,
        agent_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if actions.ndim != 3 or actions.shape[-1] != self.config.action_dim:
            raise ValueError(
                f"Expected actions [batch, time, {self.config.action_dim}], "
                f"got {tuple(actions.shape)}"
            )
        horizon = actions.shape[1]
        if horizon > self.config.max_horizon:
            raise ValueError(
                f"Action horizon {horizon} exceeds configured maximum "
                f"{self.config.max_horizon}"
            )
        left, right = actions.split(self.config.agent_action_dim, dim=-1)
        if agent_mask is not None:
            if agent_mask.shape != (actions.shape[0], 2):
                raise ValueError("agent_mask must have shape [batch, 2]")
            left = left * agent_mask[:, 0, None, None]
            right = right * agent_mask[:, 1, None, None]
        left_token = self.left_projection(left) + self.agent_identity[0]
        right_token = self.right_projection(right) + self.agent_identity[1]
        fused = self.fusion(torch.cat((left_token, right_token), dim=-1))
        return fused + self.time_embedding[:horizon]


class ObservationEncoder(nn.Module):
    """Fuse state, frozen visual features, camera identity, and task identity."""

    def __init__(self, config: LearnedCoWAMConfig) -> None:
        super().__init__()
        self.config = config
        self.state_projection = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
        )
        self.visual_projection = nn.Linear(config.visual_dim, config.hidden_dim)
        self.camera_identity = nn.Parameter(
            torch.empty(config.camera_count, config.hidden_dim)
        )
        self.task_embedding = nn.Embedding(config.task_count, config.hidden_dim)
        self.output = nn.Sequential(
            nn.Linear(3 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        nn.init.normal_(self.camera_identity, std=0.02)

    def forward(
        self,
        observation_state: torch.Tensor,
        visual_features: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        if observation_state.ndim != 2 or observation_state.shape[-1] != self.config.state_dim:
            raise ValueError("observation_state must have shape [batch, state_dim]")
        expected_visual = (observation_state.shape[0], self.config.camera_count)
        if visual_features.ndim != 3 or visual_features.shape[:2] != expected_visual:
            raise ValueError(
                "visual_features must have shape "
                f"[batch, {self.config.camera_count}, visual_dim]"
            )
        if visual_features.shape[-1] != self.config.visual_dim:
            raise ValueError(
                f"Expected visual feature dimension {self.config.visual_dim}, "
                f"got {visual_features.shape[-1]}"
            )
        if task_index.shape != (observation_state.shape[0],):
            raise ValueError("task_index must have shape [batch]")
        state_token = self.state_projection(observation_state)
        camera_tokens = self.visual_projection(visual_features) + self.camera_identity
        visual_token = camera_tokens.mean(dim=1)
        task_token = self.task_embedding(task_index)
        return self.output(torch.cat((state_token, visual_token, task_token), dim=-1))


def _last_valid(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lengths = mask.long().sum(dim=1).clamp_min(1)
    index = lengths.sub(1).view(-1, 1, 1).expand(-1, 1, sequence.shape[-1])
    return sequence.gather(1, index).squeeze(1)


class LeWorldModelCoWAM(nn.Module):
    """Autoregress latent dynamics and structured futures from 14-D actions."""

    def __init__(self, config: LearnedCoWAMConfig) -> None:
        super().__init__()
        self.config = config
        self.observation_encoder = ObservationEncoder(config)
        self.action_encoder = JointActionEncoder(config)
        self.dynamics = nn.GRUCell(config.hidden_dim, config.hidden_dim)
        self.latent_norm = nn.LayerNorm(config.hidden_dim)
        self.future_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.future_dim),
        )
        self.log_variance_head = nn.Linear(config.hidden_dim, config.future_dim)
        self.event_head = nn.Linear(config.hidden_dim, config.label_dim)
        self.progress_head = nn.Linear(config.hidden_dim, 1)
        self.dropout = nn.Dropout(config.dropout)

    def rollout(
        self,
        observation_state: torch.Tensor,
        visual_features: torch.Tensor,
        task_index: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        agent_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if action_mask is None:
            action_mask = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
        if action_mask.shape != actions.shape[:2]:
            raise ValueError("action_mask must match the action batch and time dimensions")
        action_mask = action_mask.bool()
        hidden = self.observation_encoder(observation_state, visual_features, task_index)
        action_tokens = self.action_encoder(actions, agent_mask=agent_mask)
        latents = []
        for step in range(actions.shape[1]):
            updated = self.dynamics(action_tokens[:, step], hidden)
            hidden = torch.where(action_mask[:, step, None], updated, hidden)
            latents.append(self.latent_norm(self.dropout(hidden)))
        latent = torch.stack(latents, dim=1)
        pooled = _last_valid(latent, action_mask)
        return {
            "latent": latent,
            "future": self.future_head(latent),
            "future_log_variance": self.log_variance_head(latent).clamp(-8.0, 5.0),
            "event_logits": self.event_head(pooled),
            "progress_delta": self.progress_head(pooled).squeeze(-1),
        }

    def forward(
        self,
        observation_state: torch.Tensor,
        visual_features: torch.Tensor,
        task_index: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.rollout(
            observation_state,
            visual_features,
            task_index,
            actions,
            action_mask,
        )


class _ObservationActionVerifier(nn.Module):
    def __init__(self, config: LearnedCoWAMConfig, *, use_observation: bool) -> None:
        super().__init__()
        self.config = config
        self.use_observation = use_observation
        self.action_encoder = JointActionEncoder(config)
        self.observation_encoder = ObservationEncoder(config) if use_observation else None
        input_dim = 2 * config.hidden_dim if use_observation else config.hidden_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.label_dim),
        )

    def forward(
        self,
        observation_state: torch.Tensor,
        visual_features: torch.Tensor,
        task_index: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        action_tokens = self.action_encoder(actions)
        action_token = _last_valid(action_tokens, action_mask.bool())
        if self.observation_encoder is None:
            combined = action_token
        else:
            observation_token = self.observation_encoder(
                observation_state, visual_features, task_index
            )
            combined = torch.cat((observation_token, action_token), dim=-1)
        return self.network(combined)


class CurrentOnlyVerifier(_ObservationActionVerifier):
    """Current observation plus candidate action, without a future rollout."""

    def __init__(self, config: LearnedCoWAMConfig) -> None:
        super().__init__(config, use_observation=True)


class ActionOnlyVerifier(_ObservationActionVerifier):
    """Candidate action baseline without visual or state context."""

    def __init__(self, config: LearnedCoWAMConfig) -> None:
        super().__init__(config, use_observation=False)


class FutureVerifier(nn.Module):
    """Score coordination from predicted or Oracle structured future sequences."""

    def __init__(self, config: LearnedCoWAMConfig, *, use_action: bool = False) -> None:
        super().__init__()
        self.config = config
        self.use_action = use_action
        self.future_projection = nn.Linear(config.future_dim, config.hidden_dim)
        self.action_encoder = JointActionEncoder(config) if use_action else None
        self.task_embedding = nn.Embedding(config.task_count, config.hidden_dim)
        self.dynamics = nn.GRU(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            batch_first=True,
        )
        self.event_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.label_dim),
        )

    def forward(
        self,
        future: torch.Tensor,
        future_mask: torch.Tensor,
        actions: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        if future.ndim != 3 or future.shape[-1] != self.config.future_dim:
            raise ValueError("future must have shape [batch, time, future_dim]")
        if future_mask.shape != future.shape[:2]:
            raise ValueError("future_mask must match future batch and time dimensions")
        token = self.future_projection(future) + self.task_embedding(task_index)[:, None]
        if self.action_encoder is not None:
            token = token + self.action_encoder(actions)
        encoded, _ = self.dynamics(token)
        return self.event_head(_last_valid(encoded, future_mask.bool()))
