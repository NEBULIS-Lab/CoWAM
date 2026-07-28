"""Versioned contracts shared across CoWAM components."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any

SCHEMA_VERSION = "0.1.0"


class FutureSource(str, Enum):
    ORACLE = "oracle"
    WORLD_MODEL = "world_model"


class CoordinationFailure(str, Enum):
    COLLISION = "collision"
    SYNCHRONIZATION = "synchronization"
    OBJECT_CONSISTENCY = "object_consistency"
    ROLE_COMPATIBILITY = "role_compatibility"
    IRRECOVERABLE = "irrecoverable"
    NO_PROGRESS = "no_progress"


@dataclass(frozen=True, slots=True)
class AgentActionSpec:
    name: str
    arm_dof: int
    gripper_dof: int = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AgentActionSpec.name must not be empty")
        if self.arm_dof <= 0 or self.gripper_dof < 0:
            raise ValueError("Action dimensions must be non-negative and arm_dof must be positive")

    @property
    def dimension(self) -> int:
        return self.arm_dof + self.gripper_dof


@dataclass(frozen=True, slots=True)
class ActionSpec:
    representation: str
    agents: tuple[AgentActionSpec, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.representation:
            raise ValueError("ActionSpec.representation must not be empty")
        if not self.agents:
            raise ValueError("ActionSpec requires at least one agent")
        names = [agent.name for agent in self.agents]
        if len(names) != len(set(names)):
            raise ValueError(f"Agent names must be unique, got {names}")

    @property
    def dimension(self) -> int:
        return sum(agent.dimension for agent in self.agents)

    def split(self, vector: Sequence[float]) -> dict[str, tuple[float, ...]]:
        if len(vector) != self.dimension:
            raise ValueError(f"Expected action dimension {self.dimension}, got {len(vector)}")
        result: dict[str, tuple[float, ...]] = {}
        offset = 0
        for agent in self.agents:
            result[agent.name] = tuple(float(x) for x in vector[offset : offset + agent.dimension])
            offset += agent.dimension
        return result

    def merge(self, actions: Mapping[str, Sequence[float]]) -> tuple[float, ...]:
        expected = {agent.name for agent in self.agents}
        if set(actions) != expected:
            raise ValueError(f"Expected actions for {sorted(expected)}, got {sorted(actions)}")
        merged: list[float] = []
        for agent in self.agents:
            values = actions[agent.name]
            if len(values) != agent.dimension:
                raise ValueError(
                    f"Agent {agent.name!r} expects dimension {agent.dimension}, got {len(values)}"
                )
            merged.extend(float(x) for x in values)
        return tuple(merged)


ROBOTWIN_QPOS_14 = ActionSpec(
    representation="qpos",
    agents=(
        AgentActionSpec(name="left", arm_dof=6, gripper_dof=1),
        AgentActionSpec(name="right", arm_dof=6, gripper_dof=1),
    ),
)

ROBOTWIN_EE_16 = ActionSpec(
    representation="absolute_dual_ee_xyz_quaternion_wxyz_gripper",
    agents=(
        AgentActionSpec(name="left", arm_dof=7, gripper_dof=1),
        AgentActionSpec(name="right", arm_dof=7, gripper_dof=1),
    ),
)


@dataclass(frozen=True, slots=True)
class Observation:
    episode_id: str
    step: int
    instruction: str
    state: tuple[float, ...]
    sensors: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("Observation.step must be non-negative")


@dataclass(frozen=True, slots=True)
class JointActionCandidate:
    candidate_id: str
    actions: tuple[tuple[float, ...], ...]
    action_spec: ActionSpec = ROBOTWIN_QPOS_14
    policy_score: float = 0.0
    generation_seed: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must not be empty")
        if not self.actions:
            raise ValueError("A candidate must contain at least one action")
        for index, action in enumerate(self.actions):
            if len(action) != self.action_spec.dimension:
                raise ValueError(
                    f"Action {index} has dimension {len(action)}; "
                    f"expected {self.action_spec.dimension}"
                )
            if not all(math.isfinite(float(value)) for value in action):
                raise ValueError(f"Action {index} contains a non-finite value")
        if not math.isfinite(self.policy_score):
            raise ValueError("policy_score must be finite")

    @property
    def horizon(self) -> int:
        return len(self.actions)

    @classmethod
    def from_sequence(
        cls,
        candidate_id: str,
        actions: Sequence[Sequence[float]],
        **kwargs: Any,
    ) -> JointActionCandidate:
        return cls(
            candidate_id=candidate_id,
            actions=tuple(tuple(float(value) for value in action) for action in actions),
            **kwargs,
        )


@dataclass(frozen=True, slots=True)
class FutureFrame:
    step: int
    state: tuple[float, ...]
    agent_states: Mapping[str, Any] = field(default_factory=dict)
    object_states: Mapping[str, Any] = field(default_factory=dict)
    contacts: tuple[Mapping[str, Any], ...] = ()
    progress: float | None = None

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("FutureFrame.step must be non-negative")


@dataclass(frozen=True, slots=True)
class PredictedFuture:
    candidate_id: str
    source: FutureSource
    frames: tuple[FutureFrame, ...]
    uncertainty: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError("PredictedFuture.frames must not be empty")
        _validate_probability("uncertainty", self.uncertainty)


@dataclass(frozen=True, slots=True)
class CoordinationLabels:
    candidate_id: str
    coordination_valid: bool
    task_success: bool
    failure_modes: tuple[CoordinationFailure, ...] = ()
    collision_free: bool = True
    synchronized: bool = True
    object_consistent: bool = True
    role_compatible: bool = True
    recoverable: bool = True
    progress_made: bool = True
    progress_delta: float = 0.0
    terminal_failure: bool = False
    min_inter_agent_distance: float | None = None
    event_timestamps: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if len(self.failure_modes) != len(set(self.failure_modes)):
            raise ValueError("failure_modes must be unique")
        status_by_failure = {
            CoordinationFailure.COLLISION: self.collision_free,
            CoordinationFailure.SYNCHRONIZATION: self.synchronized,
            CoordinationFailure.OBJECT_CONSISTENCY: self.object_consistent,
            CoordinationFailure.ROLE_COMPATIBILITY: self.role_compatible,
            CoordinationFailure.IRRECOVERABLE: self.recoverable,
            CoordinationFailure.NO_PROGRESS: self.progress_made,
        }
        expected_failures = {failure for failure, passed in status_by_failure.items() if not passed}
        if set(self.failure_modes) != expected_failures:
            raise ValueError(
                "failure_modes must exactly match failed coordination sublabels: "
                f"expected {sorted(failure.value for failure in expected_failures)}"
            )
        derived_validity = all(status_by_failure.values())
        if self.coordination_valid != derived_validity:
            raise ValueError(
                "coordination_valid must equal the conjunction of coordination sublabels"
            )
        if self.terminal_failure and self.recoverable:
            raise ValueError("terminal_failure requires recoverable=False")
        if not math.isfinite(self.progress_delta):
            raise ValueError("progress_delta must be finite")
        if self.min_inter_agent_distance is not None and (
            not math.isfinite(self.min_inter_agent_distance)
            or self.min_inter_agent_distance < 0.0
        ):
            raise ValueError("min_inter_agent_distance must be finite and non-negative")
        invalid_timestamp = any(
            not math.isfinite(float(timestamp)) or timestamp < 0.0
            for timestamp in self.event_timestamps.values()
        )
        if invalid_timestamp:
            raise ValueError("event_timestamps must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class CoordinationScores:
    candidate_id: str
    collision: float
    synchronization: float
    object_consistency: float
    role_compatibility: float
    irrecoverable: float
    no_progress: float
    expected_progress: float
    uncertainty: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "collision",
            "synchronization",
            "object_consistency",
            "role_compatibility",
            "irrecoverable",
            "no_progress",
            "expected_progress",
            "uncertainty",
        ):
            _validate_probability(name, getattr(self, name))

    @property
    def failure_probabilities(self) -> tuple[float, ...]:
        return (
            self.collision,
            self.synchronization,
            self.object_consistency,
            self.role_compatibility,
            self.irrecoverable,
            self.no_progress,
        )


@dataclass(frozen=True, slots=True)
class SelectionResult:
    selected_candidate_id: str
    ranking: tuple[str, ...]
    utility_by_candidate: Mapping[str, float]
    admissible_candidates: tuple[str, ...]
    fallback_used: bool
    reason: str
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    observation: Observation
    candidates: tuple[JointActionCandidate, ...]
    futures: tuple[PredictedFuture, ...]
    scores: tuple[CoordinationScores, ...]
    selection: SelectionResult
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION


def _validate_probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite probability in [0, 1], got {value}")


def to_jsonable(value: Any) -> Any:
    """Convert schema objects and common array-like values to JSON-safe data."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value
