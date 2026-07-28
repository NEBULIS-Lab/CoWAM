"""Runtime protocols for independently replaceable CoWAM components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from .schemas import (
    CoordinationLabels,
    CoordinationScores,
    JointActionCandidate,
    Observation,
    PredictedFuture,
    SelectionResult,
)


@runtime_checkable
class MultiAgentEnvironment(Protocol):
    def reset(self, seed: int, **kwargs: Any) -> Observation: ...

    def observe(self) -> Observation: ...

    def step(self, action: Sequence[float]) -> Observation: ...

    def snapshot(self) -> Any: ...

    def restore(self, snapshot: Any) -> None: ...

    def rollout(self, candidate: JointActionCandidate) -> Sequence[Observation]: ...

    def get_task_progress(self) -> float | None: ...

    def get_success(self) -> bool: ...


@runtime_checkable
class JointActionProposer(Protocol):
    def propose(self, observation: Observation, count: int) -> Sequence[JointActionCandidate]: ...


@runtime_checkable
class FuturePredictor(Protocol):
    def predict(
        self, observation: Observation, candidate: JointActionCandidate
    ) -> PredictedFuture: ...

    def predict_batch(
        self, observation: Observation, candidates: Sequence[JointActionCandidate]
    ) -> Sequence[PredictedFuture]: ...


@runtime_checkable
class CoordinationLabeler(Protocol):
    def label(self, future: PredictedFuture) -> CoordinationLabels: ...


@runtime_checkable
class CoordinationVerifier(Protocol):
    def score(self, future: PredictedFuture) -> CoordinationScores: ...


@runtime_checkable
class JointActionSelector(Protocol):
    def select(
        self,
        candidates: Sequence[JointActionCandidate],
        scores: Mapping[str, CoordinationScores],
    ) -> SelectionResult: ...
