"""Simulator-backed future predictor used to establish CoWAM's upper bound."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..schemas import FutureFrame, FutureSource, JointActionCandidate, Observation, PredictedFuture


class OraclePredictor:
    def __init__(self, environment: Any) -> None:
        for method in ("snapshot", "restore", "step", "get_success"):
            if not callable(getattr(environment, method, None)):
                raise TypeError(f"Oracle environment must expose {method}()")
        self.environment = environment

    def predict(
        self,
        observation: Observation,
        candidate: JointActionCandidate,
    ) -> PredictedFuture:
        snapshot = self.environment.snapshot()
        frames: list[FutureFrame] = []
        success = False
        try:
            for action in candidate.actions:
                next_observation = self.environment.step(action)
                agent_states_fn = getattr(self.environment, "get_agent_states", None)
                object_states_fn = getattr(self.environment, "get_object_states", None)
                contacts_fn = getattr(self.environment, "get_contacts", None)
                progress_fn = getattr(self.environment, "get_task_progress", None)
                agent_states = agent_states_fn() if callable(agent_states_fn) else {}
                object_states = object_states_fn() if callable(object_states_fn) else {}
                contacts = contacts_fn() if callable(contacts_fn) else ()
                progress = progress_fn() if callable(progress_fn) else None
                frames.append(
                    FutureFrame(
                        step=next_observation.step,
                        state=next_observation.state,
                        agent_states=agent_states,
                        object_states=object_states,
                        contacts=tuple(contacts),
                        progress=progress,
                    )
                )
                if self.environment.get_success():
                    success = True
                    break
        finally:
            self.environment.restore(snapshot)
        return PredictedFuture(
            candidate_id=candidate.candidate_id,
            source=FutureSource.ORACLE,
            frames=tuple(frames),
            uncertainty=0.0,
            metadata={
                "task_success": success,
                "requested_horizon": candidate.horizon,
                "executed_horizon": len(frames),
                "initial_episode_id": observation.episode_id,
                "initial_step": observation.step,
            },
        )

    def predict_batch(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
    ) -> tuple[PredictedFuture, ...]:
        if not candidates:
            raise ValueError("Oracle prediction requires at least one candidate")
        return tuple(self.predict(observation, candidate) for candidate in candidates)

    def predict_batch_resilient(
        self,
        observation: Observation,
        candidates: Sequence[JointActionCandidate],
        *,
        execution_exceptions: tuple[type[Exception], ...] = (RuntimeError,),
    ) -> tuple[PredictedFuture, ...]:
        """Keep candidate-local execution failures as auditable Oracle futures."""
        if not candidates:
            raise ValueError("Oracle prediction requires at least one candidate")
        if not execution_exceptions or any(
            not issubclass(error_type, Exception)
            for error_type in execution_exceptions
        ):
            raise ValueError("execution_exceptions must contain Exception subclasses")
        futures = []
        for candidate in candidates:
            try:
                future = self.predict(observation, candidate)
            except execution_exceptions as error:
                future = PredictedFuture(
                    candidate_id=candidate.candidate_id,
                    source=FutureSource.ORACLE,
                    frames=(
                        FutureFrame(
                            step=observation.step,
                            state=observation.state,
                        ),
                    ),
                    uncertainty=0.0,
                    metadata={
                        "task_success": False,
                        "requested_horizon": candidate.horizon,
                        "executed_horizon": 0,
                        "initial_episode_id": observation.episode_id,
                        "initial_step": observation.step,
                        "execution_failed": True,
                        "failure_frame_role": "pre_execution_state_sentinel",
                        "execution_error": {
                            "type": type(error).__name__,
                            "message": str(error)[:2000],
                        },
                    },
                )
            futures.append(future)
        return tuple(futures)
