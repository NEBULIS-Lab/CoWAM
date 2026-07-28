"""Additive progress and coordination contracts for the v0.3.1 portfolio."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..schemas import (
    CoordinationFailure,
    CoordinationLabels,
    FutureFrame,
    PredictedFuture,
)
from .expanded import (
    ExpandedCoordinationSpec,
    ExpandedOracleCoordinationLabeler,
    ExpandedProgressEvaluator,
    _position,
)

V031_LABELER_VERSION = "0.5.0-rc1"
V031_DELEGATED_PROGRESS_TASKS = frozenset(
    {"handover_block", "lift_pot", "pick_dual_bottles", "stack_bowls_two"}
)


def load_v031_coordination_specs(path: Path) -> dict[str, ExpandedCoordinationSpec]:
    payload = yaml.safe_load(path.expanduser().read_text(encoding="utf-8"))
    if payload.get("labeler_version") != V031_LABELER_VERSION:
        raise ValueError(
            f"Expected labeler version {V031_LABELER_VERSION}, "
            f"got {payload.get('labeler_version')!r}"
        )
    tasks = payload.get("tasks", {})
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError("Coordination config must contain tasks")
    return {
        str(task): ExpandedCoordinationSpec.from_mapping(str(task), values)
        for task, values in tasks.items()
    }


def install_v031_object_aliases(task_name: str, task_env: Any) -> None:
    """Expose stable semantic names for task objects stored in a list."""
    if task_name != "put_bottles_dustbin":
        return
    bottles = tuple(getattr(task_env, "bottles", ()))
    if len(bottles) != 3:
        raise ValueError(f"put_bottles_dustbin expected 3 bottles, got {len(bottles)}")
    for index, bottle in enumerate(bottles, start=1):
        alias = f"bottle{index}"
        existing = getattr(task_env, alias, bottle)
        if existing is not bottle:
            raise ValueError(f"Task object alias {alias} already points elsewhere")
        setattr(task_env, alias, bottle)


class V031OracleCoordinationLabeler(ExpandedOracleCoordinationLabeler):
    """Extend the frozen labeler with explicit three-object stack checks."""

    def label(self, future: PredictedFuture) -> CoordinationLabels:
        execution_error = future.metadata.get("execution_error")
        if execution_error is None:
            return super().label(future)
        return CoordinationLabels(
            candidate_id=future.candidate_id,
            coordination_valid=False,
            task_success=False,
            failure_modes=(
                CoordinationFailure.IRRECOVERABLE,
                CoordinationFailure.NO_PROGRESS,
            ),
            collision_free=True,
            synchronized=True,
            object_consistent=True,
            role_compatible=True,
            recoverable=False,
            progress_made=False,
            progress_delta=0.0,
            terminal_failure=True,
            min_inter_agent_distance=None,
            event_timestamps={},
            metadata={
                "labeler_version": V031_LABELER_VERSION,
                "task_name": self.spec.task_name,
                "coordination_family": self.spec.coordination_family,
                "progress_available": False,
                "progress_reason": "candidate_execution_failure",
                "execution_error": execution_error,
                "dangerous_contact_deltas": [],
            },
        )

    def _sequential_stack(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[bool, bool, bool, bool, dict[str, float]]:
        if self.spec.task_name != "stack_bowls_three":
            return super()._sequential_stack(frames)

        fields = ("bowl1", "bowl2", "bowl3")
        target = np.asarray(self.spec.stack_target_xyz, dtype=np.float64)
        initial_heights = {
            field: float(_position(self.initial_object_states[field])[2])
            for field in fields
        }
        had_support = {
            field: any(
                self._supports(
                    side=side,
                    object_field=field,
                    contacts=self.initial_contacts,
                    agent_states=self.initial_agent_states,
                    object_states=self.initial_object_states,
                )
                for side in ("left", "right")
            )
            for field in fields
        }
        synchronized = True
        object_consistent = True
        role_compatible = True
        recoverable = True
        events: dict[str, float] = {}
        for frame in frames:
            positions = {field: _position(frame.object_states[field]) for field in fields}
            aligned = {
                "bowl1": bool(
                    np.linalg.norm(positions["bowl1"][:2] - target[:2])
                    <= self.spec.stack_xy_tolerance
                ),
                "bowl2": self._stack_pair_aligned(
                    positions["bowl1"], positions["bowl2"]
                ),
                "bowl3": self._stack_pair_aligned(
                    positions["bowl2"], positions["bowl3"]
                ),
            }
            for field, is_aligned in aligned.items():
                if is_aligned:
                    events.setdefault(f"{field}_aligned", float(frame.step))
            for field in fields:
                supported = any(
                    self._supports(
                        side=side,
                        object_field=field,
                        contacts=frame.contacts,
                        agent_states=frame.agent_states,
                        object_states=frame.object_states,
                    )
                    for side in ("left", "right")
                )
                if had_support[field] and not supported and not aligned[field]:
                    events.setdefault(f"{field}_released_early", float(frame.step))
                    synchronized = False
                had_support[field] = had_support[field] or supported
                if (
                    positions[field][2]
                    < initial_heights[field] - self.spec.object_drop_tolerance
                ):
                    object_consistent = False
                    recoverable = False
            assignments = self._assignments(frame)
            if len(assignments) == 2 and len(set(assignments.values())) == 1:
                role_compatible = False
        return synchronized, object_consistent, role_compatible, recoverable, events

    def _stack_pair_aligned(self, bottom: np.ndarray, top: np.ndarray) -> bool:
        return bool(
            np.linalg.norm(top[:2] - bottom[:2]) <= self.spec.stack_xy_tolerance
            and abs((top[2] - bottom[2]) - self.spec.stack_height_offset)
            <= self.spec.object_drop_tolerance
        )


class V031ProgressEvaluator:
    """Official-geometry-aligned continuous progress for the final eight tasks."""

    def __init__(
        self,
        task_name: str,
        initial_remaining_cost: float,
        *,
        delegate: ExpandedProgressEvaluator | None = None,
    ) -> None:
        if not math.isfinite(initial_remaining_cost) or initial_remaining_cost <= 0.0:
            raise ValueError("initial_remaining_cost must be finite and positive")
        self.task_name = task_name
        self.initial_remaining_cost = initial_remaining_cost
        self.delegate = delegate

    @classmethod
    def from_task(cls, task_name: str, task_env: Any) -> V031ProgressEvaluator:
        if task_name in V031_DELEGATED_PROGRESS_TASKS:
            delegate = ExpandedProgressEvaluator.from_task(task_name, task_env)
            return cls(
                task_name,
                delegate.initial_remaining_cost,
                delegate=delegate,
            )
        provisional = cls(task_name, 1.0)
        return cls(task_name, max(provisional.remaining_cost(task_env), 1e-6))

    def __call__(self, task_env: Any) -> float:
        if self.delegate is not None:
            return self.delegate(task_env)
        check_success = getattr(task_env, "check_success", None)
        if callable(check_success) and bool(check_success()):
            return 1.0
        progress = 1.0 - self.remaining_cost(task_env) / self.initial_remaining_cost
        return float(np.clip(progress, -1.0, 1.0))

    def remaining_cost(self, task_env: Any) -> float:
        if self.delegate is not None:
            return self.delegate.remaining_cost(task_env)
        if self.task_name == "place_can_basket":
            can = _position(task_env.can.get_pose())
            basket = _position(task_env.basket.get_pose())
            can_lift = max(0.0, float(task_env.object_start_height) + 0.02 - can[2])
            basket_lift = max(0.0, float(task_env.start_height) + 0.02 - basket[2])
            return float(np.linalg.norm(can - basket) + can_lift + basket_lift)
        if self.task_name == "put_bottles_dustbin":
            return float(
                np.mean(
                    [
                        self._dustbin_box_distance(_position(obj.get_pose()))
                        for obj in task_env.bottles
                    ]
                )
            )
        if self.task_name == "stack_bowls_three":
            bowls = (task_env.bowl1, task_env.bowl2, task_env.bowl3)
            positions = sorted(
                (_position(obj.get_pose()) for obj in bowls),
                key=lambda value: value[2],
            )
            table_bias = float(getattr(task_env, "table_z_bias", 0.0))
            targets = (
                np.array([0.0, -0.1, 0.74 + table_bias]),
                np.array([0.0, -0.1, 0.77 + table_bias]),
                np.array([0.0, -0.1, 0.81 + table_bias]),
            )
            return float(
                np.mean(
                    [
                        np.linalg.norm(position - target)
                        for position, target in zip(positions, targets, strict=True)
                    ]
                )
            )
        if self.task_name == "scan_object":
            object_position = _position(task_env.object.get_pose())
            scanner_point = _position(task_env.scanner.get_functional_point(0))
            targets = (
                np.asarray(task_env.left_object_target_pose[:3], dtype=np.float64),
                np.asarray(task_env.right_object_target_pose[:3], dtype=np.float64),
            )
            object_target_cost = min(
                float(np.linalg.norm(object_position - target)) for target in targets
            )
            return float(np.linalg.norm(scanner_point - object_position) + object_target_cost)
        if self.task_name == "hanging_mug":
            mug_point = _position(task_env.mug.get_functional_point(0))
            rack_center = 0.5 * (
                _position(task_env.rack.get_pose())
                + _position(task_env.rack.get_functional_point(0))
            )
            return float(
                np.linalg.norm(mug_point[:2] - rack_center[:2])
                + max(0.0, 0.86 - mug_point[2])
            )
        raise ValueError(f"Unsupported v0.3.1 progress task: {self.task_name}")

    @staticmethod
    def _dustbin_box_distance(position: np.ndarray) -> float:
        excess = np.array(
            [
                max(0.0, abs(position[0] + 0.45) - 0.221),
                max(0.0, abs(position[1]) - 0.325),
                max(0.0, 0.2 - position[2], position[2] - 0.7),
            ]
        )
        return float(np.linalg.norm(excess))
