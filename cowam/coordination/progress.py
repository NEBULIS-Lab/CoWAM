"""Auditable task-progress signals for the initial RoboTwin Pilot-3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PILOT_TASKS = ("handover_block", "lift_pot", "pick_dual_bottles")


def _position(value: Any) -> np.ndarray:
    if hasattr(value, "p"):
        value = value.p
    position = np.asarray(value, dtype=np.float64)
    if position.ndim != 1 or position.size < 3:
        raise ValueError(f"Expected a position with at least three values, got {position.shape}")
    return position[:3]


@dataclass(frozen=True, slots=True)
class PilotProgressEvaluator:
    """Normalize task-specific remaining cost to progress in [-1, 1]."""

    task_name: str
    initial_remaining_cost: float

    def __post_init__(self) -> None:
        if self.task_name not in PILOT_TASKS:
            raise ValueError(f"Unsupported Pilot task: {self.task_name}")
        if not np.isfinite(self.initial_remaining_cost) or self.initial_remaining_cost <= 0:
            raise ValueError("initial_remaining_cost must be finite and positive")

    @classmethod
    def from_task(cls, task_name: str, task_env: Any) -> PilotProgressEvaluator:
        evaluator = cls(task_name=task_name, initial_remaining_cost=1.0)
        return cls(
            task_name=task_name,
            initial_remaining_cost=evaluator.remaining_cost(task_env),
        )

    def __call__(self, task_env: Any) -> float:
        check_success = getattr(task_env, "check_success", None)
        if callable(check_success) and bool(check_success()):
            return 1.0
        remaining = self.remaining_cost(task_env)
        progress = 1.0 - remaining / self.initial_remaining_cost
        return float(np.clip(progress, -1.0, 1.0))

    def remaining_cost(self, task_env: Any) -> float:
        if self.task_name == "handover_block":
            box = _position(task_env.box.get_functional_point(0, "pose"))
            target = _position(task_env.target_box.get_functional_point(1, "pose"))
            return float(np.linalg.norm(box - target))
        if self.task_name == "lift_pot":
            pot_height = float(_position(task_env.pot.get_pose())[2])
            return max(0.82 - pot_height, 0.0)
        if self.task_name == "pick_dual_bottles":
            bottle1 = _position(task_env.bottle1.get_functional_point(0))
            bottle2 = _position(task_env.bottle2.get_functional_point(0))
            target1 = _position(task_env.left_target_pose)
            target2 = _position(task_env.right_target_pose)
            total_distance = np.linalg.norm(bottle1 - target1) + np.linalg.norm(
                bottle2 - target2
            )
            return float(0.5 * total_distance)
        raise AssertionError(f"Unhandled Pilot task: {self.task_name}")
