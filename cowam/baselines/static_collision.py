"""Geometry-only RoboTwin trajectory collision baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


def _arm_side(name: str) -> str | None:
    lowered = name.lower()
    if lowered.startswith(("fl_", "left_")) or lowered == "left_camera":
        return "left"
    if lowered.startswith(("fr_", "right_")) or lowered == "right_camera":
        return "right"
    return None


def is_dangerous_static_pair(name_a: str, name_b: str) -> bool:
    """Match the Oracle collision scope without using future contacts or dynamics."""
    side_a = _arm_side(name_a)
    side_b = _arm_side(name_b)
    if side_a is not None and side_b is not None:
        return True
    environment_tokens = ("table", "wall")
    if side_a is not None:
        return any(token in name_b.lower() for token in environment_tokens)
    if side_b is not None:
        return any(token in name_a.lower() for token in environment_tokens)
    return False


@dataclass(frozen=True, slots=True)
class StaticCollisionResult:
    candidate_id: str
    collision_free: bool
    first_collision_step: int | None
    minimum_interarm_distance: float | None
    collision_pairs: tuple[tuple[str, str], ...]
    checked_steps: int
    geometry_mode: str = "frozen_scene_joint_trajectory"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_first_collision_free(
    candidate_ids: tuple[str, ...],
    results: tuple[StaticCollisionResult, ...],
) -> tuple[str | None, dict[str, Any]]:
    if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate_ids must be non-empty and unique")
    result_by_id = {result.candidate_id: result for result in results}
    if set(result_by_id) != set(candidate_ids):
        raise ValueError("Static collision results must exactly match candidate IDs")
    selected = next(
        (
            candidate_id
            for candidate_id in candidate_ids
            if result_by_id[candidate_id].collision_free
        ),
        None,
    )
    return selected, {
        "selected_candidate_id": selected,
        "fallback_used": selected is None,
        "reason": (
            "first_static_collision_free_in_policy_order"
            if selected is not None
            else "wait_and_reobserve_no_static_collision_free_candidate"
        ),
        "ranking": list(candidate_ids),
        "collision_results": [result_by_id[value].to_dict() for value in candidate_ids],
    }


def _result_pair(result: Any) -> tuple[str, str]:
    first = str(getattr(result, "link_name1", "") or getattr(result, "object_name1", ""))
    second = str(getattr(result, "link_name2", "") or getattr(result, "object_name2", ""))
    return tuple(sorted((first, second)))


class RoboTwinStaticCollisionChecker:
    """Check absolute arm-qpos candidates with FCL and no simulator stepping."""

    def __init__(self, task_env: Any) -> None:
        self.task_env = task_env
        self.robot = task_env.robot
        self.entities = {
            side: getattr(self.robot, f"{side}_entity") for side in ("left", "right")
        }
        self.worlds = tuple(
            getattr(self.robot, f"{side}_planner").planner.planning_world
            for side in ("left", "right")
        )
        self.arm_indices = {}
        for side in ("left", "right"):
            active_joints = list(self.entities[side].get_active_joints())
            arm_joints = list(getattr(self.robot, f"{side}_arm_joints"))
            self.arm_indices[side] = tuple(active_joints.index(joint) for joint in arm_joints)
        if any(len(indices) != 6 for indices in self.arm_indices.values()):
            raise ValueError("Static baseline expects six arm joints per side")

    def _set_arm_targets(self, action: np.ndarray) -> None:
        if action.shape != (14,):
            raise ValueError(f"Expected one 14-D action, got {action.shape}")
        for side, offset in (("left", 0), ("right", 7)):
            entity = self.entities[side]
            qpos = np.asarray(entity.get_qpos(), dtype=np.float64).copy()
            qpos[np.asarray(self.arm_indices[side])] = action[offset : offset + 6]
            entity.set_qpos(qpos)

    def set_current_state(self, state: np.ndarray) -> None:
        state = np.asarray(state, dtype=np.float64)
        self._set_arm_targets(state)
        self._update_worlds()

    def _update_worlds(self) -> None:
        from mplib.sapien_utils.conversion import convert_object_name

        # Task objects are spawned after RoboTwin creates these planning worlds and
        # some use unsupported scaled meshes. E2 intentionally keeps only robot and
        # fixed-environment geometry, so synchronize articulations without importing
        # manipulated objects or advancing physics.
        for world in self.worlds:
            for entity in {id(value): value for value in self.entities.values()}.values():
                model = world.get_articulation(convert_object_name(entity))
                if model is None:
                    raise RuntimeError("RoboTwin articulation is absent from planning world")
                model.set_base_pose(entity.root_pose)
                model.set_qpos(entity.qpos, full=True)

    def evaluate(
        self,
        candidate_id: str,
        actions: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> StaticCollisionResult:
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 14:
            raise ValueError("actions must have shape [time, 14]")
        if action_mask is None:
            action_mask = np.ones(actions.shape[0], dtype=bool)
        action_mask = np.asarray(action_mask, dtype=bool)
        if action_mask.shape != (actions.shape[0],):
            raise ValueError("action_mask must have shape [time]")

        starting_qpos = {
            side: np.asarray(entity.get_qpos(), dtype=np.float64).copy()
            for side, entity in self.entities.items()
        }
        dangerous_pairs: set[tuple[str, str]] = set()
        first_collision_step: int | None = None
        minimum_interarm_distance = float("inf")
        checked_steps = 0
        try:
            for step, action in enumerate(actions):
                if not action_mask[step]:
                    continue
                checked_steps += 1
                self._set_arm_targets(action)
                self._update_worlds()
                try:
                    distance = float(self.worlds[0].distance_to_collision())
                    minimum_interarm_distance = min(minimum_interarm_distance, distance)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
                step_pairs = {
                    pair
                    for world in self.worlds
                    for result in world.check_collision()
                    if is_dangerous_static_pair(*(pair := _result_pair(result)))
                }
                if step_pairs and first_collision_step is None:
                    first_collision_step = step
                dangerous_pairs.update(step_pairs)
        finally:
            for side, qpos in starting_qpos.items():
                self.entities[side].set_qpos(qpos)
            self._update_worlds()

        return StaticCollisionResult(
            candidate_id=candidate_id,
            collision_free=not dangerous_pairs,
            first_collision_step=first_collision_step,
            minimum_interarm_distance=(
                minimum_interarm_distance
                if np.isfinite(minimum_interarm_distance)
                else None
            ),
            collision_pairs=tuple(sorted(dangerous_pairs)),
            checked_steps=checked_steps,
        )
