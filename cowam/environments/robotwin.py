"""RoboTwin adapter with reversible SAPIEN physics snapshots."""

from __future__ import annotations

import copy
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..schemas import (
    ROBOTWIN_EE_16,
    ROBOTWIN_QPOS_14,
    SCHEMA_VERSION,
    JointActionCandidate,
    Observation,
)


@dataclass(slots=True)
class RoboTwinSnapshot:
    physics_state: bytes
    pose_state: bytes
    task_state: dict[str, Any]
    controller_state: dict[str, Any]
    numpy_random_state: tuple[Any, ...]
    python_random_state: tuple[Any, ...]
    torch_random_state: Any | None = None
    schema_version: str = SCHEMA_VERSION


class SapienStateCodec:
    """Capture full CPU PhysX state plus entity poses from a SAPIEN scene."""

    @staticmethod
    def _physics_system(scene: Any) -> Any:
        getter = getattr(scene, "get_physx_system", None)
        physics = getter() if callable(getter) else getattr(scene, "physx_system", None)
        if physics is None:
            raise RuntimeError("SAPIEN scene does not expose a PhysX system")
        return physics

    def pack(self, scene: Any) -> tuple[bytes, bytes]:
        physics = self._physics_system(scene)
        if not callable(getattr(physics, "pack", None)):
            raise RuntimeError("SAPIEN PhysX system does not support pack(); CPU PhysX is required")
        if not callable(getattr(scene, "pack_poses", None)):
            raise RuntimeError("SAPIEN scene does not support pack_poses()")
        return bytes(physics.pack()), bytes(scene.pack_poses())

    def unpack(self, scene: Any, physics_state: bytes, pose_state: bytes) -> None:
        physics = self._physics_system(scene)
        if not callable(getattr(physics, "unpack", None)):
            raise RuntimeError(
                "SAPIEN PhysX system does not support unpack(); CPU PhysX is required"
            )
        physics.unpack(physics_state)
        scene.unpack_poses(pose_state)
        update_render = getattr(scene, "update_render", None)
        if callable(update_render):
            update_render()


class RoboTwinAdapter:
    """Wrap an initialized RoboTwin task without importing its environment globally."""

    _TASK_STATE_FIELDS = (
        "FRAME_IDX",
        "take_action_cnt",
        "eval_success",
        "plan_success",
        "stage_success_tag",
        "left_cnt",
        "right_cnt",
        "now_obs",
        "instruction",
        "actor_pose",
    )

    def __init__(
        self,
        task_env: Any,
        *,
        episode_id: str = "episode-0",
        tracked_object_fields: Sequence[str] | None = None,
        progress_evaluator: Callable[[Any], float | None] | None = None,
    ) -> None:
        self.task_env = task_env
        self.episode_id = episode_id
        self.action_spec = ROBOTWIN_QPOS_14
        self.codec = SapienStateCodec()
        self.tracked_object_fields = (
            tuple(tracked_object_fields) if tracked_object_fields is not None else None
        )
        self.progress_evaluator = progress_evaluator

    def reset(self, seed: int, **kwargs: Any) -> Observation:
        self.task_env.setup_demo(seed=seed, **kwargs)
        self.episode_id = str(kwargs.get("episode_id", f"seed-{seed}"))
        return self.observe()

    def observe(self) -> Observation:
        raw = self.task_env.get_obs()
        joint_action = raw.get("joint_action", {})
        vector = tuple(float(value) for value in joint_action.get("vector", ()))
        if vector and len(vector) != self.action_spec.dimension:
            raise ValueError(
                f"RoboTwin observation has state dimension {len(vector)}; "
                f"expected {self.action_spec.dimension}"
            )
        return Observation(
            episode_id=self.episode_id,
            step=int(getattr(self.task_env, "take_action_cnt", 0)),
            instruction=str(self.task_env.get_instruction() or ""),
            state=vector,
            sensors=raw.get("observation", {}),
            metadata={"raw_keys": tuple(sorted(raw)), "success": self.get_success()},
        )

    def step(self, action: Sequence[float]) -> Observation:
        if len(action) != self.action_spec.dimension:
            raise ValueError(
                f"Expected {self.action_spec.dimension}-D qpos action, got {len(action)}"
            )
        self.task_env.take_action(np.asarray(action, dtype=np.float32), action_type="qpos")
        return self.observe()

    def snapshot(self) -> RoboTwinSnapshot:
        scene = getattr(self.task_env, "scene", None)
        if scene is None:
            raise RuntimeError("RoboTwin task is not initialized; scene is missing")
        physics_state, pose_state = self.codec.pack(scene)
        task_state = {
            name: copy.deepcopy(getattr(self.task_env, name))
            for name in self._TASK_STATE_FIELDS
            if hasattr(self.task_env, name)
        }
        controller_state = self._capture_controller_state()
        torch_state = None
        torch_module = sys.modules.get("torch")
        if torch_module is not None:
            torch_state = torch_module.random.get_rng_state().clone()
        return RoboTwinSnapshot(
            physics_state=physics_state,
            pose_state=pose_state,
            task_state=task_state,
            controller_state=controller_state,
            numpy_random_state=np.random.get_state(),
            python_random_state=random.getstate(),
            torch_random_state=torch_state,
        )

    def restore(self, snapshot: RoboTwinSnapshot) -> None:
        scene = getattr(self.task_env, "scene", None)
        if scene is None:
            raise RuntimeError("RoboTwin task is not initialized; scene is missing")
        self.codec.unpack(scene, snapshot.physics_state, snapshot.pose_state)
        for name, value in snapshot.task_state.items():
            setattr(self.task_env, name, copy.deepcopy(value))
        self._restore_controller_state(snapshot.controller_state)
        np.random.set_state(snapshot.numpy_random_state)
        random.setstate(snapshot.python_random_state)
        torch_module = sys.modules.get("torch")
        if torch_module is not None and snapshot.torch_random_state is not None:
            torch_module.random.set_rng_state(snapshot.torch_random_state)

    def _capture_controller_state(self) -> dict[str, Any]:
        robot = getattr(self.task_env, "robot", None)
        if robot is None:
            return {}

        joint_drives: dict[str, tuple[dict[str, Any], ...]] = {}
        for side in ("left", "right"):
            drives: list[dict[str, Any]] = []
            for joint in getattr(robot, f"{side}_active_joints", ()):
                get_target = getattr(joint, "get_drive_target", None)
                get_velocity_target = getattr(joint, "get_drive_velocity_target", None)
                if not callable(get_target) or not callable(get_velocity_target):
                    raise RuntimeError(
                        f"RoboTwin {side} joint does not expose complete drive target state"
                    )
                get_name = getattr(joint, "get_name", None)
                drives.append(
                    {
                        "name": str(get_name() if callable(get_name) else ""),
                        "target": self._drive_tuple(get_target()),
                        "velocity_target": self._drive_tuple(get_velocity_target()),
                    }
                )
            joint_drives[side] = tuple(drives)

        return {
            "joint_drives": joint_drives,
            "left_gripper_val": copy.deepcopy(getattr(robot, "left_gripper_val", None)),
            "right_gripper_val": copy.deepcopy(getattr(robot, "right_gripper_val", None)),
        }

    def _restore_controller_state(self, state: Mapping[str, Any]) -> None:
        if not state:
            return
        robot = getattr(self.task_env, "robot", None)
        if robot is None:
            raise RuntimeError("RoboTwin snapshot contains controller state but robot is missing")

        for side, saved_drives in state.get("joint_drives", {}).items():
            joints = tuple(getattr(robot, f"{side}_active_joints", ()))
            if len(joints) != len(saved_drives):
                raise RuntimeError(
                    f"RoboTwin {side} joint topology changed: "
                    f"snapshot has {len(saved_drives)}, environment has {len(joints)}"
                )
            for index, (joint, saved) in enumerate(zip(joints, saved_drives, strict=True)):
                get_name = getattr(joint, "get_name", None)
                joint_name = str(get_name() if callable(get_name) else "")
                if joint_name != saved["name"]:
                    raise RuntimeError(
                        f"RoboTwin {side} joint {index} changed from "
                        f"{saved['name']!r} to {joint_name!r}"
                    )
                joint.set_drive_target(self._drive_value(saved["target"]))
                joint.set_drive_velocity_target(self._drive_value(saved["velocity_target"]))

        for name in ("left_gripper_val", "right_gripper_val"):
            if name in state:
                setattr(robot, name, copy.deepcopy(state[name]))

    @staticmethod
    def _drive_tuple(value: Any) -> tuple[float, ...]:
        return tuple(float(item) for item in np.asarray(value).reshape(-1))

    @staticmethod
    def _drive_value(value: Sequence[float]) -> float | np.ndarray:
        array = np.asarray(value, dtype=np.float32)
        return float(array[0]) if array.size == 1 else array

    def rollout(self, candidate: JointActionCandidate) -> tuple[Observation, ...]:
        if candidate.action_spec != self.action_spec:
            raise ValueError("Candidate action spec does not match RoboTwin adapter action spec")
        start = self.snapshot()
        observations: list[Observation] = []
        try:
            for action in candidate.actions:
                observations.append(self.step(action))
            return tuple(observations)
        finally:
            self.restore(start)

    def get_task_progress(self) -> float | None:
        if self.progress_evaluator is not None:
            progress = self.progress_evaluator(self.task_env)
            return float(progress) if progress is not None else None
        progress_fn = getattr(self.task_env, "get_task_progress", None)
        return float(progress_fn()) if callable(progress_fn) else None

    def get_success(self) -> bool:
        check_success = getattr(self.task_env, "check_success", None)
        return bool(check_success()) if callable(check_success) else False

    def get_object_states(self) -> dict[str, Mapping[str, Any]]:
        scene = getattr(self.task_env, "scene", None)
        if scene is None:
            return {}

        states: dict[str, Mapping[str, Any]] = {}
        tracked_raw_objects: set[int] = set()
        if self.tracked_object_fields is None:
            field_names = tuple(
                sorted(
                    name
                    for name, value in vars(self.task_env).items()
                    if not name.startswith("_") and self._is_object_wrapper(value)
                )
            )
        else:
            field_names = self.tracked_object_fields

        for field_name in field_names:
            if not hasattr(self.task_env, field_name):
                raise AttributeError(
                    f"RoboTwin task is missing tracked object field {field_name!r}"
                )
            tracked = getattr(self.task_env, field_name)
            if not self._is_object_wrapper(tracked):
                raise TypeError(f"Tracked field {field_name!r} is not a RoboTwin object wrapper")
            raw_object = tracked.actor
            tracked_raw_objects.add(id(raw_object))
            states[field_name] = self._object_state_payload(
                tracked,
                semantic_field=field_name,
            )

        name_counts: dict[str, int] = {}
        for index, actor in enumerate(scene.get_all_actors()):
            if id(actor) in tracked_raw_objects:
                continue
            get_name = getattr(actor, "get_name", None)
            raw_name = (
                get_name() if callable(get_name) else getattr(actor, "name", f"actor-{index}")
            )
            name = str(raw_name)
            occurrence = name_counts.get(name, 0)
            name_counts[name] = occurrence + 1
            key = f"scene/{name}[{occurrence}]"
            states[key] = self._object_state_payload(actor)
        return states

    @staticmethod
    def _is_object_wrapper(value: Any) -> bool:
        return getattr(value, "actor", None) is not None and callable(
            getattr(value, "get_pose", None)
        )

    @staticmethod
    def _object_state_payload(
        tracked: Any,
        *,
        semantic_field: str | None = None,
    ) -> Mapping[str, Any]:
        pose = tracked.get_pose()
        payload: dict[str, Any] = {
            "position": tuple(float(value) for value in pose.p),
            "quaternion_wxyz": tuple(float(value) for value in pose.q),
        }
        if semantic_field is not None:
            payload["semantic_field"] = semantic_field

        raw_object = getattr(tracked, "actor", tracked)
        get_name = getattr(raw_object, "get_name", None)
        raw_name = get_name() if callable(get_name) else getattr(raw_object, "name", None)
        if raw_name:
            payload["entity_name"] = str(raw_name)

        for state_name, method_name in (
            ("linear_velocity", "get_velocity"),
            ("angular_velocity", "get_angular_velocity"),
            ("qpos", "get_qpos"),
            ("qvel", "get_qvel"),
        ):
            method = getattr(tracked, method_name, None)
            if not callable(method):
                method = getattr(raw_object, method_name, None)
            if callable(method):
                payload[state_name] = tuple(float(value) for value in method())
        return payload

    def get_agent_states(self) -> dict[str, Mapping[str, Any]]:
        robot = getattr(self.task_env, "robot", None)
        if robot is None:
            return {}

        def arm_state(side: str) -> Mapping[str, Any]:
            joint_state = getattr(robot, f"get_{side}_arm_jointState")()
            tcp_pose = getattr(robot, f"get_{side}_tcp_pose")()
            return {
                "arm_qpos": tuple(float(value) for value in joint_state[:-1]),
                "gripper": float(joint_state[-1]),
                "tcp_pose": tuple(float(value) for value in tcp_pose),
                "gripper_open": bool(getattr(robot, f"is_{side}_gripper_open")()),
            }

        return {"left": arm_state("left"), "right": arm_state("right")}

    def get_contacts(self) -> tuple[Mapping[str, Any], ...]:
        scene = getattr(self.task_env, "scene", None)
        if scene is None:
            return ()
        contacts: list[Mapping[str, Any]] = []
        for contact in scene.get_contacts():
            bodies = getattr(contact, "bodies", ())
            if len(bodies) != 2:
                continue
            names = []
            for body in bodies:
                entity = getattr(body, "entity", None)
                names.append(str(getattr(entity, "name", "unknown")))
            points = getattr(contact, "points", ())
            impulse = 0.0
            minimum_separation = 0.0
            if points:
                impulse = float(sum(np.linalg.norm(np.asarray(point.impulse)) for point in points))
                minimum_separation = float(min(float(point.separation) for point in points))
            contacts.append(
                {
                    "body_a": names[0],
                    "body_b": names[1],
                    "point_count": len(points),
                    "impulse_l2_sum": impulse,
                    "minimum_separation": minimum_separation,
                }
            )
        return tuple(contacts)


class RoboTwinEEAdapter(RoboTwinAdapter):
    """Execute native RoboTwin absolute end-effector actions with reversible rollouts."""

    def __init__(self, task_env: Any, **kwargs: Any) -> None:
        super().__init__(task_env, **kwargs)
        self.action_spec = ROBOTWIN_EE_16

    def observe(self) -> Observation:
        raw = self.task_env.get_obs()
        joint_action = raw.get("joint_action", {})
        vector = tuple(float(value) for value in joint_action.get("vector", ()))
        if vector and len(vector) != ROBOTWIN_QPOS_14.dimension:
            raise ValueError(
                f"RoboTwin observation has state dimension {len(vector)}; "
                f"expected {ROBOTWIN_QPOS_14.dimension}"
            )
        return Observation(
            episode_id=self.episode_id,
            step=int(getattr(self.task_env, "take_action_cnt", 0)),
            instruction=str(self.task_env.get_instruction() or ""),
            state=vector,
            sensors=raw.get("observation", {}),
            metadata={"raw_keys": tuple(sorted(raw)), "success": self.get_success()},
        )

    def step(self, action: Sequence[float]) -> Observation:
        if len(action) != self.action_spec.dimension:
            raise ValueError(
                f"Expected {self.action_spec.dimension}-D EE action, got {len(action)}"
            )
        self.task_env.take_action(np.asarray(action, dtype=np.float32), action_type="ee")
        return self.observe()
