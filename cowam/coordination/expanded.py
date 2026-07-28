"""Additive coordination/progress support for the frozen eight-task portfolio."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..baselines.static_collision import is_dangerous_static_pair
from ..schemas import (
    CoordinationFailure,
    CoordinationLabels,
    FutureFrame,
    PredictedFuture,
)
from .contacts import ContactBaseline, ContactDeltaDetector
from .labeler import (
    OracleCoordinationLabeler,
    PilotCoordinationSpec,
)
from .progress import PILOT_TASKS, PilotProgressEvaluator

EXPANDED_LABELER_VERSION = "0.4.0-rc1"


def _position(payload: Any) -> np.ndarray:
    if isinstance(payload, Mapping):
        payload = payload["position"]
    elif hasattr(payload, "p"):
        payload = payload.p
    position = np.asarray(payload, dtype=np.float64)
    if position.ndim != 1 or position.size < 3:
        raise ValueError(f"Expected a 3-D position, got {position.shape}")
    return position[:3]


def _tcp_position(frame: FutureFrame, side: str) -> np.ndarray:
    return _position(frame.agent_states[side]["tcp_pose"])


@dataclass(frozen=True, slots=True)
class ExpandedCoordinationSpec:
    task_name: str
    coordination_family: str
    tracked_object_fields: tuple[str, ...]
    manipulated_object_fields: tuple[str, ...] = ()
    expected_assignment: tuple[tuple[str, str], ...] = ()
    pilot_delegate: bool = False
    minimum_progress_delta: float = 0.01
    minimum_agent_motion_path: float = 0.02
    no_progress_min_frames: int = 4
    object_drop_tolerance: float = 0.04
    max_tcp_height_delta: float = 0.08
    minimum_upright_cosine: float = 0.80
    support_distance: float = 0.16
    target_tolerance: float = 0.08
    assignment_distance: float = 0.30
    assignment_margin: float = 0.02
    handover_sender_side: str | None = None
    handover_object_field: str | None = None
    stack_bottom_field: str | None = None
    stack_top_field: str | None = None
    stack_target_xyz: tuple[float, float, float] | None = None
    stack_height_offset: float = 0.05
    stack_xy_tolerance: float = 0.06

    @classmethod
    def from_mapping(
        cls,
        task_name: str,
        payload: Mapping[str, Any],
    ) -> ExpandedCoordinationSpec:
        values = dict(payload)
        tracked = tuple(str(value) for value in values.pop("tracked_object_fields", ()))
        manipulated = tuple(
            str(value) for value in values.pop("manipulated_object_fields", ())
        )
        expected_payload = values.pop("expected_assignment", {})
        expected = tuple(
            (str(side), str(field))
            for side, field in sorted(expected_payload.items())
        )
        target = values.pop("stack_target_xyz", None)
        return cls(
            task_name=task_name,
            tracked_object_fields=tracked,
            manipulated_object_fields=manipulated,
            expected_assignment=expected,
            stack_target_xyz=(
                tuple(float(value) for value in target) if target is not None else None
            ),
            **values,
        )

    def __post_init__(self) -> None:
        if not self.task_name or not self.tracked_object_fields:
            raise ValueError("Task name and tracked fields must not be empty")
        if self.coordination_family not in {
            "handover",
            "shared_object",
            "parallel_dual_object",
            "shared_receptacle",
            "sequential_stack",
        }:
            raise ValueError(
                f"Unsupported coordination family: {self.coordination_family}"
            )
        if self.pilot_delegate and self.task_name not in PILOT_TASKS:
            raise ValueError("Only Pilot-3 tasks may delegate to the frozen labeler")
        if (
            self.coordination_family == "handover"
            and not self.pilot_delegate
            and self.handover_object_field not in self.tracked_object_fields
        ):
            raise ValueError("Handover object must be tracked")
        if self.coordination_family == "sequential_stack" and (
            self.stack_bottom_field not in self.tracked_object_fields
            or self.stack_top_field not in self.tracked_object_fields
            or self.stack_target_xyz is None
        ):
            raise ValueError("Sequential stack fields and target must be explicit")
        for name in (
            "minimum_progress_delta",
            "minimum_agent_motion_path",
            "object_drop_tolerance",
            "support_distance",
            "assignment_distance",
            "assignment_margin",
            "stack_height_offset",
            "stack_xy_tolerance",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

    def to_pilot_spec(self) -> PilotCoordinationSpec:
        if not self.pilot_delegate:
            raise ValueError(f"{self.task_name} is not a Pilot-3 delegated task")
        return PilotCoordinationSpec(
            task_name=self.task_name,
            tracked_object_fields=self.tracked_object_fields,
            minimum_progress_delta=self.minimum_progress_delta,
            minimum_agent_motion_path=self.minimum_agent_motion_path,
            no_progress_min_frames=self.no_progress_min_frames,
            object_drop_tolerance=self.object_drop_tolerance,
            max_tcp_height_delta=self.max_tcp_height_delta,
            minimum_upright_cosine=self.minimum_upright_cosine,
            support_distance=self.support_distance,
            target_tolerance=self.target_tolerance,
            assignment_distance=self.assignment_distance,
            assignment_margin=self.assignment_margin,
            handover_sender_side=self.handover_sender_side,
        )


def load_expanded_coordination_specs(
    path: Path,
) -> dict[str, ExpandedCoordinationSpec]:
    payload = yaml.safe_load(path.expanduser().read_text(encoding="utf-8"))
    if payload.get("labeler_version") != EXPANDED_LABELER_VERSION:
        raise ValueError(
            f"Expected labeler version {EXPANDED_LABELER_VERSION}, "
            f"got {payload.get('labeler_version')!r}"
        )
    tasks = payload.get("tasks", {})
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError("Coordination config must contain tasks")
    return {
        str(task): ExpandedCoordinationSpec.from_mapping(str(task), values)
        for task, values in tasks.items()
    }


class ExpandedOracleCoordinationLabeler:
    """Preserve Pilot-3 labels and add explicit templates for five new tasks."""

    def __init__(
        self,
        spec: ExpandedCoordinationSpec,
        *,
        initial_contacts: Sequence[Mapping[str, Any]],
        initial_object_states: Mapping[str, Mapping[str, Any]],
        initial_progress: float | None,
        initial_agent_states: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        missing = set(spec.tracked_object_fields) - set(initial_object_states)
        if missing:
            raise ValueError(f"Initial object states are missing {sorted(missing)}")
        self.spec = spec
        self.initial_contacts = tuple(initial_contacts)
        self.initial_object_states = initial_object_states
        self.initial_progress = initial_progress
        self.initial_agent_states = initial_agent_states or {}
        self.contact_detector = ContactDeltaDetector(
            ContactBaseline.from_contacts(initial_contacts)
        )
        self.delegate = (
            OracleCoordinationLabeler(
                spec.to_pilot_spec(),
                initial_contacts=initial_contacts,
                initial_object_states=initial_object_states,
                initial_progress=initial_progress,
                initial_agent_states=initial_agent_states,
            )
            if spec.pilot_delegate
            else None
        )

    def label(self, future: PredictedFuture) -> CoordinationLabels:
        if self.delegate is not None:
            return self.delegate.label(future)
        task_success = bool(future.metadata.get("task_success", False))
        dangerous_contacts = self._dangerous_contacts(future.frames)
        synchronized = True
        object_consistent = True
        role_compatible = True
        recoverable = True
        events: dict[str, float] = {}

        if self.spec.coordination_family == "handover":
            synchronized, object_consistent, recoverable, events = self._handover(
                future.frames,
                task_success=task_success,
            )
        elif self.spec.coordination_family in {
            "parallel_dual_object",
            "shared_receptacle",
        }:
            object_consistent, role_compatible, recoverable, events = (
                self._dual_objects(future.frames)
            )
        elif self.spec.coordination_family == "sequential_stack":
            (
                synchronized,
                object_consistent,
                role_compatible,
                recoverable,
                events,
            ) = self._sequential_stack(future.frames)
        else:
            raise ValueError(
                f"No expanded template for {self.spec.coordination_family}"
            )

        progress_delta, progress_made, progress_available, motion, reason = (
            self._progress(future)
        )
        statuses = {
            CoordinationFailure.COLLISION: not dangerous_contacts,
            CoordinationFailure.SYNCHRONIZATION: synchronized,
            CoordinationFailure.OBJECT_CONSISTENCY: object_consistent,
            CoordinationFailure.ROLE_COMPATIBILITY: role_compatible,
            CoordinationFailure.IRRECOVERABLE: recoverable,
            CoordinationFailure.NO_PROGRESS: progress_made,
        }
        return CoordinationLabels(
            candidate_id=future.candidate_id,
            coordination_valid=all(statuses.values()),
            task_success=task_success,
            failure_modes=tuple(
                failure for failure, passed in statuses.items() if not passed
            ),
            collision_free=not dangerous_contacts,
            synchronized=synchronized,
            object_consistent=object_consistent,
            role_compatible=role_compatible,
            recoverable=recoverable,
            progress_made=progress_made,
            progress_delta=progress_delta,
            terminal_failure=not recoverable,
            min_inter_agent_distance=self._minimum_tcp_distance(future.frames),
            event_timestamps=events,
            metadata={
                "labeler_version": EXPANDED_LABELER_VERSION,
                "task_name": self.spec.task_name,
                "coordination_family": self.spec.coordination_family,
                "progress_available": progress_available,
                "agent_motion_path_length": motion,
                "progress_reason": reason,
                "dangerous_contact_deltas": dangerous_contacts,
            },
        )

    def _dangerous_contacts(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[Mapping[str, Any], ...]:
        dangerous = []
        for frame in frames:
            for delta in self.contact_detector.detect(frame.contacts):
                if is_dangerous_static_pair(*delta.pair):
                    dangerous.append(
                        {
                            "step": frame.step,
                            "pair": delta.pair,
                            "current_impulse": delta.current_impulse,
                            "baseline_impulse": delta.baseline_impulse,
                            "reason": delta.reason,
                        }
                    )
        return tuple(dangerous)

    def _progress(
        self,
        future: PredictedFuture,
    ) -> tuple[float, bool, bool, float, str]:
        values = [frame.progress for frame in future.frames if frame.progress is not None]
        available = bool(values)
        initial = values[0] if self.initial_progress is None and values else self.initial_progress
        delta = float(values[-1] - initial) if available and initial is not None else 0.0
        motion = self._agent_motion_path(future.frames)
        if bool(future.metadata.get("task_success", False)):
            reason = "task_success"
        elif delta >= self.spec.minimum_progress_delta:
            reason = "object_progress"
        elif motion >= self.spec.minimum_agent_motion_path:
            reason = "agent_motion"
        elif len(future.frames) < self.spec.no_progress_min_frames:
            reason = "insufficient_horizon"
        else:
            reason = "stalled"
        return delta, reason != "stalled", available, motion, reason

    def _agent_motion_path(self, frames: Sequence[FutureFrame]) -> float:
        path = 0.0
        for side in ("left", "right"):
            positions = []
            if side in self.initial_agent_states:
                positions.append(_position(self.initial_agent_states[side]["tcp_pose"]))
            positions.extend(
                _tcp_position(frame, side)
                for frame in frames
                if side in frame.agent_states
            )
            path += sum(
                float(np.linalg.norm(right - left))
                for left, right in zip(positions, positions[1:], strict=False)
            )
        return path

    @staticmethod
    def _minimum_tcp_distance(frames: Sequence[FutureFrame]) -> float | None:
        distances = [
            float(np.linalg.norm(_tcp_position(frame, "left") - _tcp_position(frame, "right")))
            for frame in frames
            if {"left", "right"}.issubset(frame.agent_states)
        ]
        return min(distances) if distances else None

    def _supports(
        self,
        *,
        side: str,
        object_field: str,
        contacts: Sequence[Mapping[str, Any]],
        agent_states: Mapping[str, Mapping[str, Any]],
        object_states: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        if side not in agent_states or object_field not in object_states:
            return False
        if bool(agent_states[side].get("gripper_open", True)):
            return False
        distance = float(
            np.linalg.norm(
                _position(agent_states[side]["tcp_pose"])
                - _position(object_states[object_field])
            )
        )
        if distance <= self.spec.support_distance:
            return True
        for contact in contacts:
            names = (str(contact["body_a"]).lower(), str(contact["body_b"]).lower())
            if any(object_field.lower() in name for name in names) and any(
                name.startswith(("fl_", "left_"))
                if side == "left"
                else name.startswith(("fr_", "right_"))
                for name in names
            ):
                return True
        return False

    def _handover(
        self,
        frames: Sequence[FutureFrame],
        *,
        task_success: bool,
    ) -> tuple[bool, bool, bool, dict[str, float]]:
        object_field = str(self.spec.handover_object_field)
        initial_object = _position(self.initial_object_states[object_field])
        sender = self.spec.handover_sender_side or (
            "left" if initial_object[0] < 0.0 else "right"
        )
        receiver = "right" if sender == "left" else "left"
        events: dict[str, float] = {}
        sender_had_support = self._supports(
            side=sender,
            object_field=object_field,
            contacts=self.initial_contacts,
            agent_states=self.initial_agent_states,
            object_states=self.initial_object_states,
        )
        receiver_had_support = self._supports(
            side=receiver,
            object_field=object_field,
            contacts=self.initial_contacts,
            agent_states=self.initial_agent_states,
            object_states=self.initial_object_states,
        )
        if sender_had_support:
            events["sender_grasp"] = 0.0
        if receiver_had_support:
            events["receiver_secure"] = 0.0
        synchronized = True
        object_consistent = True
        recoverable = True
        for frame in frames:
            sender_support = self._supports(
                side=sender,
                object_field=object_field,
                contacts=frame.contacts,
                agent_states=frame.agent_states,
                object_states=frame.object_states,
            )
            receiver_support = self._supports(
                side=receiver,
                object_field=object_field,
                contacts=frame.contacts,
                agent_states=frame.agent_states,
                object_states=frame.object_states,
            )
            if sender_support and "sender_grasp" not in events:
                events["sender_grasp"] = float(frame.step)
                sender_had_support = True
            if receiver_support and "receiver_secure" not in events:
                events["receiver_secure"] = float(frame.step)
            receiver_had_support = receiver_had_support or receiver_support
            if sender_had_support and not sender_support and "sender_release" not in events:
                events["sender_release"] = float(frame.step)
                if not receiver_support and not task_success:
                    synchronized = False
            object_position = _position(frame.object_states[object_field])
            dropped = (
                object_position[2]
                < initial_object[2] - self.spec.object_drop_tolerance
            )
            unsupported = not sender_support and not receiver_support
            if unsupported and not task_success and (
                sender_had_support or receiver_had_support or dropped
            ):
                object_consistent = False
                recoverable = False
        receiver_time = events.get("receiver_secure")
        release_time = events.get("sender_release")
        if release_time is not None and (
            receiver_time is None or release_time < receiver_time
        ):
            synchronized = False
        return synchronized, object_consistent, recoverable, events

    def _assignments(self, frame: FutureFrame) -> dict[str, str]:
        assignments = {}
        fields = self.spec.manipulated_object_fields
        for side in ("left", "right"):
            if side not in frame.agent_states:
                continue
            if bool(frame.agent_states[side].get("gripper_open", True)):
                continue
            distances = {
                field: float(
                    np.linalg.norm(
                        _tcp_position(frame, side)
                        - _position(frame.object_states[field])
                    )
                )
                for field in fields
            }
            nearest = min(distances, key=distances.get)
            others = [value for name, value in distances.items() if name != nearest]
            separated = not others or min(others) - distances[nearest] >= (
                self.spec.assignment_margin
            )
            if distances[nearest] <= self.spec.assignment_distance and separated:
                assignments[side] = nearest
        return assignments

    def _dual_objects(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[bool, bool, bool, dict[str, float]]:
        initial_heights = {
            field: float(_position(self.initial_object_states[field])[2])
            for field in self.spec.manipulated_object_fields
        }
        expected = dict(self.spec.expected_assignment)
        object_consistent = True
        role_compatible = True
        recoverable = True
        events: dict[str, float] = {}
        for frame in frames:
            for field, height in initial_heights.items():
                if (
                    float(_position(frame.object_states[field])[2])
                    < height - self.spec.object_drop_tolerance
                ):
                    object_consistent = False
                    recoverable = False
            assignments = self._assignments(frame)
            for side, field in assignments.items():
                events.setdefault(f"{side}_{field}", float(frame.step))
                if expected and expected.get(side) != field:
                    role_compatible = False
            if len(assignments) == 2 and len(set(assignments.values())) == 1:
                role_compatible = False
        return object_consistent, role_compatible, recoverable, events

    def _sequential_stack(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[bool, bool, bool, bool, dict[str, float]]:
        bottom_field = str(self.spec.stack_bottom_field)
        top_field = str(self.spec.stack_top_field)
        target = np.asarray(self.spec.stack_target_xyz, dtype=np.float64)
        initial_heights = {
            field: float(_position(self.initial_object_states[field])[2])
            for field in (bottom_field, top_field)
        }
        synchronized = True
        object_consistent = True
        role_compatible = True
        recoverable = True
        events: dict[str, float] = {}
        top_had_support = any(
            self._supports(
                side=side,
                object_field=top_field,
                contacts=self.initial_contacts,
                agent_states=self.initial_agent_states,
                object_states=self.initial_object_states,
            )
            for side in ("left", "right")
        )
        for frame in frames:
            bottom = _position(frame.object_states[bottom_field])
            top = _position(frame.object_states[top_field])
            bottom_aligned = bool(
                np.linalg.norm(bottom[:2] - target[:2])
                <= self.spec.stack_xy_tolerance
            )
            if bottom_aligned:
                events.setdefault("bottom_aligned", float(frame.step))
            stack_aligned = bool(
                np.linalg.norm(top[:2] - bottom[:2])
                <= self.spec.stack_xy_tolerance
                and abs((top[2] - bottom[2]) - self.spec.stack_height_offset)
                <= self.spec.object_drop_tolerance
            )
            if stack_aligned:
                events.setdefault("stack_aligned", float(frame.step))
            support = any(
                self._supports(
                    side=side,
                    object_field=top_field,
                    contacts=frame.contacts,
                    agent_states=frame.agent_states,
                    object_states=frame.object_states,
                )
                for side in ("left", "right")
            )
            top_had_support = top_had_support or support
            if (
                top_had_support
                and not support
                and not bottom_aligned
                and "top_released_early" not in events
            ):
                events["top_released_early"] = float(frame.step)
                synchronized = False
            for field, position in ((bottom_field, bottom), (top_field, top)):
                if (
                    position[2]
                    < initial_heights[field] - self.spec.object_drop_tolerance
                ):
                    object_consistent = False
                    recoverable = False
            assignments = self._assignments(frame)
            if len(assignments) == 2 and len(set(assignments.values())) == 1:
                role_compatible = False
        return synchronized, object_consistent, role_compatible, recoverable, events


class ExpandedProgressEvaluator:
    """Task-progress costs for the eight frozen tasks with Pilot-3 delegation."""

    def __init__(
        self,
        task_name: str,
        initial_remaining_cost: float,
        *,
        pilot: PilotProgressEvaluator | None = None,
    ) -> None:
        if not math.isfinite(initial_remaining_cost) or initial_remaining_cost <= 0.0:
            raise ValueError("initial_remaining_cost must be finite and positive")
        self.task_name = task_name
        self.initial_remaining_cost = initial_remaining_cost
        self.pilot = pilot

    @classmethod
    def from_task(cls, task_name: str, task_env: Any) -> ExpandedProgressEvaluator:
        if task_name in PILOT_TASKS:
            pilot = PilotProgressEvaluator.from_task(task_name, task_env)
            return cls(
                task_name,
                pilot.initial_remaining_cost,
                pilot=pilot,
            )
        provisional = cls(task_name, 1.0)
        return cls(
            task_name,
            max(provisional.remaining_cost(task_env), 1e-6),
        )

    def __call__(self, task_env: Any) -> float:
        if self.pilot is not None:
            return self.pilot(task_env)
        check_success = getattr(task_env, "check_success", None)
        if callable(check_success) and bool(check_success()):
            return 1.0
        progress = 1.0 - self.remaining_cost(task_env) / self.initial_remaining_cost
        return float(np.clip(progress, -1.0, 1.0))

    def remaining_cost(self, task_env: Any) -> float:
        if self.pilot is not None:
            return self.pilot.remaining_cost(task_env)
        if self.task_name == "handover_mic":
            microphone = _position(task_env.microphone.get_functional_point(0))
            target = np.asarray(task_env.handover_middle_pose[:3], dtype=np.float64)
            return float(np.linalg.norm(microphone - target))
        if self.task_name == "place_dual_shoes":
            targets = (
                _position(task_env.shoe_box.get_functional_point(0)),
                _position(task_env.shoe_box.get_functional_point(1)),
            )
            return 0.5 * float(
                np.linalg.norm(_position(task_env.left_shoe.get_pose()) - targets[0])
                + np.linalg.norm(_position(task_env.right_shoe.get_pose()) - targets[1])
            )
        if self.task_name == "place_cans_plasticbox":
            targets = (
                _position(task_env.plasticbox.get_functional_point(0)),
                _position(task_env.plasticbox.get_functional_point(1)),
            )
            return 0.5 * sum(
                min(
                    float(np.linalg.norm(_position(obj.get_pose()) - target))
                    for target in targets
                )
                for obj in (task_env.object1, task_env.object2)
            )
        if self.task_name == "stack_bowls_two":
            bottom = _position(task_env.bowl1.get_pose())
            top = _position(task_env.bowl2.get_pose())
            target = _position(task_env.bowl1_target_pose)
            return 0.5 * float(
                np.linalg.norm(bottom - target)
                + np.linalg.norm(top - (bottom + np.array([0.0, 0.0, 0.05])))
            )
        if self.task_name == "stack_blocks_two":
            bottom = _position(task_env.block1.get_pose())
            top = _position(task_env.block2.get_pose())
            target = _position(task_env.block1_target_pose)
            return 0.5 * float(
                np.linalg.norm(bottom - target)
                + np.linalg.norm(top - (bottom + np.array([0.0, 0.0, 0.05])))
            )
        raise ValueError(f"Unsupported expanded progress task: {self.task_name}")
