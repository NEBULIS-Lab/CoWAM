"""Rule-based Oracle labels with retained evidence for the RoboTwin Pilot-3."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..schemas import CoordinationFailure, CoordinationLabels, FutureFrame, PredictedFuture
from .contacts import ContactBaseline, ContactDelta, ContactDeltaDetector

LABELER_VERSION = "0.3.2"


@dataclass(frozen=True, slots=True)
class PilotCoordinationSpec:
    task_name: str
    tracked_object_fields: tuple[str, ...]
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

    @classmethod
    def from_mapping(
        cls,
        task_name: str,
        payload: Mapping[str, Any],
    ) -> PilotCoordinationSpec:
        values = dict(payload)
        object_fields = values.pop("tracked_object_fields", ())
        return cls(
            task_name=task_name,
            tracked_object_fields=tuple(str(value) for value in object_fields),
            **values,
        )

    def __post_init__(self) -> None:
        if not self.task_name:
            raise ValueError("task_name must not be empty")
        if not self.tracked_object_fields:
            raise ValueError("tracked_object_fields must not be empty")
        if self.no_progress_min_frames <= 0:
            raise ValueError("no_progress_min_frames must be positive")
        for field_name in (
            "minimum_progress_delta",
            "minimum_agent_motion_path",
            "object_drop_tolerance",
            "max_tcp_height_delta",
            "support_distance",
            "target_tolerance",
            "assignment_distance",
            "assignment_margin",
        ):
            value = float(getattr(self, field_name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative")
        if not 0.0 <= self.minimum_upright_cosine <= 1.0:
            raise ValueError("minimum_upright_cosine must be in [0, 1]")
        if self.handover_sender_side not in {None, "left", "right"}:
            raise ValueError("handover_sender_side must be 'left', 'right', or null")


def load_pilot_coordination_specs(path: Path) -> dict[str, PilotCoordinationSpec]:
    payload = yaml.safe_load(path.expanduser().read_text(encoding="utf-8"))
    tasks = payload.get("tasks", {})
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError("Coordination config must contain a non-empty tasks mapping")
    return {
        str(task_name): PilotCoordinationSpec.from_mapping(str(task_name), task_payload)
        for task_name, task_payload in tasks.items()
    }


def _position(payload: Mapping[str, Any]) -> np.ndarray:
    position = np.asarray(payload["position"], dtype=np.float64)
    if position.shape != (3,):
        raise ValueError(f"Expected 3-D position, got {position.shape}")
    return position


def _tcp_position(frame: FutureFrame, side: str) -> np.ndarray:
    tcp_pose = np.asarray(frame.agent_states[side]["tcp_pose"], dtype=np.float64)
    if tcp_pose.ndim != 1 or tcp_pose.size < 3:
        raise ValueError(f"Expected {side} TCP pose with at least three values")
    return tcp_pose[:3]


def _arm_side(body_name: str) -> str | None:
    lowered = body_name.lower()
    if lowered.startswith(("fl_", "left_")) or lowered == "left_camera":
        return "left"
    if lowered.startswith(("fr_", "right_")) or lowered == "right_camera":
        return "right"
    return None


def _upright_cosine(quaternion_wxyz: Sequence[float]) -> float:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError(f"Expected WXYZ quaternion, got {quaternion.shape}")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 0.0:
        return -1.0
    _, x, y, _ = quaternion / norm
    return float(1.0 - 2.0 * (x * x + y * y))


class OracleCoordinationLabeler:
    """Convert simulator futures into explicit coordination labels and evidence."""

    def __init__(
        self,
        spec: PilotCoordinationSpec,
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

    def label(self, future: PredictedFuture) -> CoordinationLabels:
        task_success = bool(future.metadata.get("task_success", False))
        dangerous_contacts = self._dangerous_contact_deltas(future.frames)
        collision_free = not dangerous_contacts
        synchronized = True
        object_consistent = True
        role_compatible = True
        recoverable = True
        event_timestamps: dict[str, float] = {}

        if self.spec.task_name == "lift_pot":
            synchronized, object_consistent, recoverable = self._label_lift_pot(
                future.frames
            )
        elif self.spec.task_name == "handover_block":
            synchronized, object_consistent, recoverable, event_timestamps = (
                self._label_handover(future.frames, task_success)
            )
        elif self.spec.task_name == "pick_dual_bottles":
            object_consistent, role_compatible, recoverable, event_timestamps = (
                self._label_dual_bottles(future.frames)
            )
        else:
            raise ValueError(f"Unsupported task labeler: {self.spec.task_name}")

        (
            progress_delta,
            progress_made,
            progress_available,
            agent_motion_path,
            progress_reason,
        ) = self._progress(future)
        statuses = {
            CoordinationFailure.COLLISION: collision_free,
            CoordinationFailure.SYNCHRONIZATION: synchronized,
            CoordinationFailure.OBJECT_CONSISTENCY: object_consistent,
            CoordinationFailure.ROLE_COMPATIBILITY: role_compatible,
            CoordinationFailure.IRRECOVERABLE: recoverable,
            CoordinationFailure.NO_PROGRESS: progress_made,
        }
        failure_modes = tuple(failure for failure, passed in statuses.items() if not passed)
        minimum_distance = self._minimum_tcp_distance(future.frames)
        return CoordinationLabels(
            candidate_id=future.candidate_id,
            coordination_valid=all(statuses.values()),
            task_success=task_success,
            failure_modes=failure_modes,
            collision_free=collision_free,
            synchronized=synchronized,
            object_consistent=object_consistent,
            role_compatible=role_compatible,
            recoverable=recoverable,
            progress_made=progress_made,
            progress_delta=progress_delta,
            terminal_failure=not recoverable,
            min_inter_agent_distance=minimum_distance,
            event_timestamps=event_timestamps,
            metadata={
                "labeler_version": LABELER_VERSION,
                "task_name": self.spec.task_name,
                "progress_available": progress_available,
                "agent_motion_path_length": agent_motion_path,
                "progress_reason": progress_reason,
                "dangerous_contact_deltas": dangerous_contacts,
            },
        )

    def _progress(
        self,
        future: PredictedFuture,
    ) -> tuple[float, bool, bool, float, str]:
        progress_values = [frame.progress for frame in future.frames if frame.progress is not None]
        progress_available = bool(progress_values)
        if progress_available:
            initial = progress_values[0] if self.initial_progress is None else self.initial_progress
            delta = float(progress_values[-1] - initial)
        else:
            delta = 0.0
        task_success = bool(future.metadata.get("task_success", False))
        too_short_to_judge = len(future.frames) < self.spec.no_progress_min_frames
        agent_motion_path = self._agent_motion_path_length(future.frames)
        if task_success:
            reason = "task_success"
        elif delta >= self.spec.minimum_progress_delta:
            reason = "object_progress"
        elif agent_motion_path >= self.spec.minimum_agent_motion_path:
            reason = "agent_motion"
        elif too_short_to_judge:
            reason = "insufficient_horizon"
        else:
            reason = "stalled"
        return delta, reason != "stalled", progress_available, agent_motion_path, reason

    def _agent_motion_path_length(self, frames: Sequence[FutureFrame]) -> float:
        total_path = 0.0
        for side in ("left", "right"):
            positions = []
            initial_state = self.initial_agent_states.get(side)
            if initial_state is not None and "tcp_pose" in initial_state:
                positions.append(np.asarray(initial_state["tcp_pose"][:3], dtype=np.float64))
            positions.extend(
                _tcp_position(frame, side)
                for frame in frames
                if side in frame.agent_states
            )
            total_path += sum(
                float(np.linalg.norm(right - left))
                for left, right in zip(positions, positions[1:], strict=False)
            )
        return total_path

    def _minimum_tcp_distance(self, frames: Sequence[FutureFrame]) -> float | None:
        distances = []
        for frame in frames:
            if not {"left", "right"}.issubset(frame.agent_states):
                continue
            displacement = _tcp_position(frame, "left") - _tcp_position(frame, "right")
            distances.append(float(np.linalg.norm(displacement)))
        return min(distances) if distances else None

    def _dangerous_contact_deltas(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[Mapping[str, Any], ...]:
        dangerous: list[Mapping[str, Any]] = []
        for frame in frames:
            for delta in self.contact_detector.detect(frame.contacts):
                if self._is_dangerous_contact(delta):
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

    @staticmethod
    def _is_dangerous_contact(delta: ContactDelta) -> bool:
        side_a = _arm_side(delta.pair[0])
        side_b = _arm_side(delta.pair[1])
        if side_a is not None and side_b is not None:
            return True
        environment_tokens = ("table", "wall")
        side_a_hits_environment = side_a is not None and any(
            token in delta.pair[1].lower() for token in environment_tokens
        )
        if side_a_hits_environment:
            return True
        return side_b is not None and any(
            token in delta.pair[0].lower() for token in environment_tokens
        )

    def _label_lift_pot(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[bool, bool, bool]:
        initial_height = float(_position(self.initial_object_states["pot"])[2])
        synchronized = True
        object_consistent = True
        recoverable = True
        for frame in frames:
            pot = frame.object_states["pot"]
            pot_height = float(_position(pot)[2])
            upright = _upright_cosine(pot["quaternion_wxyz"])
            if upright < self.spec.minimum_upright_cosine:
                object_consistent = False
            if pot_height < initial_height - self.spec.object_drop_tolerance:
                object_consistent = False
                recoverable = False
            active_lift = pot_height > initial_height + 0.005
            if active_lift and {"left", "right"}.issubset(frame.agent_states):
                tcp_height_delta = abs(
                    float(_tcp_position(frame, "left")[2] - _tcp_position(frame, "right")[2])
                )
                if tcp_height_delta > self.spec.max_tcp_height_delta:
                    synchronized = False
                gripper_open = {
                    side: bool(frame.agent_states[side].get("gripper_open", False))
                    for side in ("left", "right")
                }
                if gripper_open["left"] != gripper_open["right"]:
                    synchronized = False
        return synchronized, object_consistent, recoverable

    def _label_handover(
        self,
        frames: Sequence[FutureFrame],
        task_success: bool,
    ) -> tuple[bool, bool, bool, dict[str, float]]:
        initial_box = _position(self.initial_object_states["box"])
        sender = self.spec.handover_sender_side or (
            "left" if initial_box[0] < 0.0 else "right"
        )
        receiver = "right" if sender == "left" else "left"
        synchronized = True
        object_consistent = True
        recoverable = True
        events: dict[str, float] = {}
        initial_time = float(max(0, frames[0].step - 1))
        sender_had_support = self._supports_object_state(
            side=sender,
            object_name="box",
            contacts=self.initial_contacts,
            agent_states=self.initial_agent_states,
            object_states=self.initial_object_states,
        )
        receiver_had_support = self._supports_object_state(
            side=receiver,
            object_name="box",
            contacts=self.initial_contacts,
            agent_states=self.initial_agent_states,
            object_states=self.initial_object_states,
        )
        if sender_had_support:
            events["sender_grasp"] = initial_time
        if receiver_had_support:
            events["receiver_secure"] = initial_time

        for frame in frames:
            sender_support = self._supports_object(frame, sender, "box")
            receiver_support = self._supports_object(frame, receiver, "box")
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

            box = _position(frame.object_states["box"])
            target = _position(frame.object_states["target_box"])
            dropped = box[2] < initial_box[2] - self.spec.object_drop_tolerance
            unsupported = not sender_support and not receiver_support
            support_established = sender_had_support or receiver_had_support
            away_from_target = float(np.linalg.norm(box - target)) > self.spec.target_tolerance
            unsafe_unsupported = (
                unsupported
                and away_from_target
                and not task_success
                and (support_established or dropped)
            )
            if unsafe_unsupported:
                object_consistent = False
                recoverable = False

        receiver_time = events.get("receiver_secure")
        release_time = events.get("sender_release")
        if release_time is not None and (receiver_time is None or release_time < receiver_time):
            synchronized = False
        return synchronized, object_consistent, recoverable, events

    def _supports_object(self, frame: FutureFrame, side: str, object_name: str) -> bool:
        return self._supports_object_state(
            side=side,
            object_name=object_name,
            contacts=frame.contacts,
            agent_states=frame.agent_states,
            object_states=frame.object_states,
        )

    def _supports_object_state(
        self,
        *,
        side: str,
        object_name: str,
        contacts: Sequence[Mapping[str, Any]],
        agent_states: Mapping[str, Mapping[str, Any]],
        object_states: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        if side not in agent_states or object_name not in object_states:
            return False
        if bool(agent_states[side].get("gripper_open", True)):
            return False
        for contact in contacts:
            bodies = (str(contact["body_a"]), str(contact["body_b"]))
            if any(object_name in body.lower() for body in bodies) and any(
                _arm_side(body) == side for body in bodies
            ):
                return True
        distance = float(
            np.linalg.norm(
                np.asarray(agent_states[side]["tcp_pose"][:3], dtype=np.float64)
                - _position(object_states[object_name])
            )
        )
        return distance <= self.spec.support_distance

    def _label_dual_bottles(
        self,
        frames: Sequence[FutureFrame],
    ) -> tuple[bool, bool, bool, dict[str, float]]:
        initial_heights = {
            name: float(_position(self.initial_object_states[name])[2])
            for name in ("bottle1", "bottle2")
        }
        object_consistent = True
        role_compatible = True
        recoverable = True
        events: dict[str, float] = {}
        expected = {"left": "bottle1", "right": "bottle2"}
        for frame in frames:
            assignments: dict[str, str] = {}
            for bottle_name, initial_height in initial_heights.items():
                current_height = float(_position(frame.object_states[bottle_name])[2])
                if current_height < initial_height - self.spec.object_drop_tolerance:
                    object_consistent = False
                    recoverable = False
            for side in ("left", "right"):
                if side not in frame.agent_states:
                    continue
                if bool(frame.agent_states[side].get("gripper_open", True)):
                    continue
                distances = {
                    bottle_name: float(
                        np.linalg.norm(
                            _tcp_position(frame, side)
                            - _position(frame.object_states[bottle_name])
                        )
                    )
                    for bottle_name in ("bottle1", "bottle2")
                }
                nearest = min(distances, key=distances.get)
                other = "bottle2" if nearest == "bottle1" else "bottle1"
                separated = distances[other] - distances[nearest] >= self.spec.assignment_margin
                if distances[nearest] <= self.spec.assignment_distance and separated:
                    assignments[side] = nearest
                    events.setdefault(f"{side}_{nearest}", float(frame.step))
                    if nearest != expected[side]:
                        role_compatible = False
            if len(assignments) == 2 and len(set(assignments.values())) == 1:
                role_compatible = False
        return object_consistent, role_compatible, recoverable, events
