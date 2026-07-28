"""E13-only coordination labels without retroactively changing frozen evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..schemas import CoordinationLabels
from .labeler import (
    OracleCoordinationLabeler,
    _position,
    _tcp_position,
    _upright_cosine,
)
from .v031 import V031OracleCoordinationLabeler

E13_LABELER_VERSION = "0.6.0-e13"


class E13PilotCoordinationLabeler(OracleCoordinationLabeler):
    """Add event-relative drop detection for lift_pot in the E13 protocol."""

    def label(self, future: Any) -> CoordinationLabels:
        labels = super().label(future)
        return replace(
            labels,
            metadata={**labels.metadata, "labeler_version": E13_LABELER_VERSION},
        )

    def _label_lift_pot(
        self,
        frames: Any,
    ) -> tuple[bool, bool, bool]:
        initial_height = float(_position(self.initial_object_states["pot"])[2])
        peak_height = initial_height
        synchronized = True
        object_consistent = True
        recoverable = True
        for frame in frames:
            pot = frame.object_states["pot"]
            pot_height = float(_position(pot)[2])
            peak_height = max(peak_height, pot_height)
            upright = _upright_cosine(pot["quaternion_wxyz"])
            if upright < self.spec.minimum_upright_cosine:
                object_consistent = False
            dropped_from_peak = (
                peak_height - pot_height > self.spec.object_drop_tolerance
                and peak_height > initial_height + 0.005
            )
            dropped_below_boundary = (
                pot_height < initial_height - self.spec.object_drop_tolerance
            )
            if dropped_from_peak or dropped_below_boundary:
                object_consistent = False
                recoverable = False
            active_lift = pot_height > initial_height + 0.005
            if active_lift and {"left", "right"}.issubset(frame.agent_states):
                tcp_height_delta = abs(
                    float(
                        _tcp_position(frame, "left")[2]
                        - _tcp_position(frame, "right")[2]
                    )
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


class E13OracleCoordinationLabeler(V031OracleCoordinationLabeler):
    """Use E13 lift semantics while preserving every other v0.3.1 label."""

    def __init__(self, spec: Any, **kwargs: Any) -> None:
        super().__init__(spec, **kwargs)
        if self.delegate is not None:
            self.delegate = E13PilotCoordinationLabeler(
                spec.to_pilot_spec(),
                initial_contacts=kwargs["initial_contacts"],
                initial_object_states=kwargs["initial_object_states"],
                initial_progress=kwargs["initial_progress"],
                initial_agent_states=kwargs.get("initial_agent_states"),
            )
