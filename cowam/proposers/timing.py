"""Structured timing candidates for controlled coordination-boundary scans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..schemas import JointActionCandidate

TIMING_PROTOCOL_VERSION = "0.1.0"
HANDOVER_RELEASE_PROTOCOL_VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class TimingQuartet:
    source_candidate: JointActionCandidate
    candidates: tuple[JointActionCandidate, ...]
    delay_steps: int

    def manifest(self) -> dict[str, Any]:
        return {
            "protocol_version": TIMING_PROTOCOL_VERSION,
            "strategy": "timing-quartet",
            "pool_origin": "structured_timing",
            "oracle_free": True,
            "synthetic": True,
            "source_candidate_id": self.source_candidate.candidate_id,
            "delay_steps": self.delay_steps,
            "candidate_ids": [candidate.candidate_id for candidate in self.candidates],
            "component_source_ids": {
                candidate.candidate_id: dict(candidate.metadata["component_source_ids"])
                for candidate in self.candidates
            },
            "roles": [
                "policy_baseline",
                "both_delayed",
                "left_delayed",
                "right_delayed",
            ],
            "policy_baseline_candidate_id": self.source_candidate.candidate_id,
            "policy_baseline_retained": self.candidates[0] is self.source_candidate,
            "selection_inputs": ["source_joint_action", "initial_joint_state"],
        }


@dataclass(frozen=True, slots=True)
class HandoverReleaseQuartet:
    source_candidate: JointActionCandidate
    candidates: tuple[JointActionCandidate, ...]
    sender_name: str
    receiver_name: str
    sender_release_step: int
    sender_release_target: float
    receiver_delay_steps: int

    def manifest(self) -> dict[str, Any]:
        baseline = self.candidates[0]
        return {
            "protocol_version": HANDOVER_RELEASE_PROTOCOL_VERSION,
            "strategy": "handover-release-quartet",
            "pool_origin": "structured_handover_timing",
            "oracle_free": True,
            "synthetic": True,
            "source_candidate_id": self.source_candidate.candidate_id,
            "sender_name": self.sender_name,
            "receiver_name": self.receiver_name,
            "sender_release_step": self.sender_release_step,
            "sender_release_target": self.sender_release_target,
            "receiver_delay_steps": self.receiver_delay_steps,
            "candidate_ids": [candidate.candidate_id for candidate in self.candidates],
            "component_source_ids": {
                candidate.candidate_id: dict(candidate.metadata["component_source_ids"])
                for candidate in self.candidates
            },
            "roles": [
                "policy_baseline",
                "sender_released_receiver_delayed",
                "sender_released_receiver_policy",
                "sender_policy_receiver_delayed",
            ],
            "policy_baseline_candidate_id": baseline.candidate_id,
            "policy_baseline_retained": bool(
                baseline.candidate_id == self.source_candidate.candidate_id
                and baseline.actions == self.source_candidate.actions
            ),
            "selection_inputs": [
                "source_joint_action",
                "initial_joint_state",
                "fixed_release_and_delay_controls",
            ],
        }


def _delayed_agent_actions(
    actions: np.ndarray,
    *,
    initial_state: np.ndarray,
    agent_slice: slice,
    delay_steps: int,
) -> np.ndarray:
    delayed = actions.copy()
    delayed[:delay_steps, agent_slice] = initial_state[agent_slice]
    delayed[delay_steps:, agent_slice] = actions[:-delay_steps, agent_slice]
    return delayed


def compose_timing_quartet(
    candidate: JointActionCandidate,
    *,
    initial_state: tuple[float, ...],
    delay_steps: int,
) -> TimingQuartet:
    """Create a two-agent 2x2 factorial timing pool from one policy action."""
    if len(candidate.action_spec.agents) != 2:
        raise ValueError("Timing quartet requires exactly two agents")
    if delay_steps <= 0 or delay_steps >= candidate.horizon:
        raise ValueError("delay_steps must satisfy 0 < delay_steps < candidate horizon")
    initial = np.asarray(initial_state, dtype=np.float64)
    if initial.shape != (candidate.action_spec.dimension,) or not np.isfinite(initial).all():
        raise ValueError(
            f"Initial state must be a finite ({candidate.action_spec.dimension},)-vector"
        )
    actions = np.asarray(candidate.actions, dtype=np.float64)

    agent_slices: dict[str, slice] = {}
    offset = 0
    for agent in candidate.action_spec.agents:
        agent_slices[agent.name] = slice(offset, offset + agent.dimension)
        offset += agent.dimension
    left_name, right_name = (agent.name for agent in candidate.action_spec.agents)
    left_delayed = _delayed_agent_actions(
        actions,
        initial_state=initial,
        agent_slice=agent_slices[left_name],
        delay_steps=delay_steps,
    )
    right_delayed = _delayed_agent_actions(
        actions,
        initial_state=initial,
        agent_slice=agent_slices[right_name],
        delay_steps=delay_steps,
    )
    both_delayed = left_delayed.copy()
    both_delayed[:, agent_slices[right_name]] = right_delayed[:, agent_slices[right_name]]

    base_component_id = candidate.candidate_id
    delayed_component_ids = {
        left_name: f"{base_component_id}:{left_name}:delay-{delay_steps}",
        right_name: f"{base_component_id}:{right_name}:delay-{delay_steps}",
    }

    def variant(
        role: str,
        variant_actions: np.ndarray,
        *,
        left_component_id: str,
        right_component_id: str,
    ) -> JointActionCandidate:
        return JointActionCandidate.from_sequence(
            candidate_id=f"{base_component_id}:timing-{role}-{delay_steps}",
            actions=variant_actions,
            action_spec=candidate.action_spec,
            policy_score=candidate.policy_score,
            generation_seed=candidate.generation_seed,
            metadata={
                "proposer": "structured_timing",
                "timing_protocol_version": TIMING_PROTOCOL_VERSION,
                "timing_role": role,
                "delay_steps": delay_steps,
                "source_candidate_id": base_component_id,
                "component_source_ids": {
                    left_name: left_component_id,
                    right_name: right_component_id,
                },
            },
        )

    baseline = JointActionCandidate.from_sequence(
        candidate_id=candidate.candidate_id,
        actions=candidate.actions,
        action_spec=candidate.action_spec,
        policy_score=candidate.policy_score,
        generation_seed=candidate.generation_seed,
        metadata={
            **candidate.metadata,
            "timing_protocol_version": TIMING_PROTOCOL_VERSION,
            "timing_role": "policy_baseline",
            "component_source_ids": {
                left_name: base_component_id,
                right_name: base_component_id,
            },
        },
    )
    both = variant(
        "both-delayed",
        both_delayed,
        left_component_id=delayed_component_ids[left_name],
        right_component_id=delayed_component_ids[right_name],
    )
    left_only = variant(
        f"{left_name}-delayed",
        left_delayed,
        left_component_id=delayed_component_ids[left_name],
        right_component_id=base_component_id,
    )
    right_only = variant(
        f"{right_name}-delayed",
        right_delayed,
        left_component_id=base_component_id,
        right_component_id=delayed_component_ids[right_name],
    )
    return TimingQuartet(
        source_candidate=baseline,
        candidates=(baseline, both, left_only, right_only),
        delay_steps=delay_steps,
    )


def compose_handover_release_quartet(
    candidate: JointActionCandidate,
    *,
    initial_state: tuple[float, ...],
    receiver_delay_steps: int,
    sender_release_step: int,
    sender_release_target: float = 1.0,
    sender_name: str = "left",
    receiver_name: str = "right",
) -> HandoverReleaseQuartet:
    """Create a sender-release by receiver-delay 2x2 handover pool."""
    agents = {agent.name: agent for agent in candidate.action_spec.agents}
    if len(agents) != 2:
        raise ValueError("Handover release quartet requires exactly two agents")
    if sender_name == receiver_name or {sender_name, receiver_name} != set(agents):
        raise ValueError("Sender and receiver must name the two action-spec agents")
    if agents[sender_name].gripper_dof != 1:
        raise ValueError("Handover sender must have exactly one gripper DoF")
    if not 0 < receiver_delay_steps < candidate.horizon:
        raise ValueError("receiver_delay_steps must satisfy 0 < delay steps < candidate horizon")
    if not 0 <= sender_release_step < candidate.horizon:
        raise ValueError("sender_release_step must satisfy 0 <= release step < candidate horizon")
    if not np.isfinite(sender_release_target):
        raise ValueError("sender_release_target must be finite")

    initial = np.asarray(initial_state, dtype=np.float64)
    if initial.shape != (candidate.action_spec.dimension,) or not np.isfinite(initial).all():
        raise ValueError(
            f"Initial state must be a finite ({candidate.action_spec.dimension},)-vector"
        )
    actions = np.asarray(candidate.actions, dtype=np.float64)
    agent_slices: dict[str, slice] = {}
    gripper_indices: dict[str, int] = {}
    offset = 0
    for agent in candidate.action_spec.agents:
        agent_slices[agent.name] = slice(offset, offset + agent.dimension)
        if agent.gripper_dof == 1:
            gripper_indices[agent.name] = offset + agent.arm_dof
        offset += agent.dimension

    sender_released = actions.copy()
    sender_released[sender_release_step:, gripper_indices[sender_name]] = sender_release_target
    receiver_delayed = _delayed_agent_actions(
        actions,
        initial_state=initial,
        agent_slice=agent_slices[receiver_name],
        delay_steps=receiver_delay_steps,
    )
    released_and_delayed = sender_released.copy()
    released_and_delayed[:, agent_slices[receiver_name]] = receiver_delayed[
        :, agent_slices[receiver_name]
    ]

    base_id = candidate.candidate_id
    component_ids = {
        sender_name: {
            "policy": f"{base_id}:{sender_name}:policy",
            "released": (
                f"{base_id}:{sender_name}:release-{sender_release_step}"
                f"-target-{sender_release_target:g}"
            ),
        },
        receiver_name: {
            "policy": f"{base_id}:{receiver_name}:policy",
            "delayed": f"{base_id}:{receiver_name}:delay-{receiver_delay_steps}",
        },
    }

    def variant(
        candidate_id: str,
        role: str,
        variant_actions: np.ndarray,
        *,
        sender_component: str,
        receiver_component: str,
        preserve_source_metadata: bool = False,
    ) -> JointActionCandidate:
        metadata = dict(candidate.metadata) if preserve_source_metadata else {}
        metadata.update(
            {
                "proposer": "structured_handover_timing",
                "handover_release_protocol_version": HANDOVER_RELEASE_PROTOCOL_VERSION,
                "handover_timing_role": role,
                "sender_name": sender_name,
                "receiver_name": receiver_name,
                "sender_release_step": sender_release_step,
                "sender_release_target": float(sender_release_target),
                "receiver_delay_steps": receiver_delay_steps,
                "source_candidate_id": base_id,
                "component_source_ids": {
                    sender_name: sender_component,
                    receiver_name: receiver_component,
                },
            }
        )
        return JointActionCandidate.from_sequence(
            candidate_id=candidate_id,
            actions=variant_actions,
            action_spec=candidate.action_spec,
            policy_score=candidate.policy_score,
            generation_seed=candidate.generation_seed,
            metadata=metadata,
        )

    baseline = variant(
        base_id,
        "policy-baseline",
        actions,
        sender_component=component_ids[sender_name]["policy"],
        receiver_component=component_ids[receiver_name]["policy"],
        preserve_source_metadata=True,
    )
    mismatch = variant(
        f"{base_id}:handover-release-{sender_release_step}-receiver-delay-{receiver_delay_steps}",
        "sender-released-receiver-delayed",
        released_and_delayed,
        sender_component=component_ids[sender_name]["released"],
        receiver_component=component_ids[receiver_name]["delayed"],
    )
    sender_only = variant(
        f"{base_id}:handover-release-{sender_release_step}",
        "sender-released-receiver-policy",
        sender_released,
        sender_component=component_ids[sender_name]["released"],
        receiver_component=component_ids[receiver_name]["policy"],
    )
    receiver_only = variant(
        f"{base_id}:handover-receiver-delay-{receiver_delay_steps}",
        "sender-policy-receiver-delayed",
        receiver_delayed,
        sender_component=component_ids[sender_name]["policy"],
        receiver_component=component_ids[receiver_name]["delayed"],
    )
    return HandoverReleaseQuartet(
        source_candidate=candidate,
        candidates=(baseline, mismatch, sender_only, receiver_only),
        sender_name=sender_name,
        receiver_name=receiver_name,
        sender_release_step=sender_release_step,
        sender_release_target=float(sender_release_target),
        receiver_delay_steps=receiver_delay_steps,
    )
