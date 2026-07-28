"""Oracle-free diversity filtering for larger natural candidate draws."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..evaluation.diversity import candidate_action_distance_matrix
from ..interfaces import JointActionProposer
from ..schemas import JointActionCandidate, Observation

SELECTION_PROTOCOL_VERSION = "0.2.0"


@dataclass(frozen=True, slots=True)
class CandidatePoolProposal:
    """Natural draws and the fixed subset exposed to every downstream selector."""

    draw_candidates: tuple[JointActionCandidate, ...]
    selected_candidates: tuple[JointActionCandidate, ...]
    selected_indices: tuple[int, ...]
    strategy: str
    distance_matrix: tuple[tuple[float, ...], ...]
    selection_trace: tuple[dict[str, Any], ...]
    event_weight: float
    gripper_open_threshold: float

    def manifest(self) -> dict[str, Any]:
        distances = np.asarray(self.distance_matrix, dtype=np.float64)
        upper_triangle = distances[np.triu_indices(len(distances), k=1)]
        return {
            "protocol_version": SELECTION_PROTOCOL_VERSION,
            "strategy": self.strategy,
            "oracle_free": True,
            "selection_inputs": ["joint_action_trajectories", "initial_joint_state"],
            "draw_count": len(self.draw_candidates),
            "selected_count": len(self.selected_candidates),
            "draw_candidate_ids": [
                candidate.candidate_id for candidate in self.draw_candidates
            ],
            "selected_candidate_ids": [
                candidate.candidate_id for candidate in self.selected_candidates
            ],
            "selected_indices": list(self.selected_indices),
            "policy_baseline_candidate_id": self.draw_candidates[0].candidate_id,
            "policy_baseline_retained": self.selected_indices[0] == 0,
            "event_weight": self.event_weight,
            "gripper_open_threshold": self.gripper_open_threshold,
            "distance": {
                "definition": "mean_arm_qpos_l1_plus_weighted_gripper_state_hamming",
                "pairwise_min": float(upper_triangle.min()),
                "pairwise_mean": float(upper_triangle.mean()),
                "pairwise_max": float(upper_triangle.max()),
            },
            "selection_trace": list(self.selection_trace),
        }


def _candidate_arrays(
    candidates: tuple[JointActionCandidate, ...],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    if len(candidates) < 2:
        raise ValueError("Candidate diversity selection requires at least two draws")
    action_spec = candidates[0].action_spec
    if any(candidate.action_spec != action_spec for candidate in candidates):
        raise ValueError("All candidate draws must use the same action specification")
    actions = np.asarray([candidate.actions for candidate in candidates], dtype=np.float64)
    if actions.ndim != 3 or not np.isfinite(actions).all():
        raise ValueError("Candidate draws must have equal-shape finite action trajectories")

    arm_indices: list[int] = []
    gripper_indices: list[int] = []
    offset = 0
    for agent in action_spec.agents:
        arm_indices.extend(range(offset, offset + agent.arm_dof))
        gripper_indices.extend(
            range(
                offset + agent.arm_dof,
                offset + agent.arm_dof + agent.gripper_dof,
            )
        )
        offset += agent.dimension
    return actions, tuple(arm_indices), tuple(gripper_indices)


def _distance_matrix(
    candidates: tuple[JointActionCandidate, ...],
    *,
    initial_state: tuple[float, ...],
    event_weight: float,
    gripper_open_threshold: float,
) -> np.ndarray:
    if event_weight < 0.0 or not np.isfinite(event_weight):
        raise ValueError("event_weight must be finite and non-negative")
    if not np.isfinite(gripper_open_threshold):
        raise ValueError("gripper_open_threshold must be finite")

    actions, _, _ = _candidate_arrays(candidates)
    return candidate_action_distance_matrix(
        actions,
        initial_state=initial_state,
        action_spec=candidates[0].action_spec,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )


def select_diverse_candidates(
    candidates: tuple[JointActionCandidate, ...],
    *,
    count: int,
    initial_state: tuple[float, ...],
    event_weight: float = 0.1,
    gripper_open_threshold: float = 0.8,
) -> CandidatePoolProposal:
    """Keep the policy baseline, then select farthest points without labels."""
    if count < 2:
        raise ValueError("Selected candidate count must be at least two")
    if count > len(candidates):
        raise ValueError("Selected candidate count cannot exceed the draw count")
    distances = _distance_matrix(
        candidates,
        initial_state=initial_state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    if count == len(candidates):
        selected_indices = tuple(range(count))
        trace = tuple(
            {"rank": rank, "draw_index": index, "criterion": "all_draws"}
            for rank, index in enumerate(selected_indices)
        )
    else:
        selected = [0]
        trace_items: list[dict[str, Any]] = [
            {
                "rank": 0,
                "draw_index": 0,
                "criterion": "policy_baseline_anchor",
            }
        ]
        while len(selected) < count:
            min_distance = distances[:, selected].min(axis=1)
            min_distance[np.asarray(selected)] = -np.inf
            next_index = int(np.argmax(min_distance))
            trace_items.append(
                {
                    "rank": len(selected),
                    "draw_index": next_index,
                    "criterion": "maximin",
                    "score": float(min_distance[next_index]),
                }
            )
            selected.append(next_index)
        selected_indices = tuple(selected)
        trace = tuple(trace_items)

    return CandidatePoolProposal(
        draw_candidates=candidates,
        selected_candidates=tuple(candidates[index] for index in selected_indices),
        selected_indices=selected_indices,
        strategy="diverse-fps",
        distance_matrix=tuple(tuple(float(value) for value in row) for row in distances),
        selection_trace=trace,
        event_weight=float(event_weight),
        gripper_open_threshold=float(gripper_open_threshold),
    )


def propose_candidate_pool(
    proposer: JointActionProposer,
    observation: Observation,
    *,
    count: int,
    draw_count: int | None = None,
    strategy: str = "prefix",
    event_weight: float = 0.1,
    gripper_open_threshold: float = 0.8,
) -> CandidatePoolProposal:
    """Draw natural candidates, then freeze a prefix or diverse subset."""
    resolved_draw_count = count if draw_count is None else draw_count
    if count < 2 or resolved_draw_count < count:
        raise ValueError("Candidate counts must satisfy draw_count >= count >= 2")
    if strategy not in {"prefix", "diverse-fps"}:
        raise ValueError(f"Unknown candidate selection strategy: {strategy}")

    draws = tuple(proposer.propose(observation, resolved_draw_count))
    if len(draws) != resolved_draw_count:
        raise ValueError(
            f"Proposer returned {len(draws)} draws; expected {resolved_draw_count}"
        )
    if strategy == "diverse-fps":
        return select_diverse_candidates(
            draws,
            count=count,
            initial_state=observation.state,
            event_weight=event_weight,
            gripper_open_threshold=gripper_open_threshold,
        )

    distances = _distance_matrix(
        draws,
        initial_state=observation.state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    selected_indices = tuple(range(count))
    return CandidatePoolProposal(
        draw_candidates=draws,
        selected_candidates=draws[:count],
        selected_indices=selected_indices,
        strategy="prefix",
        distance_matrix=tuple(tuple(float(value) for value in row) for row in distances),
        selection_trace=tuple(
            {"rank": rank, "draw_index": index, "criterion": "prefix"}
            for rank, index in enumerate(selected_indices)
        ),
        event_weight=float(event_weight),
        gripper_open_threshold=float(gripper_open_threshold),
    )
