"""Oracle-free policy-derived event and phase candidate augmentation."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..evaluation.diversity import (
    candidate_action_distance_matrix,
    summarize_candidate_actions,
)
from ..schemas import ActionSpec, JointActionCandidate
from .diversity import select_diverse_candidates

EVENT_DIVERSE_PROTOCOL_VERSION = "0.2.0"


@dataclass(frozen=True, slots=True)
class EventDiverseCandidatePool:
    """Natural draws, generated catalog, and frozen downstream candidate pool."""

    natural_draws: tuple[JointActionCandidate, ...]
    catalog_candidates: tuple[JointActionCandidate, ...]
    selected_candidates: tuple[JointActionCandidate, ...]
    selected_catalog_indices: tuple[int, ...]
    candidate_records: tuple[dict[str, Any], ...]
    selection_trace: tuple[dict[str, Any], ...]
    distance_matrix: tuple[tuple[float, ...], ...]
    natural_quota: int
    event_offsets: tuple[int, ...]
    phase_offsets: tuple[int, ...]
    event_weight: float
    gripper_open_threshold: float

    def manifest(self) -> dict[str, Any]:
        natural_actions = np.asarray(
            [candidate.actions for candidate in self.natural_draws],
            dtype=np.float64,
        )
        selected_actions = np.asarray(
            [candidate.actions for candidate in self.selected_candidates],
            dtype=np.float64,
        )
        initial_state = tuple(
            float(value)
            for value in self.candidate_records[0]["initial_state"]
        )
        natural_diversity = summarize_candidate_actions(
            natural_actions,
            initial_state=initial_state,
            action_spec=self.natural_draws[0].action_spec,
            gripper_open_threshold=self.gripper_open_threshold,
        )
        selected_diversity = summarize_candidate_actions(
            selected_actions,
            initial_state=initial_state,
            action_spec=self.natural_draws[0].action_spec,
            gripper_open_threshold=self.gripper_open_threshold,
        )
        event_gain = {}
        for agent in self.natural_draws[0].action_spec.agents:
            natural = natural_diversity["gripper"].get(agent.name)
            selected = selected_diversity["gripper"].get(agent.name)
            if natural is None or selected is None:
                continue
            event_gain[agent.name] = {
                "unique_pattern_gain": int(
                    selected["unique_pattern_count"] - natural["unique_pattern_count"]
                ),
                "unique_transition_step_gain": int(
                    selected["unique_transition_step_count"]
                    - natural["unique_transition_step_count"]
                ),
            }

        selected_records = [
            self.candidate_records[index] for index in self.selected_catalog_indices
        ]
        selected_origin_counts = Counter(
            str(record["candidate_origin"]) for record in selected_records
        )
        selected_distances = np.asarray(self.distance_matrix, dtype=np.float64)[
            np.ix_(self.selected_catalog_indices, self.selected_catalog_indices)
        ]
        upper = selected_distances[
            np.triu_indices(len(self.selected_catalog_indices), k=1)
        ]
        digest = hashlib.sha256()
        for candidate in self.catalog_candidates:
            digest.update(candidate.candidate_id.encode("utf-8"))
            digest.update(np.asarray(candidate.actions, dtype=np.float32).tobytes())
        return {
            "protocol_version": EVENT_DIVERSE_PROTOCOL_VERSION,
            "strategy": "natural-plus-event-phase-maximin",
            "candidate_distribution": "policy_derived_event_augmentation",
            "oracle_free": True,
            "augmentation": True,
            "synthetic_control": False,
            "natural_fastwam_only": False,
            "natural_environment_eligible": True,
            "selection_inputs": [
                "natural_joint_action_draws",
                "initial_joint_state",
                "fixed_event_offsets",
                "fixed_phase_offsets",
            ],
            "forbidden_selection_inputs": [
                "oracle_labels",
                "simulator_futures",
                "learned_scores",
                "evaluation_outcomes",
            ],
            "natural_draw_count": len(self.natural_draws),
            "catalog_count": len(self.catalog_candidates),
            "selected_count": len(self.selected_candidates),
            "natural_quota": self.natural_quota,
            "event_offsets": list(self.event_offsets),
            "phase_offsets": list(self.phase_offsets),
            "event_weight": self.event_weight,
            "gripper_open_threshold": self.gripper_open_threshold,
            "policy_baseline_candidate_id": self.natural_draws[0].candidate_id,
            "policy_baseline_retained": self.selected_catalog_indices[0] == 0,
            "natural_candidate_ids": [
                candidate.candidate_id for candidate in self.natural_draws
            ],
            "catalog_candidate_ids": [
                candidate.candidate_id for candidate in self.catalog_candidates
            ],
            "selected_candidate_ids": [
                candidate.candidate_id for candidate in self.selected_candidates
            ],
            "selected_catalog_indices": list(self.selected_catalog_indices),
            "selected_origin_counts": dict(sorted(selected_origin_counts.items())),
            "candidate_records": list(self.candidate_records),
            "selection_trace": list(self.selection_trace),
            "natural_diversity": natural_diversity,
            "selected_diversity": selected_diversity,
            "event_gain": event_gain,
            "event_support_added": any(
                value["unique_pattern_gain"] > 0
                or value["unique_transition_step_gain"] > 0
                for value in event_gain.values()
            ),
            "selected_distance": {
                "definition": "mean_arm_qpos_l1_plus_weighted_gripper_state_hamming",
                "pairwise_min": float(upper.min()),
                "pairwise_mean": float(upper.mean()),
                "pairwise_max": float(upper.max()),
            },
            "catalog_digest_sha256": digest.hexdigest(),
        }


def _layout(action_spec: ActionSpec) -> tuple[dict[str, slice], dict[str, int]]:
    slices: dict[str, slice] = {}
    grippers: dict[str, int] = {}
    offset = 0
    for agent in action_spec.agents:
        slices[agent.name] = slice(offset, offset + agent.dimension)
        if agent.gripper_dof == 1:
            grippers[agent.name] = offset + agent.arm_dof
        offset += agent.dimension
    return slices, grippers


def _shift_time(values: np.ndarray, *, initial: np.ndarray, offset: int) -> np.ndarray:
    if offset == 0 or abs(offset) >= len(values):
        raise ValueError("Time-shift offsets must be non-zero and smaller than the horizon")
    shifted = values.copy()
    if offset > 0:
        shifted[:offset] = initial
        shifted[offset:] = values[:-offset]
    else:
        advance = -offset
        shifted[:-advance] = values[advance:]
        shifted[-advance:] = values[-1]
    return shifted


def _transition_signature(
    candidate: JointActionCandidate,
    *,
    initial_state: np.ndarray,
    gripper_indices: dict[str, int],
    threshold: float,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    actions = np.asarray(candidate.actions, dtype=np.float64)
    signature = []
    for agent_name, index in gripper_indices.items():
        pattern = np.concatenate(
            (
                np.asarray([initial_state[index] > threshold], dtype=bool),
                actions[:, index] > threshold,
            )
        )
        transitions = tuple(int(value) for value in np.flatnonzero(pattern[1:] != pattern[:-1]))
        signature.append((agent_name, transitions))
    return tuple(signature)


def _record(
    candidate: JointActionCandidate,
    *,
    catalog_index: int,
    source_index: int,
    source_candidate_id: str,
    candidate_origin: str,
    transform: str,
    initial_state: np.ndarray,
    agent: str | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    return {
        "catalog_index": catalog_index,
        "candidate_id": candidate.candidate_id,
        "candidate_origin": candidate_origin,
        "source_index": source_index,
        "source_candidate_id": source_candidate_id,
        "transform": transform,
        "agent": agent,
        "offset": offset,
        "initial_state": initial_state.tolist(),
    }


def compose_event_diverse_pool(
    natural_draws: tuple[JointActionCandidate, ...],
    *,
    initial_state: tuple[float, ...],
    count: int,
    natural_quota: int,
    event_offsets: tuple[int, ...] = (-4, 4),
    phase_offsets: tuple[int, ...] = (-2, 2),
    event_weight: float = 0.5,
    gripper_open_threshold: float = 0.8,
) -> EventDiverseCandidatePool:
    """Build a deterministic policy-derived pool without outcome information."""
    if len(natural_draws) < 2:
        raise ValueError("Event-diverse proposal requires at least two natural draws")
    if count < 2:
        raise ValueError("Selected candidate count must be at least two")
    if not 1 <= natural_quota <= min(count, len(natural_draws)):
        raise ValueError("natural_quota must be in [1, min(count, natural_draw_count)]")
    offsets = (*event_offsets, *phase_offsets)
    if not offsets or any(offset == 0 for offset in offsets):
        raise ValueError("Event and phase offsets must be non-empty and non-zero")
    if len(set(event_offsets)) != len(event_offsets) or len(set(phase_offsets)) != len(
        phase_offsets
    ):
        raise ValueError("Event and phase offsets must not contain duplicates")
    if event_weight < 0.0 or not np.isfinite(event_weight):
        raise ValueError("event_weight must be finite and non-negative")
    if not np.isfinite(gripper_open_threshold):
        raise ValueError("gripper_open_threshold must be finite")

    action_spec = natural_draws[0].action_spec
    horizon = natural_draws[0].horizon
    if any(
        candidate.action_spec != action_spec or candidate.horizon != horizon
        for candidate in natural_draws
    ):
        raise ValueError("Natural draws must share one action spec and horizon")
    if any(abs(offset) >= horizon for offset in offsets):
        raise ValueError("Every event and phase offset must be smaller than the horizon")
    initial = np.asarray(initial_state, dtype=np.float64)
    if initial.shape != (action_spec.dimension,) or not np.isfinite(initial).all():
        raise ValueError(
            f"Initial state must be a finite ({action_spec.dimension},)-vector"
        )

    agent_slices, gripper_indices = _layout(action_spec)
    catalog = list(natural_draws)
    records = [
        _record(
            candidate,
            catalog_index=index,
            source_index=index,
            source_candidate_id=candidate.candidate_id,
            candidate_origin="natural_fastwam",
            transform="identity",
            initial_state=initial,
        )
        for index, candidate in enumerate(natural_draws)
    ]
    digests = {
        hashlib.sha256(np.asarray(candidate.actions, dtype=np.float32).tobytes()).digest()
        for candidate in natural_draws
    }

    def append_variant(
        source: JointActionCandidate,
        source_index: int,
        variant_actions: np.ndarray,
        *,
        transform: str,
        agent_name: str,
        offset: int,
    ) -> None:
        digest = hashlib.sha256(
            np.asarray(variant_actions, dtype=np.float32).tobytes()
        ).digest()
        if digest in digests:
            return
        digests.add(digest)
        offset_id = f"p{offset}" if offset > 0 else f"m{-offset}"
        candidate = JointActionCandidate.from_sequence(
            candidate_id=(
                f"{source.candidate_id}:event-v2:{transform}:{agent_name}:{offset_id}"
            ),
            actions=variant_actions,
            action_spec=source.action_spec,
            policy_score=source.policy_score,
            generation_seed=source.generation_seed,
            metadata={
                **source.metadata,
                "proposer": "cowam_event_diverse",
                "event_diverse_protocol_version": EVENT_DIVERSE_PROTOCOL_VERSION,
                "candidate_origin": "policy_derived_event_augmentation",
                "source_candidate_id": source.candidate_id,
                "source_candidate_index": source_index,
                "transform": transform,
                "transform_agent": agent_name,
                "transform_offset": offset,
            },
        )
        catalog.append(candidate)
        records.append(
            _record(
                candidate,
                catalog_index=len(catalog) - 1,
                source_index=source_index,
                source_candidate_id=source.candidate_id,
                candidate_origin="policy_derived_event_augmentation",
                transform=transform,
                initial_state=initial,
                agent=agent_name,
                offset=offset,
            )
        )

    for source_index, source in enumerate(natural_draws):
        source_actions = np.asarray(source.actions, dtype=np.float64)
        for agent_name, gripper_index in gripper_indices.items():
            pattern = np.concatenate(
                (
                    np.asarray([initial[gripper_index] > gripper_open_threshold]),
                    source_actions[:, gripper_index] > gripper_open_threshold,
                )
            )
            if np.any(pattern[1:] != pattern[:-1]):
                for offset in event_offsets:
                    variant = source_actions.copy()
                    shifted = _shift_time(
                        source_actions[:, gripper_index : gripper_index + 1],
                        initial=initial[gripper_index : gripper_index + 1],
                        offset=offset,
                    )
                    variant[:, gripper_index : gripper_index + 1] = shifted
                    append_variant(
                        source,
                        source_index,
                        variant,
                        transform="gripper_event_shift",
                        agent_name=agent_name,
                        offset=offset,
                    )
        for agent_name, agent_slice in agent_slices.items():
            for offset in phase_offsets:
                variant = source_actions.copy()
                shifted = _shift_time(
                    source_actions[:, agent_slice],
                    initial=initial[agent_slice],
                    offset=offset,
                )
                variant[:, agent_slice] = shifted
                append_variant(
                    source,
                    source_index,
                    variant,
                    transform="agent_phase_shift",
                    agent_name=agent_name,
                    offset=offset,
                )

    if len(catalog) < count:
        raise ValueError(
            f"Only {len(catalog)} unique candidates are available; requested {count}"
        )
    catalog_tuple = tuple(catalog)
    distances = candidate_action_distance_matrix(
        np.asarray([candidate.actions for candidate in catalog_tuple], dtype=np.float64),
        initial_state=initial,
        action_spec=action_spec,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    natural_selection = select_diverse_candidates(
        natural_draws,
        count=natural_quota,
        initial_state=initial_state,
        event_weight=event_weight,
        gripper_open_threshold=gripper_open_threshold,
    )
    selected = list(natural_selection.selected_indices)
    trace: list[dict[str, Any]] = [
        {
            "rank": rank,
            "catalog_index": index,
            "candidate_id": catalog[index].candidate_id,
            "criterion": "natural_quota_" + natural_selection.selection_trace[rank][
                "criterion"
            ],
        }
        for rank, index in enumerate(selected)
    ]
    seen_signatures = {
        item
        for index in selected
        for item in _transition_signature(
            catalog[index],
            initial_state=initial,
            gripper_indices=gripper_indices,
            threshold=gripper_open_threshold,
        )
    }
    transform_priority = {
        "identity": 0,
        "agent_phase_shift": 1,
        "gripper_event_shift": 2,
    }
    while len(selected) < count:
        selected_array = np.asarray(selected, dtype=np.int64)
        best_index = -1
        best_key: tuple[int, int, float, int] | None = None
        best_gain = 0
        best_distance = 0.0
        for index, record in enumerate(records):
            if index in selected:
                continue
            signature = _transition_signature(
                catalog[index],
                initial_state=initial,
                gripper_indices=gripper_indices,
                threshold=gripper_open_threshold,
            )
            event_gain = sum(item not in seen_signatures for item in signature)
            min_distance = float(distances[index, selected_array].min())
            key = (
                event_gain,
                transform_priority[str(record["transform"])],
                min_distance,
                -index,
            )
            if best_key is None or key > best_key:
                best_index = index
                best_key = key
                best_gain = event_gain
                best_distance = min_distance
        if best_index < 0:
            raise RuntimeError("Unable to complete deterministic candidate selection")
        selected.append(best_index)
        selected_signature = _transition_signature(
            catalog[best_index],
            initial_state=initial,
            gripper_indices=gripper_indices,
            threshold=gripper_open_threshold,
        )
        seen_signatures.update(selected_signature)
        trace.append(
            {
                "rank": len(selected) - 1,
                "catalog_index": best_index,
                "candidate_id": catalog[best_index].candidate_id,
                "criterion": "event_signature_then_transform_then_maximin",
                "event_signature_gain": best_gain,
                "min_distance": best_distance,
            }
        )

    selected_indices = tuple(selected)
    return EventDiverseCandidatePool(
        natural_draws=natural_draws,
        catalog_candidates=catalog_tuple,
        selected_candidates=tuple(catalog[index] for index in selected_indices),
        selected_catalog_indices=selected_indices,
        candidate_records=tuple(records),
        selection_trace=tuple(trace),
        distance_matrix=tuple(
            tuple(float(value) for value in row) for row in distances
        ),
        natural_quota=natural_quota,
        event_offsets=tuple(event_offsets),
        phase_offsets=tuple(phase_offsets),
        event_weight=float(event_weight),
        gripper_open_threshold=float(gripper_open_threshold),
    )
