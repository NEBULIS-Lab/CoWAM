"""Strict partner-evidence accounting for individually valid joint-invalid actions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..schemas import CoordinationLabels, JointActionCandidate
from .gates import CandidateOutcome


@dataclass(frozen=True, slots=True)
class CandidatePartnerEvidence:
    candidate_id: str
    component_source_ids: Mapping[str, str]
    successful_partner_candidate_ids: Mapping[str, tuple[str, ...]]

    @property
    def individual_validity(self) -> dict[str, bool]:
        return {
            agent: bool(self.successful_partner_candidate_ids.get(agent, ()))
            for agent in self.component_source_ids
        }

    @property
    def individually_valid(self) -> bool:
        validity = self.individual_validity
        return bool(validity) and all(validity.values())


def component_source_ids(candidate: JointActionCandidate) -> dict[str, str]:
    agent_names = tuple(agent.name for agent in candidate.action_spec.agents)
    payload = candidate.metadata.get("component_source_ids")
    if payload is None:
        return {agent: candidate.candidate_id for agent in agent_names}
    if not isinstance(payload, Mapping):
        raise TypeError("component_source_ids metadata must be a mapping")
    if set(payload) != set(agent_names):
        raise ValueError(
            f"component_source_ids must contain exactly {sorted(agent_names)}, "
            f"got {sorted(payload)}"
        )
    result = {agent: str(payload[agent]) for agent in agent_names}
    if any(not source_id for source_id in result.values()):
        raise ValueError("component source IDs must not be empty")
    return result


def recombine_candidate(
    candidate_id: str,
    sources_by_agent: Mapping[str, JointActionCandidate],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> JointActionCandidate:
    if not sources_by_agent:
        raise ValueError("Candidate recombination requires one source per agent")
    first = next(iter(sources_by_agent.values()))
    action_spec = first.action_spec
    agent_names = tuple(agent.name for agent in action_spec.agents)
    if set(sources_by_agent) != set(agent_names):
        raise ValueError(
            f"Expected sources for {sorted(agent_names)}, got {sorted(sources_by_agent)}"
        )
    for source in sources_by_agent.values():
        if source.action_spec != action_spec:
            raise ValueError("All component sources must share one action spec")
        if source.horizon != first.horizon:
            raise ValueError("All component sources must share one horizon")

    actions = []
    for step in range(first.horizon):
        components = {
            agent: action_spec.split(sources_by_agent[agent].actions[step])[agent]
            for agent in agent_names
        }
        actions.append(action_spec.merge(components))

    source_ids = {
        agent: component_source_ids(sources_by_agent[agent])[agent]
        for agent in agent_names
    }
    candidate_metadata: dict[str, Any] = {
        "proposer": "component_recombination",
        "source_candidate_ids": {
            agent: sources_by_agent[agent].candidate_id for agent in agent_names
        },
        "component_source_ids": source_ids,
    }
    if metadata:
        candidate_metadata.update(metadata)
    return JointActionCandidate.from_sequence(
        candidate_id=candidate_id,
        actions=actions,
        action_spec=action_spec,
        metadata=candidate_metadata,
    )


def infer_partner_evidence(
    candidates: Sequence[JointActionCandidate],
    labels: Sequence[CoordinationLabels],
    *,
    require_task_success: bool = False,
) -> dict[str, CandidatePartnerEvidence]:
    candidate_by_id = _unique_by_id(candidates, "candidate")
    label_by_id = _unique_by_id(labels, "label")
    if set(candidate_by_id) != set(label_by_id):
        raise ValueError("Candidates and labels must contain identical candidate IDs")

    successful_partners: dict[str, dict[str, set[str]]] = {}
    for candidate_id, candidate in candidate_by_id.items():
        label = label_by_id[candidate_id]
        evidence_eligible = label.coordination_valid and (
            label.task_success or not require_task_success
        )
        if not evidence_eligible:
            continue
        for agent, component_id in component_source_ids(candidate).items():
            successful_partners.setdefault(agent, {}).setdefault(component_id, set()).add(
                candidate_id
            )

    result = {}
    for candidate_id, candidate in candidate_by_id.items():
        source_ids = component_source_ids(candidate)
        partner_ids = {
            agent: tuple(sorted(successful_partners.get(agent, {}).get(component_id, ())))
            for agent, component_id in source_ids.items()
        }
        result[candidate_id] = CandidatePartnerEvidence(
            candidate_id=candidate_id,
            component_source_ids=source_ids,
            successful_partner_candidate_ids=partner_ids,
        )
    return result


def build_candidate_outcomes(
    *,
    task: str,
    episode_id: str,
    candidates: Sequence[JointActionCandidate],
    labels: Sequence[CoordinationLabels],
    baseline_candidate_id: str,
    oracle_candidate_id: str,
    task_success_by_candidate: Mapping[str, bool] | None = None,
    require_task_success_for_individual_validity: bool = False,
) -> tuple[CandidateOutcome, ...]:
    candidate_by_id = _unique_by_id(candidates, "candidate")
    label_by_id = _unique_by_id(labels, "label")
    if set(candidate_by_id) != set(label_by_id):
        raise ValueError("Candidates and labels must contain identical candidate IDs")
    for selected_id in (baseline_candidate_id, oracle_candidate_id):
        if selected_id not in candidate_by_id:
            raise ValueError(f"Selected candidate is not in the pool: {selected_id}")
    evidence = infer_partner_evidence(
        candidates,
        labels,
        require_task_success=require_task_success_for_individual_validity,
    )
    success_map = task_success_by_candidate or {}
    return tuple(
        CandidateOutcome(
            task=task,
            episode_id=episode_id,
            candidate_id=candidate.candidate_id,
            individual_validity=evidence[candidate.candidate_id].individual_validity,
            jointly_valid=label_by_id[candidate.candidate_id].coordination_valid,
            task_success=bool(
                success_map.get(
                    candidate.candidate_id,
                    label_by_id[candidate.candidate_id].task_success,
                )
            ),
            failure_modes=label_by_id[candidate.candidate_id].failure_modes,
            baseline_selected=candidate.candidate_id == baseline_candidate_id,
            oracle_selected=candidate.candidate_id == oracle_candidate_id,
        )
        for candidate in candidates
    )


def _unique_by_id(values: Sequence[Any], value_name: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for value in values:
        candidate_id = str(value.candidate_id)
        if candidate_id in result:
            raise ValueError(f"Duplicate {value_name} ID: {candidate_id}")
        result[candidate_id] = value
    return result
