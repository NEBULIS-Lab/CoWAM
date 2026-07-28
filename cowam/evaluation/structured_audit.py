"""Integrity and boundary checks for structured handover factor pools."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

_EXPECTED_ROLES = (
    "policy_baseline",
    "sender_released_receiver_delayed",
    "sender_released_receiver_policy",
    "sender_policy_receiver_delayed",
)


def audit_handover_release_pool(
    manifest: Mapping[str, Any],
    outcomes: Sequence[Mapping[str, Any]],
    labels: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate provenance and the strict-IVJI boundary acceptance criteria."""
    if manifest.get("strategy") != "handover-release-quartet":
        raise ValueError("Expected a handover-release-quartet manifest")
    candidate_ids = tuple(str(value) for value in manifest.get("candidate_ids", ()))
    roles = tuple(str(value) for value in manifest.get("roles", ()))
    if len(candidate_ids) != 4 or len(set(candidate_ids)) != 4:
        raise ValueError("Handover release audit requires four unique candidate IDs")
    if roles != _EXPECTED_ROLES:
        raise ValueError(f"Unexpected handover quartet roles: {roles}")

    sender = str(manifest["sender_name"])
    receiver = str(manifest["receiver_name"])
    if not sender or not receiver or sender == receiver:
        raise ValueError("Manifest must identify distinct sender and receiver agents")
    components_payload = manifest.get("component_source_ids")
    if not isinstance(components_payload, Mapping):
        raise ValueError("Manifest is missing component_source_ids")
    components: dict[str, dict[str, str]] = {}
    for candidate_id in candidate_ids:
        payload = components_payload.get(candidate_id)
        if not isinstance(payload, Mapping) or set(payload) != {sender, receiver}:
            raise ValueError(f"Invalid component provenance for {candidate_id}")
        components[candidate_id] = {
            sender: str(payload[sender]),
            receiver: str(payload[receiver]),
        }

    sender_levels = tuple(sorted({payload[sender] for payload in components.values()}))
    receiver_levels = tuple(sorted({payload[receiver] for payload in components.values()}))
    observed_combinations = {
        (payload[sender], payload[receiver]) for payload in components.values()
    }
    expected_combinations = set(product(sender_levels, receiver_levels))
    exact_factorial = bool(
        len(sender_levels) == 2
        and len(receiver_levels) == 2
        and observed_combinations == expected_combinations
    )

    outcome_by_id = _unique_by_id(outcomes, "outcome")
    label_by_id = _unique_by_id(labels, "label")
    if set(outcome_by_id) != set(candidate_ids):
        raise ValueError("Manifest and base-outcome candidate IDs must match exactly")
    missing_label_ids = set(candidate_ids) - set(label_by_id)
    if missing_label_ids:
        raise ValueError(f"Labels are missing base candidate IDs: {sorted(missing_label_ids)}")

    candidates = []
    for candidate_id, role in zip(candidate_ids, roles, strict=True):
        outcome = outcome_by_id[candidate_id]
        label = label_by_id[candidate_id]
        validity = outcome.get("individual_validity", {})
        individually_valid = bool(validity) and all(bool(value) for value in validity.values())
        jointly_valid = bool(outcome["jointly_valid"])
        failure_modes = tuple(str(value) for value in outcome.get("failure_modes", ()))
        candidates.append(
            {
                "candidate_id": candidate_id,
                "role": role,
                "component_source_ids": components[candidate_id],
                "individual_validity": dict(validity),
                "individually_valid": individually_valid,
                "jointly_valid": jointly_valid,
                "strict_ivji": individually_valid and not jointly_valid,
                "failure_modes": list(failure_modes),
                "collision_free": bool(
                    label.get("collision_free", "collision" not in failure_modes)
                ),
                "event_timestamps": dict(label.get("event_timestamps", {})),
            }
        )
    by_role = {candidate["role"]: candidate for candidate in candidates}
    mismatch = by_role["sender_released_receiver_delayed"]
    sender_only = by_role["sender_released_receiver_policy"]
    receiver_only = by_role["sender_policy_receiver_delayed"]
    baseline = by_role["policy_baseline"]
    mismatch_events = mismatch["event_timestamps"]
    release_time = mismatch_events.get("sender_release")
    receiver_time = mismatch_events.get("receiver_secure")
    release_before_receiver = bool(
        release_time is not None
        and receiver_time is not None
        and float(release_time) < float(receiver_time)
    )

    checks = {
        "oracle_free_manifest": manifest.get("oracle_free") is True,
        "synthetic_manifest": manifest.get("synthetic") is True,
        "policy_baseline_retained": manifest.get("policy_baseline_retained") is True,
        "exact_two_by_two_factorial": exact_factorial,
        "baseline_coordination_valid": baseline["jointly_valid"],
        "sender_release_single_factor_valid": sender_only["jointly_valid"],
        "receiver_delay_single_factor_valid": receiver_only["jointly_valid"],
        "mismatch_strict_ivji": mismatch["strict_ivji"],
        "mismatch_collision_free": mismatch["collision_free"],
        "mismatch_release_before_receiver": release_before_receiver,
    }
    integrity_keys = (
        "oracle_free_manifest",
        "synthetic_manifest",
        "policy_baseline_retained",
        "exact_two_by_two_factorial",
    )
    return {
        "strategy": manifest["strategy"],
        "protocol_version": manifest["protocol_version"],
        "pool_origin": manifest["pool_origin"],
        "evidence_scope": "structured_synthetic",
        "natural_gate_eligible": False,
        "sender_name": sender,
        "receiver_name": receiver,
        "factor_levels": {
            sender: list(sender_levels),
            receiver: list(receiver_levels),
        },
        "candidate_count": len(candidates),
        "coordination_valid_count": sum(candidate["jointly_valid"] for candidate in candidates),
        "strict_ivji_count": sum(candidate["strict_ivji"] for candidate in candidates),
        "candidates": candidates,
        "checks": checks,
        "integrity_ok": all(checks[key] for key in integrity_keys),
        "structured_boundary_detected": all(checks.values()),
    }


def _unique_by_id(
    values: Sequence[Mapping[str, Any]],
    value_name: str,
) -> dict[str, Mapping[str, Any]]:
    result = {}
    for value in values:
        candidate_id = str(value["candidate_id"])
        if candidate_id in result:
            raise ValueError(f"Duplicate {value_name} ID: {candidate_id}")
        result[candidate_id] = value
    return result
