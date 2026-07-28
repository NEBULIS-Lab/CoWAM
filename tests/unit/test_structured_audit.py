from copy import deepcopy

from cowam.evaluation.structured_audit import audit_handover_release_pool


def _payloads() -> tuple[dict, list[dict], list[dict]]:
    ids = ("baseline", "mismatch", "sender-only", "receiver-only")
    roles = (
        "policy_baseline",
        "sender_released_receiver_delayed",
        "sender_released_receiver_policy",
        "sender_policy_receiver_delayed",
    )
    components = {
        "baseline": {"left": "left-policy", "right": "right-policy"},
        "mismatch": {"left": "left-release", "right": "right-delay"},
        "sender-only": {"left": "left-release", "right": "right-policy"},
        "receiver-only": {"left": "left-policy", "right": "right-delay"},
    }
    manifest = {
        "strategy": "handover-release-quartet",
        "protocol_version": "0.1.0",
        "pool_origin": "structured_handover_timing",
        "oracle_free": True,
        "synthetic": True,
        "policy_baseline_retained": True,
        "sender_name": "left",
        "receiver_name": "right",
        "candidate_ids": list(ids),
        "roles": list(roles),
        "component_source_ids": components,
    }
    outcomes = []
    labels = []
    for candidate_id in ids:
        valid = candidate_id != "mismatch"
        outcomes.append(
            {
                "candidate_id": candidate_id,
                "individual_validity": {"left": True, "right": True},
                "jointly_valid": valid,
                "failure_modes": [] if valid else ["synchronization"],
            }
        )
        labels.append(
            {
                "candidate_id": candidate_id,
                "collision_free": True,
                "event_timestamps": (
                    {"sender_release": 9.0, "receiver_secure": 14.0}
                    if candidate_id == "mismatch"
                    else {}
                ),
            }
        )
    return manifest, outcomes, labels


def test_structured_audit_accepts_strict_handover_boundary() -> None:
    manifest, outcomes, labels = _payloads()

    report = audit_handover_release_pool(manifest, outcomes, labels)

    assert report["integrity_ok"] is True
    assert report["structured_boundary_detected"] is True
    assert report["strict_ivji_count"] == 1
    assert report["natural_gate_eligible"] is False


def test_structured_audit_separates_integrity_from_negative_result() -> None:
    manifest, outcomes, labels = _payloads()
    negative_outcomes = deepcopy(outcomes)
    negative_outcomes[1]["jointly_valid"] = True
    negative_outcomes[1]["failure_modes"] = []

    report = audit_handover_release_pool(manifest, negative_outcomes, labels)

    assert report["integrity_ok"] is True
    assert report["structured_boundary_detected"] is False
    assert report["strict_ivji_count"] == 0
