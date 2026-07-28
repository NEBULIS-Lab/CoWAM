"""Selection-opportunity metrics for fixed natural candidate pools."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def summarize_selection_opportunity(
    outcomes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize whether Oracle selection can rescue the fixed pool baseline."""
    if len(outcomes) < 2:
        raise ValueError("Selection-opportunity audit requires at least two candidates")
    candidate_ids = [str(outcome["candidate_id"]) for outcome in outcomes]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Candidate IDs must be unique")
    baselines = [outcome for outcome in outcomes if outcome.get("baseline_selected")]
    oracles = [outcome for outcome in outcomes if outcome.get("oracle_selected")]
    if len(baselines) != 1 or len(oracles) != 1:
        raise ValueError("Pool must contain exactly one baseline and one Oracle selection")
    baseline = baselines[0]
    oracle = oracles[0]
    alternatives = [
        outcome for outcome in outcomes if outcome["candidate_id"] != baseline["candidate_id"]
    ]
    valid_alternatives = [
        str(outcome["candidate_id"]) for outcome in alternatives if outcome["jointly_valid"]
    ]
    successful_alternatives = [
        str(outcome["candidate_id"]) for outcome in alternatives if outcome["task_success"]
    ]
    coordination_rescue_opportunity = bool(not baseline["jointly_valid"] and valid_alternatives)
    task_rescue_opportunity = bool(not baseline["task_success"] and successful_alternatives)
    return {
        "candidate_count": len(outcomes),
        "baseline_candidate_id": str(baseline["candidate_id"]),
        "oracle_candidate_id": str(oracle["candidate_id"]),
        "oracle_selection_changed": (baseline["candidate_id"] != oracle["candidate_id"]),
        "baseline_coordination_valid": bool(baseline["jointly_valid"]),
        "baseline_task_success": bool(baseline["task_success"]),
        "valid_alternative_candidate_ids": valid_alternatives,
        "successful_alternative_candidate_ids": successful_alternatives,
        "coordination_rescue_opportunity": coordination_rescue_opportunity,
        "task_rescue_opportunity": task_rescue_opportunity,
        "oracle_coordination_rescue": bool(
            coordination_rescue_opportunity and oracle["jointly_valid"]
        ),
        "oracle_task_rescue": bool(task_rescue_opportunity and oracle["task_success"]),
    }
