"""Evidence-bounded claim decisions for the consolidation freeze."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _positive_effect(
    ranking: Mapping[str, Any],
    source: str,
    comparison: str,
) -> bool:
    effect = ranking["sources"][source]["effects"][comparison]
    return bool(
        effect.get("estimable")
        and effect.get("difference") is not None
        and float(effect["difference"]) > 0.0
    )


def _positive_lower_bound(
    ranking: Mapping[str, Any],
    source: str,
    comparison: str,
) -> bool:
    effect = ranking["sources"][source]["effects"][comparison]
    interval = effect.get("confidence_interval")
    return bool(
        effect.get("estimable")
        and interval is not None
        and float(interval[0]) > 0.0
    )


def derive_claim_ledger(
    *,
    ranking: Mapping[str, Any],
    runtime: Mapping[str, Any],
    funnel: Mapping[str, Any],
) -> dict[str, Any]:
    """Map measured gates to fixed paper claims without post-hoc tuning."""
    g1 = bool(ranking["gates"]["g1_passed"])
    g2 = bool(ranking["gates"]["g2_passed"])
    closed_loop = bool(ranking["gates"]["closed_loop_authorized"])
    fc_positive = all(
        _positive_effect(
            ranking, source, "cowam_minus_future_consensus"
        )
        for source in ("structured", "xwam")
    )
    fc_ci_positive = all(
        _positive_lower_bound(
            ranking, source, "cowam_minus_future_consensus"
        )
        for source in ("structured", "xwam")
    )

    if g1 and g2:
        ec1_status = "supported_fresh_future_conditioned"
        ec1_wording = "predicted-future-conditioned coordination ranking"
    elif g1:
        ec1_status = "supported_fresh_world_model_augmented_only"
        ec1_wording = "world-model-augmented coordination ranking"
    else:
        ec1_status = "development_positive_not_fresh_confirmed"
        ec1_wording = "development evidence only"

    return {
        "claims": {
            "EC1": {
                "status": ec1_status,
                "allowed_wording": ec1_wording,
                "fresh_g1_passed": g1,
                "fresh_g2_passed": g2,
            },
            "EC2": {
                "status": (
                    "fresh_positive_ci_both_sources"
                    if fc_ci_positive
                    else (
                        "fresh_directional_both_sources_ci_inconclusive"
                        if fc_positive
                        else "development_positive_not_fresh_reproduced"
                    )
                ),
                "fresh_positive_each_source": fc_positive,
                "fresh_ci_lower_positive_each_source": fc_ci_positive,
                "uniform_task_utility_superiority_allowed": False,
            },
            "EC3": {
                "status": (
                    "requires_completed_ec_r3"
                    if closed_loop
                    else "controlled_pilot_only_ec_r3_sealed"
                ),
                "existing_controlled_rescue": "4/4",
                "existing_exact_two_sided_p_value": 0.125,
                "fresh_closed_loop_authorized": closed_loop,
            },
            "EC4": {
                "status": (
                    "supported_exact_engineering"
                    if runtime.get("ok") is True
                    else "not_closed"
                ),
                "typed_dual_source_interface": runtime.get("ok") is True,
                "cross_proposer_quality_comparison_allowed": False,
            },
            "EC5": {
                "status": (
                    "supported_explicit_funnel"
                    if funnel.get("ok") is True
                    else "not_closed"
                ),
                "task_seed_independent_unit": (
                    funnel.get("independent_unit") == "task_seed"
                ),
                "infeasible_units_retained": funnel["stages"][
                    "expert_environment_feasibility"
                ]["infeasible_retained_in_denominator"],
            },
        },
        "explicitly_excluded": {
            "natural_task_success_superiority": True,
            "task_ood_transfer": True,
            "broad_robotwin_generalization": True,
            "uniform_superiority_over_all_baselines": True,
            "cross_pool_fastwam_xwam_quality_comparison": True,
            "replacement_of_failed_tasks_or_seeds": True,
        },
        "freeze_decision": {
            "method_or_threshold_tuning_allowed": False,
            "ec_r3_r4_authorized": closed_loop,
            "framework_can_freeze": bool(
                ranking.get("ok") is True
                and runtime.get("ok") is True
                and funnel.get("ok") is True
            ),
            "broad_scale_experiments_authorized": False,
            "reason": (
                "Evidence consolidation freezes the defensible claim boundary; "
                "it does not reopen the failed v0.3.2 task-transfer program."
            ),
        },
    }
