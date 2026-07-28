#!/usr/bin/env python3
"""Run E14 event-conditioned CoWAM through the frozen boundary evaluator."""

from __future__ import annotations

import os

from cowam import controlled_opportunity, xwam_branching
from cowam.coordination import v031
from cowam.coordination.e13 import E13OracleCoordinationLabeler
from cowam.coordination_validity_e14 import build_e14_coordination_validity_pool
from cowam.event_conditioned_coordination import (
    EventContractConfig,
    select_event_conditioned_candidate,
)

_INITIAL_OBJECT_STATES = {}


def _install_e14_overrides() -> None:
    family = os.environ["COWAM_COORDINATION_STRESS_FAMILY"].strip()
    cache_namespace = os.environ["COWAM_COORDINATION_CACHE_NAMESPACE"].strip()

    def build_pool(
        observation,
        natural_pool,
        *,
        task_name,
        initial_object_states,
        initial_agent_states,
        source_natural_index=0,
        release_step=0,
        release_target=1.0,
        release_arms=("left", "right"),
        future_transform="keep_source_natural_future",
    ):
        del release_step, release_arms, future_transform
        _INITIAL_OBJECT_STATES.clear()
        _INITIAL_OBJECT_STATES.update(initial_object_states)
        return build_e14_coordination_validity_pool(
            observation,
            natural_pool,
            task_name=task_name,
            initial_object_states=initial_object_states,
            initial_agent_states=initial_agent_states,
            stress_family=family,
            source_natural_index=source_natural_index,
            release_target=release_target,
            asymmetric_lift_steps=int(os.environ["COWAM_E14_LIFT_STEPS"]),
            asymmetric_lift_per_step=float(os.environ["COWAM_E14_LIFT_PER_STEP"]),
            asymmetric_hold_per_step=float(os.environ["COWAM_E14_HOLD_PER_STEP"]),
            release_lift_steps=int(os.environ["COWAM_E14_RELEASE_LIFT_STEPS"]),
            release_lift_per_step=float(
                os.environ["COWAM_E14_RELEASE_LIFT_PER_STEP"]
            ),
            release_post_steps=int(os.environ["COWAM_E14_RELEASE_POST_STEPS"]),
            convergence_steps=int(os.environ["COWAM_E14_CONVERGENCE_STEPS"]),
            final_separation_fraction=float(
                os.environ["COWAM_E14_FINAL_SEPARATION_FRACTION"]
            ),
        )

    original_provider_init = xwam_branching.XWAMProposalProvider.__init__

    def provider_init(self, client, *, cache_root, cache_namespace: str):
        del cache_namespace
        original_provider_init(
            self,
            client,
            cache_root=cache_root,
            cache_namespace=os.environ["COWAM_COORDINATION_CACHE_NAMESPACE"],
        )

    controlled_opportunity.build_controlled_cross_modal_opportunity_pool = build_pool
    xwam_branching.XWAMProposalProvider.__init__ = provider_init
    v031.V031OracleCoordinationLabeler = E13OracleCoordinationLabeler


def main() -> int:
    _install_e14_overrides()
    from scripts.experiments import run_oc_cowam_stratified_boundary as boundary

    original_freeze = boundary._freeze_selections
    task_name = os.environ["COWAM_E14_TASK"]
    contract = EventContractConfig(
        minimum_interarm_distance_m=float(
            os.environ["COWAM_E14_MINIMUM_INTERARM_DISTANCE"]
        ),
        maximum_lift_height_delta_m=float(
            os.environ["COWAM_E14_MAXIMUM_LIFT_HEIGHT_DELTA"]
        ),
        minimum_role_assignment_margin_m=float(
            os.environ["COWAM_E14_MINIMUM_ROLE_MARGIN"]
        ),
    )

    def freeze_with_event_cowam(**kwargs):
        controlled = kwargs["controlled"]
        future_scores = kwargs["future_scores"]
        frozen = original_freeze(**kwargs)
        baselines = {
            "opportunity_positive": controlled.stress_candidate_id,
            "opportunity_negative": controlled.natural_top1_candidate_id,
        }
        for stratum, baseline_id in baselines.items():
            selected_id, selection = select_event_conditioned_candidate(
                task_name=task_name,
                sources=controlled.pool.sources,
                scores=future_scores,
                baseline_candidate_id=baseline_id,
                initial_object_states=_INITIAL_OBJECT_STATES,
                config=contract,
            )
            frozen[stratum]["event_cowam"] = {
                "selected_candidate_id": selected_id,
                "selection": selection,
            }
            contract_only_id = selected_id
            contract_only_selection = dict(selection)
            if not selection["baseline_event_admissible"]:
                admissible = [
                    source.execution_candidate.candidate_id
                    for source in controlled.pool.sources
                    if selection["event_contract_audits"][
                        source.execution_candidate.candidate_id
                    ]["admissible"]
                ]
                contract_only_id = admissible[0] if admissible else None
                contract_only_selection.update(
                    {
                        "selected_candidate_id": contract_only_id,
                        "fallback_used": contract_only_id is None,
                        "reason": (
                            "first_event_admissible_in_policy_order"
                            if contract_only_id is not None
                            else "no_event_admissible_candidate"
                        ),
                        "ablation": "event_contract_without_learned_reranking",
                    }
                )
            else:
                contract_only_selection["ablation"] = (
                    "event_contract_without_learned_reranking"
                )
            frozen[stratum]["event_contract_only"] = {
                "selected_candidate_id": contract_only_id,
                "selection": contract_only_selection,
            }
        return frozen

    boundary._freeze_selections = freeze_with_event_cowam
    return boundary.main()


if __name__ == "__main__":
    raise SystemExit(main())
