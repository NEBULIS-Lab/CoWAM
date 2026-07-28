#!/usr/bin/env python3
"""Run E13 state-conditioned coordination interventions through the E11 evaluator."""

from __future__ import annotations

import os

from cowam import controlled_opportunity, xwam_branching
from cowam.coordination import v031
from cowam.coordination.e13 import E13OracleCoordinationLabeler
from cowam.coordination_validity_e13 import (
    build_e13_coordination_validity_pool,
)


def _install_e13_overrides() -> None:
    family = os.environ.get("COWAM_COORDINATION_STRESS_FAMILY", "").strip()
    cache_namespace = os.environ.get(
        "COWAM_COORDINATION_CACHE_NAMESPACE", ""
    ).strip()
    if not family:
        raise RuntimeError("COWAM_COORDINATION_STRESS_FAMILY is required")
    if not cache_namespace:
        raise RuntimeError("COWAM_COORDINATION_CACHE_NAMESPACE is required")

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
        return build_e13_coordination_validity_pool(
            observation,
            natural_pool,
            task_name=task_name,
            initial_object_states=initial_object_states,
            initial_agent_states=initial_agent_states,
            stress_family=family,
            source_natural_index=source_natural_index,
            release_step=release_step,
            release_target=release_target,
            release_arms=tuple(release_arms),
            future_transform=future_transform,
            asymmetric_lift_steps=int(
                os.environ.get("COWAM_E13_ASYMMETRIC_LIFT_STEPS", "10")
            ),
            asymmetric_lift_per_step=float(
                os.environ.get("COWAM_E13_ASYMMETRIC_LIFT_PER_STEP", "0.012")
            ),
            release_lift_steps=int(
                os.environ.get("COWAM_E13_RELEASE_LIFT_STEPS", "5")
            ),
            release_lift_per_step=float(
                os.environ.get("COWAM_E13_RELEASE_LIFT_PER_STEP", "0.01")
            ),
            convergence_steps=int(
                os.environ.get("COWAM_E13_CONVERGENCE_STEPS", "8")
            ),
            final_separation_fraction=float(
                os.environ.get(
                    "COWAM_E13_FINAL_SEPARATION_FRACTION", "0.05"
                )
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
    _install_e13_overrides()
    from scripts.experiments.run_oc_cowam_stratified_boundary import main as e11_main

    return e11_main()


if __name__ == "__main__":
    raise SystemExit(main())
