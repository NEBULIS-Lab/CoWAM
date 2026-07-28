#!/usr/bin/env python3
"""Run E12 coordination interventions through the frozen E11 evaluator."""

from __future__ import annotations

import os

from cowam import controlled_opportunity, xwam_branching, xwam_runtime
from cowam.coordination_validity import build_coordination_validity_pool


def _install_e12_overrides() -> None:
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
        source_natural_index=0,
        release_step=0,
        release_target=1.0,
        release_arms=("left", "right"),
        future_transform="keep_source_natural_future",
    ):
        del future_transform
        return build_coordination_validity_pool(
            observation,
            natural_pool,
            stress_family=family,
            source_natural_index=source_natural_index,
            delay_steps=int(os.environ.get("COWAM_COORDINATION_DELAY_STEPS", "6")),
            release_step=release_step,
            release_target=release_target,
            release_arms=tuple(release_arms),
            convergence_steps=int(
                os.environ.get("COWAM_COORDINATION_CONVERGENCE_STEPS", "8")
            ),
            final_separation_fraction=float(
                os.environ.get(
                    "COWAM_COORDINATION_FINAL_SEPARATION_FRACTION", "0.05"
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

    def cached_health(self):
        return {
            "schema_version": "0.1.0",
            "ok": True,
            "state": "ready",
            "mode": "e12_read_only_cache",
        }

    def forbid_generation(self, observation, *, seeds, cfg=0.0):
        del observation, seeds, cfg
        raise RuntimeError(
            "E12 is cache-only; missing natural X-WAM entries must not be generated"
        )

    controlled_opportunity.build_controlled_cross_modal_opportunity_pool = build_pool
    xwam_branching.XWAMProposalProvider.__init__ = provider_init
    xwam_runtime.XWAMRPCClient.health = cached_health
    xwam_runtime.XWAMRPCClient.generate = forbid_generation


def main() -> int:
    _install_e12_overrides()
    from scripts.experiments.run_oc_cowam_stratified_boundary import main as e11_main

    return e11_main()


if __name__ == "__main__":
    raise SystemExit(main())
