from __future__ import annotations

from cowam.evaluation.runtime_reproducibility import (
    audit_a13_online_offline,
    audit_a19_exact_arrays,
    audit_current_xwam_cold_start,
)


def test_runtime_reproducibility_audits_exact_evidence() -> None:
    parity_row = {
        "maximum_absolute_error": 0.0,
        "maximum_auxiliary_absolute_error": 1e-8,
        "selector_parity": {"ok": True},
    }
    a13 = {
        "ok": True,
        "atol": 1e-5,
        "all_model_seeds_checked": True,
        "sources": {
            "structured": {"rows": [parity_row] * 48},
            "xwam": {"rows": [parity_row] * 48},
        },
    }
    a19 = {
        "ok": True,
        "exact_output_parity": True,
        "array_parity": {
            name: {"exact": True}
            for name in (
                "candidate_ids",
                "generation_seeds",
                "relative_actions",
                "absolute_ee_actions",
                "predicted_proprios",
                "rgb_futures",
                "depth_futures",
            )
        },
        "runtime_checks": {"full_single_gpu_runtime": True},
        "heldout_accessed": False,
    }
    cold_start = {
        "state": "ready",
        "request_count": 28,
        "device": "cuda:0",
        "text_encoder_device": "cuda:0",
        "split_device_runtime": False,
        "startup_reservation": {
            "enabled": True,
            "requested_mib": 30000,
            "released_before_model_to": True,
            "active_chunk_count_after_release": 0,
        },
    }

    assert audit_a13_online_offline(a13)["ok"] is True
    assert audit_a19_exact_arrays(a19)["ok"] is True
    assert audit_current_xwam_cold_start(
        cold_start, expected_request_count=28
    )["ok"] is True
