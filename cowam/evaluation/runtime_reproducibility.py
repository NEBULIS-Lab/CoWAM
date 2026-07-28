"""Validation helpers for evidence-consolidation runtime reproducibility."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def audit_a13_online_offline(report: Mapping[str, Any]) -> dict[str, Any]:
    """Audit exact probabilities and selector identity for both sources."""
    sources = report.get("sources", {})
    rows = [
        row
        for source in ("structured", "xwam")
        for row in sources.get(source, {}).get("rows", ())
    ]
    selector_checks = [
        bool(row.get("selector_parity", {}).get("ok")) for row in rows
    ]
    maximum_event_error = max(
        (float(row.get("maximum_absolute_error", float("inf"))) for row in rows),
        default=float("inf"),
    )
    maximum_auxiliary_error = max(
        (
            float(row.get("maximum_auxiliary_absolute_error", float("inf")))
            for row in rows
        ),
        default=float("inf"),
    )
    tolerance = float(report.get("atol", 0.0))
    checks = {
        "report_ok": report.get("ok") is True,
        "both_sources": set(sources) == {"structured", "xwam"},
        "all_model_seeds": report.get("all_model_seeds_checked") is True,
        "expected_96_rows": len(rows) == 96,
        "exact_event_probabilities": maximum_event_error == 0.0,
        "auxiliary_within_tolerance": maximum_auxiliary_error <= tolerance,
        "selector_identity": bool(selector_checks) and all(selector_checks),
    }
    return {
        "row_count": len(rows),
        "maximum_event_absolute_error": maximum_event_error,
        "maximum_auxiliary_absolute_error": maximum_auxiliary_error,
        "tolerance": tolerance,
        "checks": checks,
        "ok": all(checks.values()),
    }

def audit_a19_exact_arrays(report: Mapping[str, Any]) -> dict[str, Any]:
    """Audit the frozen full-single-GPU X-WAM exact-array replay."""
    arrays = report.get("array_parity", {})
    runtime_checks = report.get("runtime_checks", {})
    checks = {
        "report_ok": report.get("ok") is True,
        "exact_output_parity": report.get("exact_output_parity") is True,
        "seven_arrays": len(arrays) == 7,
        "all_arrays_exact": len(arrays) == 7
        and all(row.get("exact") is True for row in arrays.values()),
        "all_runtime_checks": bool(runtime_checks)
        and all(bool(value) for value in runtime_checks.values()),
        "heldout_not_consumed": report.get("heldout_accessed") is False,
    }
    return {
        "array_count": len(arrays),
        "array_names": sorted(arrays),
        "runtime_check_count": len(runtime_checks),
        "checks": checks,
        "ok": all(checks.values()),
    }


def audit_current_xwam_cold_start(
    status: Mapping[str, Any],
    *,
    expected_request_count: int,
) -> dict[str, Any]:
    """Audit the current cold-start service used by confirmatory collection."""
    reservation = status.get("startup_reservation", {})
    checks = {
        "ready": status.get("state") == "ready",
        "requests_match_groups": int(status.get("request_count", -1))
        == expected_request_count,
        "full_single_gpu": status.get("split_device_runtime") is False,
        "text_and_main_same_device": status.get("text_encoder_device")
        == status.get("device"),
        "reservation_enabled": reservation.get("enabled") is True,
        "reservation_30000_mib": int(reservation.get("requested_mib", -1))
        == 30000,
        "reservation_released_before_model": reservation.get(
            "released_before_model_to"
        )
        is True,
        "no_active_reservation_chunks": int(
            reservation.get("active_chunk_count_after_release", -1)
        )
        == 0,
    }
    return {
        "request_count": int(status.get("request_count", -1)),
        "expected_request_count": expected_request_count,
        "device": status.get("device"),
        "text_encoder_device": status.get("text_encoder_device"),
        "checks": checks,
        "ok": all(checks.values()),
    }
