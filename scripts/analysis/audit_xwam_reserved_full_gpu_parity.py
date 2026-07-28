#!/usr/bin/env python3
"""Audit exact X-WAM parity and the dynamic startup-reservation contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.analysis.audit_xwam_full_gpu_parity import audit_full_gpu_parity
from scripts.analysis.audit_xwam_split_device_parity import _artifact, _load_json


def audit_reserved_full_gpu_parity(
    *,
    reference_arrays_path: Path,
    reference_smoke_path: Path,
    candidate_arrays_path: Path,
    candidate_smoke_path: Path,
    server_status_path: Path,
    runtime_mapping_path: Path,
    expected_reservation_mib: int,
) -> dict[str, Any]:
    base = audit_full_gpu_parity(
        reference_arrays_path=reference_arrays_path,
        reference_smoke_path=reference_smoke_path,
        candidate_arrays_path=candidate_arrays_path,
        candidate_smoke_path=candidate_smoke_path,
        server_status_path=server_status_path,
    )
    server_status_path = server_status_path.expanduser().resolve()
    runtime_mapping_path = runtime_mapping_path.expanduser().resolve()
    status = _load_json(server_status_path)
    mapping = _load_json(runtime_mapping_path)
    reservation = status.get("startup_reservation", {})
    expected_bytes = expected_reservation_mib * 1024 * 1024
    server_gpu = mapping.get("server_physical_gpu")
    client_gpu = mapping.get("parity_client_physical_gpu")

    reservation_checks = {
        "startup_reservation_enabled": reservation.get("enabled") is True,
        "reservation_size_exact": reservation.get("requested_mib")
        == expected_reservation_mib,
        "reservation_allocation_exact": reservation.get("allocated_bytes")
        == expected_bytes,
        "reservation_release_exact": reservation.get("released_bytes")
        == expected_bytes,
        "released_before_model_to": reservation.get("released_before_model_to")
        is True,
        "no_reservation_chunks_after_release": reservation.get(
            "active_chunk_count_after_release"
        )
        == 0,
    }
    mapping_checks = {
        "positive_resource_attempt": int(mapping.get("resource_attempt", 0)) > 0,
        "server_gpu_in_declared_pool": isinstance(server_gpu, int)
        and 0 <= server_gpu <= 7,
        "one_visible_physical_gpu": mapping.get("cuda_visible_devices")
        == [server_gpu],
        "client_excludes_server": isinstance(client_gpu, int)
        and client_gpu != server_gpu,
        "launch_memory_gate_met": int(mapping.get("observed_free_mib", 0))
        >= int(mapping.get("minimum_launch_free_mib", expected_reservation_mib)),
        "reservation_mapping_exact": mapping.get("startup_reservation_mib")
        == expected_reservation_mib,
        "no_outcome_used_for_mapping": mapping.get(
            "candidate_or_label_outcomes_used"
        )
        is False
        and mapping.get("heldout_or_downstream_outcomes_used") is False,
    }
    runtime_checks = {
        **base["runtime_checks"],
        **reservation_checks,
        **mapping_checks,
    }
    passed = bool(
        base["exact_output_parity"]
        and all(base["smoke_identity_checks"].values())
        and all(runtime_checks.values())
    )
    return {
        **base,
        "experiment_id": (
            "Learned-CoWAM-v0.3.1-XWAM-dynamic-reserved-full-GPU-parity"
        ),
        "candidate": {
            **base["candidate"],
            "runtime_mapping": _artifact(runtime_mapping_path),
        },
        "runtime_checks": runtime_checks,
        "heldout_full_runtime_allowed": passed,
        "ok": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-arrays", type=Path, required=True)
    parser.add_argument("--reference-smoke", type=Path, required=True)
    parser.add_argument("--candidate-arrays", type=Path, required=True)
    parser.add_argument("--candidate-smoke", type=Path, required=True)
    parser.add_argument("--server-status", type=Path, required=True)
    parser.add_argument("--runtime-mapping", type=Path, required=True)
    parser.add_argument("--expected-reservation-mib", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = args.report.expanduser().resolve()
    if report.exists():
        raise FileExistsError(
            f"Refusing to overwrite reserved full-GPU parity report: {report}"
        )
    payload = audit_reserved_full_gpu_parity(
        reference_arrays_path=args.reference_arrays,
        reference_smoke_path=args.reference_smoke,
        candidate_arrays_path=args.candidate_arrays,
        candidate_smoke_path=args.candidate_smoke,
        server_status_path=args.server_status,
        runtime_mapping_path=args.runtime_mapping,
        expected_reservation_mib=args.expected_reservation_mib,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
