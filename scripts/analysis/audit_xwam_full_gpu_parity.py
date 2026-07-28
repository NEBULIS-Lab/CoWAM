#!/usr/bin/env python3
"""Audit exact X-WAM output parity for the full-single-GPU runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.analysis.audit_xwam_split_device_parity import (
    PARITY_ARRAYS,
    _array_row,
    _artifact,
    _load_json,
)


def audit_full_gpu_parity(
    *,
    reference_arrays_path: Path,
    reference_smoke_path: Path,
    candidate_arrays_path: Path,
    candidate_smoke_path: Path,
    server_status_path: Path,
) -> dict[str, Any]:
    reference_arrays_path = reference_arrays_path.expanduser().resolve()
    reference_smoke_path = reference_smoke_path.expanduser().resolve()
    candidate_arrays_path = candidate_arrays_path.expanduser().resolve()
    candidate_smoke_path = candidate_smoke_path.expanduser().resolve()
    server_status_path = server_status_path.expanduser().resolve()

    reference_smoke = _load_json(reference_smoke_path)
    candidate_smoke = _load_json(candidate_smoke_path)
    status = _load_json(server_status_path)
    with (
        np.load(reference_arrays_path, allow_pickle=False) as reference,
        np.load(candidate_arrays_path, allow_pickle=False) as candidate,
    ):
        missing_reference = sorted(set(PARITY_ARRAYS) - set(reference.files))
        missing_candidate = sorted(set(PARITY_ARRAYS) - set(candidate.files))
        if missing_reference or missing_candidate:
            raise ValueError(
                "Missing parity arrays: "
                f"reference={missing_reference} candidate={missing_candidate}"
            )
        rows = {
            name: _array_row(reference[name], candidate[name])
            for name in PARITY_ARRAYS
        }

    memory_rows = status.get("cuda_memory_by_visible_device", [])
    smoke_identity = {
        "schema_version": candidate_smoke.get("schema_version")
        == reference_smoke.get("schema_version"),
        "experiment_id": candidate_smoke.get("experiment_id")
        == reference_smoke.get("experiment_id"),
        "protocol_sha256": candidate_smoke.get("protocol_sha256")
        == reference_smoke.get("protocol_sha256"),
        "task": candidate_smoke.get("task") == reference_smoke.get("task"),
        "seed": candidate_smoke.get("seed") == reference_smoke.get("seed"),
        "generation_seeds": candidate_smoke.get("generation_seeds")
        == reference_smoke.get("generation_seeds"),
        "candidate_smoke_ok": candidate_smoke.get("ok") is True,
    }
    runtime_checks = {
        "server_ready_after_validation": status.get("state") == "ready",
        "exactly_one_successful_generation_request": status.get("request_count") == 1,
        "full_single_gpu_runtime": status.get("split_device_runtime") is False,
        "main_device_exact": status.get("device") == "cuda:0",
        "text_device_same": status.get("text_encoder_device") == "cuda:0",
        "one_visible_cuda_device": len(memory_rows) == 1,
        "device_resident": len(memory_rows) == 1
        and int(memory_rows[0].get("allocated", 0)) > 0,
        "server_status_healthy": "error" not in status,
    }
    exact_output_parity = all(row["exact"] for row in rows.values())
    passed = bool(
        exact_output_parity
        and all(smoke_identity.values())
        and all(runtime_checks.values())
    )
    return {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-v0.3.1-XWAM-full-GPU-parity",
        "reference": {
            "arrays": _artifact(reference_arrays_path),
            "smoke": _artifact(reference_smoke_path),
        },
        "candidate": {
            "arrays": _artifact(candidate_arrays_path),
            "smoke": _artifact(candidate_smoke_path),
            "server_status": _artifact(server_status_path),
        },
        "array_parity": rows,
        "smoke_identity_checks": smoke_identity,
        "runtime_checks": runtime_checks,
        "exact_output_parity": exact_output_parity,
        "heldout_full_runtime_allowed": passed,
        "candidate_or_label_outcomes_used": False,
        "heldout_accessed": False,
        "ok": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-arrays", type=Path, required=True)
    parser.add_argument("--reference-smoke", type=Path, required=True)
    parser.add_argument("--candidate-arrays", type=Path, required=True)
    parser.add_argument("--candidate-smoke", type=Path, required=True)
    parser.add_argument("--server-status", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = args.report.expanduser().resolve()
    if report.exists():
        raise FileExistsError(f"Refusing to overwrite full-GPU parity report: {report}")
    payload = audit_full_gpu_parity(
        reference_arrays_path=args.reference_arrays,
        reference_smoke_path=args.reference_smoke,
        candidate_arrays_path=args.candidate_arrays,
        candidate_smoke_path=args.candidate_smoke,
        server_status_path=args.server_status,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
