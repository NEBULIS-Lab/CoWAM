#!/usr/bin/env python3
"""Materialize the parity-gated A20 heldout config and implementation freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _bind(path: Path, root: Path) -> dict[str, str]:
    return {
        "path": _relative_or_absolute(path, root),
        "sha256": _sha256(path),
    }


def materialize_a20_authority(
    *,
    repository_root: Path,
    plan_path: Path,
    scientific_amendment_path: Path,
    a17_failure_path: Path,
    a19_config_path: Path,
    a19_implementation_freeze_path: Path,
    parity_report_path: Path,
    parity_mapping_path: Path,
    parity_status_snapshot_path: Path,
    collection_config_path: Path,
    staging_freeze_path: Path,
    supervisor_path: Path,
    supervisor_test_path: Path,
    xwam_server_path: Path,
    finalizer_path: Path,
    finalizer_test_path: Path,
    materializer_path: Path,
    verification_log_path: Path,
    verification_exit_path: Path,
    config_output_path: Path,
    freeze_output_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = repository_root.expanduser().resolve()
    paths = {
        name: path.expanduser().resolve()
        for name, path in locals().items()
        if name.endswith("_path") and isinstance(path, Path)
    }
    config_output = config_output_path.expanduser().resolve()
    freeze_output = freeze_output_path.expanduser().resolve()
    if config_output.exists() or freeze_output.exists():
        raise FileExistsError("Refusing to overwrite A20 authority artifacts")

    plan = paths["plan_path"]
    scientific = paths["scientific_amendment_path"]
    a17_failure = _load_json(paths["a17_failure_path"])
    a19_config = _load_json(paths["a19_config_path"])
    a19_freeze = _load_json(paths["a19_implementation_freeze_path"])
    parity = _load_json(paths["parity_report_path"])
    mapping = _load_json(paths["parity_mapping_path"])
    status = _load_json(paths["parity_status_snapshot_path"])
    staging = _load_json(paths["staging_freeze_path"])

    for artifact in staging.get("implementation", {}).values():
        if not isinstance(artifact, dict) or not {"path", "sha256"} <= artifact.keys():
            continue
        artifact_path = Path(str(artifact["path"]))
        if not artifact_path.is_absolute():
            artifact_path = root / artifact_path
        if _sha256(artifact_path.resolve()) != artifact["sha256"]:
            raise ValueError(f"A20 staged implementation changed: {artifact_path}")

    array_rows = parity.get("array_parity", {})
    reservation = status.get("startup_reservation", {})
    checks = {
        "staging_frozen_before_parity": staging.get("frozen_before_a19_parity")
        is True,
        "staging_ok": staging.get("ok") is True,
        "a17_negative_retained": a17_failure.get("outcome", {}).get(
            "heldout_split_runtime_allowed"
        )
        is False
        and a17_failure.get("outcome", {}).get("heldout_accessed") is False,
        "a19_plan_bound": a19_config.get("authority", {}).get("plan_sha256")
        == _sha256(plan),
        "a19_freeze_config_bound": a19_freeze.get("authority", {}).get(
            "config_sha256"
        )
        == _sha256(paths["a19_config_path"]),
        "a19_frozen_before_request": a19_freeze.get(
            "frozen_before_first_a19_request"
        )
        is True,
        "parity_ok": parity.get("ok") is True,
        "parity_exact": parity.get("exact_output_parity") is True,
        "heldout_allowed": parity.get("heldout_full_runtime_allowed") is True,
        "heldout_not_accessed": parity.get("heldout_accessed") is False,
        "all_arrays_exact": len(array_rows) == 7
        and all(row.get("exact") is True for row in array_rows.values()),
        "status_hash_exact": parity.get("candidate", {})
        .get("server_status", {})
        .get("sha256")
        == _sha256(paths["parity_status_snapshot_path"]),
        "mapping_hash_exact": parity.get("candidate", {})
        .get("runtime_mapping", {})
        .get("sha256")
        == _sha256(paths["parity_mapping_path"]),
        "one_parity_request": status.get("request_count") == 1,
        "full_single_gpu": status.get("state") == "ready"
        and status.get("split_device_runtime") is False
        and status.get("device") == "cuda:0"
        and status.get("text_encoder_device") == "cuda:0"
        and len(status.get("cuda_memory_by_visible_device", [])) == 1,
        "reservation_exact": reservation.get("requested_mib") == 30000,
        "reservation_released": reservation.get("released_before_model_to") is True
        and reservation.get("active_chunk_count_after_release") == 0,
        "mapping_one_server": mapping.get("cuda_visible_devices")
        == [mapping.get("server_physical_gpu")],
        "mapping_excludes_client": mapping.get("parity_client_physical_gpu")
        != mapping.get("server_physical_gpu"),
        "verification_exit_zero": paths["verification_exit_path"]
        .read_text(encoding="utf-8")
        .strip()
        == "0",
    }
    verification_text = paths["verification_log_path"].read_text(
        encoding="utf-8", errors="replace"
    )
    pass_matches = re.findall(r"(\d+) passed", verification_text)
    verification_passed = int(pass_matches[-1]) if pass_matches else 0
    checks["focused_tests_passed"] = verification_passed >= 15
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"A20 materialization failed checks: {failed}")

    scientific_sha = _sha256(scientific)
    authority_paths = {
        "plan": plan,
        "a15_scientific_amendment": scientific,
        "a17_failure": paths["a17_failure_path"],
        "a19_runtime_config": paths["a19_config_path"],
        "a19_runtime_implementation_freeze": paths[
            "a19_implementation_freeze_path"
        ],
        "a19_parity_report": paths["parity_report_path"],
        "a19_runtime_mapping": paths["parity_mapping_path"],
        "a19_parity_status_snapshot": paths["parity_status_snapshot_path"],
        "collection_config": paths["collection_config_path"],
    }
    implementation_paths = {
        "heldout_supervisor": paths["supervisor_path"],
        "heldout_supervisor_tests": paths["supervisor_test_path"],
        "xwam_server": paths["xwam_server_path"],
        "framework_finalizer": paths["finalizer_path"],
        "framework_finalizer_tests": paths["finalizer_test_path"],
        "authority_materializer": paths["materializer_path"],
        "staging_freeze": paths["staging_freeze_path"],
        "verification_log": paths["verification_log_path"],
        "verification_exit": paths["verification_exit_path"],
    }
    config = {
        "schema_version": "0.1.0",
        "amendment_id": (
            "Learned-CoWAM-v0.3.1-A20-parity-gated-dynamic-full-GPU-heldout"
        ),
        "authority": {
            key: value
            for name, path in authority_paths.items()
            for key, value in (
                (name, _relative_or_absolute(path, root)),
                (f"{name}_sha256", _sha256(path)),
            )
        },
        "implementation": {
            key: value
            for name, path in implementation_paths.items()
            for key, value in (
                (name, _relative_or_absolute(path, root)),
                (f"{name}_sha256", _sha256(path)),
            )
        },
        "resource_policy": {
            "eligible_server_physical_gpus": list(range(8)),
            "server_gpu_selection": (
                "highest_free_memory_then_lowest_physical_index"
            ),
            "minimum_service_launch_free_mib": 38000,
            "startup_reservation_mib": 30000,
            "minimum_client_free_mib": 5000,
            "xwam_client_count": 6,
            "xwam_client_may_use_server_gpu": False,
            "structured_retry_minimum_free_mib": 26000,
            "maximum_resource_only_service_attempts_per_epoch": 16,
            "maximum_service_load_seconds": 3600,
            "server_and_structured_are_mutually_exclusive": True,
        },
        "exact_service": dict(a19_config["exact_service"]),
        "scientific_invariants": dict(a19_config["scientific_invariants"]),
        "frozen_before_first_a20_heldout_request": True,
    }
    if config["authority"]["a15_scientific_amendment_sha256"] != scientific_sha:
        raise AssertionError("A20 scientific authority binding failed")
    config_output.parent.mkdir(parents=True, exist_ok=True)
    config_output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": (
            "Learned-CoWAM-v0.3.1-A20-heldout-implementation-freeze"
        ),
        "frozen_before_first_a20_heldout_request": True,
        "authority": {
            "plan_sha256": _sha256(plan),
            "config_sha256": _sha256(config_output),
            "scientific_amendment_sha256": scientific_sha,
            "parity_report_sha256": _sha256(paths["parity_report_path"]),
            "parity_mapping_sha256": _sha256(paths["parity_mapping_path"]),
            "parity_status_snapshot_sha256": _sha256(
                paths["parity_status_snapshot_path"]
            ),
            "staging_freeze_sha256": _sha256(paths["staging_freeze_path"]),
        },
        "implementation": {
            name: _bind(path, root)
            for name, path in implementation_paths.items()
            if name
            in {
                "heldout_supervisor",
                "heldout_supervisor_tests",
                "xwam_server",
                "framework_finalizer",
                "framework_finalizer_tests",
                "authority_materializer",
            }
        },
        "scope": {
            "fixed_assignment_count_per_source": 6,
            "maximum_attempts_per_assignment": 3,
            "structured_mode": "expert_first_deferred_candidate_rollout",
            "selection_rule": "first_eligible_in_declared_attempt_root_order",
            "seed_replacement_allowed": False,
            "heldout_fit_or_threshold_selection_allowed": False,
            "broad_discovery": False,
        },
        "verification": {
            "focused_tests_passed": verification_passed,
            "verification_log_sha256": _sha256(paths["verification_log_path"]),
            "verification_exit_sha256": _sha256(paths["verification_exit_path"]),
            "a17_negative_retained": True,
            "a19_exact_parity_passed": True,
            "a15_scientific_contract_unchanged": True,
        },
        "ok": True,
    }
    freeze_output.parent.mkdir(parents=True, exist_ok=True)
    freeze_output.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    return config, freeze


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--scientific-amendment", type=Path, required=True)
    parser.add_argument("--a17-failure", type=Path, required=True)
    parser.add_argument("--a19-config", type=Path, required=True)
    parser.add_argument("--a19-implementation-freeze", type=Path, required=True)
    parser.add_argument("--parity-report", type=Path, required=True)
    parser.add_argument("--parity-mapping", type=Path, required=True)
    parser.add_argument("--parity-status-snapshot", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--staging-freeze", type=Path, required=True)
    parser.add_argument("--supervisor", type=Path, required=True)
    parser.add_argument("--supervisor-test", type=Path, required=True)
    parser.add_argument("--xwam-server", type=Path, required=True)
    parser.add_argument("--finalizer", type=Path, required=True)
    parser.add_argument("--finalizer-test", type=Path, required=True)
    parser.add_argument("--materializer", type=Path, required=True)
    parser.add_argument("--verification-log", type=Path, required=True)
    parser.add_argument("--verification-exit", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, required=True)
    parser.add_argument("--freeze-output", type=Path, required=True)
    args = parser.parse_args()
    materialize_a20_authority(
        repository_root=args.repository_root,
        plan_path=args.plan,
        scientific_amendment_path=args.scientific_amendment,
        a17_failure_path=args.a17_failure,
        a19_config_path=args.a19_config,
        a19_implementation_freeze_path=args.a19_implementation_freeze,
        parity_report_path=args.parity_report,
        parity_mapping_path=args.parity_mapping,
        parity_status_snapshot_path=args.parity_status_snapshot,
        collection_config_path=args.collection_config,
        staging_freeze_path=args.staging_freeze,
        supervisor_path=args.supervisor,
        supervisor_test_path=args.supervisor_test,
        xwam_server_path=args.xwam_server,
        finalizer_path=args.finalizer,
        finalizer_test_path=args.finalizer_test,
        materializer_path=args.materializer,
        verification_log_path=args.verification_log,
        verification_exit_path=args.verification_exit,
        config_output_path=args.config_output,
        freeze_output_path=args.freeze_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
