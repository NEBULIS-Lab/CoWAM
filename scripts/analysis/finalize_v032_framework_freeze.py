#!/usr/bin/env python3
"""Audit and freeze the Learned-CoWAM v0.3.2-RC pre-scale framework."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FREEZE_SCHEMA_VERSION = "0.3.2"
MINIMUM_FULL_REGRESSION_TESTS = 300
REQUIRED_DEPENDENCIES = {
    "calibration_freeze_manifest",
    "collection_config",
    "fastwam_checkpoint",
    "fastwam_dataset_stats",
    "media_curation_config",
    "selector_config",
    "visual_encoder_manifest",
    "wan22_manifest",
    "xwam_sft_manifest",
}
REQUIRED_MEDIA_FILES = {
    "60_paper_main_process_3x3.png",
    "70_paper_main_comparison_8x2.png",
    "80_paper_appendix_comparison_8x3.png",
    "98_PACKAGE_MANIFEST.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _load_json(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _require(checks: Mapping[str, bool], scope: str) -> None:
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"{scope} failed checks: {failed}")


def _validate_media_package(
    manifest_path: Path,
    checksums_path: Path,
    *,
    protocol_sha256: str,
    preflight_aggregate_sha256: str,
) -> dict[str, Any]:
    manifest_path = manifest_path.expanduser().resolve()
    checksums_path = checksums_path.expanduser().resolve()
    package_dir = manifest_path.parent
    if checksums_path.parent != package_dir:
        raise ValueError("Media manifest and checksums must share one flat directory")
    if any(path.is_dir() for path in package_dir.iterdir()):
        raise ValueError("Media review package contains a nested directory")

    manifest = _load_json(manifest_path)
    checksum_rows: dict[str, str] = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid media checksum row: {line!r}")
        if not name or Path(name).name != name or name in checksum_rows:
            raise ValueError(f"Invalid media checksum filename: {name!r}")
        checksum_rows[name] = digest

    files = {path.name: path for path in package_dir.iterdir() if path.is_file()}
    expected_checksum_names = set(files) - {checksums_path.name}
    checksum_integrity = set(checksum_rows) == expected_checksum_names and all(
        _sha256(files[name]) == digest for name, digest in checksum_rows.items()
    )
    mp4_count = sum(name.endswith(".mp4") for name in files)
    png_count = sum(name.endswith(".png") for name in files)
    checks = {
        "manifest_ok": manifest.get("ok") is True,
        "flat_package_declared": manifest.get("flat_package") is True,
        "protocol_digest_exact": manifest.get("protocol", {}).get("sha256") == protocol_sha256,
        "preflight_digest_exact": manifest.get("preflight_aggregate", {}).get("sha256")
        == preflight_aggregate_sha256,
        "all_video_audits_pass": bool(manifest.get("video_audits"))
        and all(row.get("qa", {}).get("passed") is True for row in manifest["video_audits"]),
        "checksum_integrity": checksum_integrity,
        "required_paper_grids_present": set(files) >= REQUIRED_MEDIA_FILES,
        "all_required_review_videos_present": mp4_count >= 30,
        "review_screenshots_present": png_count >= 3,
    }
    _require(checks, "media package")
    return {
        "directory": str(package_dir),
        "manifest": _artifact(manifest_path),
        "checksums": _artifact(checksums_path),
        "file_count": len(files),
        "mp4_count": mp4_count,
        "png_count": png_count,
        "checks": checks,
    }


def _comparison_rows(preflight: Mapping[str, Any]) -> dict[str, Any]:
    rows = {}
    for proposer, key in preflight["primary_comparison_keys"].items():
        comparison = preflight["paired_comparisons"][key]
        progress = comparison.get("progress_difference_interval")
        rows[str(proposer)] = {
            "baseline": comparison["baseline"],
            "method": comparison["method"],
            "success_risk_difference": comparison["pairs"]["risk_difference"],
            "progress_difference": None if progress is None else progress["estimate"],
            "episode_harm_rate": comparison["episode_harm_rate"],
            "descriptive_advantage": comparison["descriptive_advantage"],
            "significant_advantage": comparison["significant_advantage"],
        }
    return rows


def _render_summary(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Learned-CoWAM v0.3.2-RC Framework Freeze",
        "",
        f"- Freeze status: **{payload['freeze_status']}**",
        "- Fixed task-OOD evidence gate: **pass**",
        "- Eight-task / 96-branch preflight: **pass**",
        "- Broad discovery executed: **false**",
        "- Sealed evaluation remains locked: **true**",
        "",
        "## Preflight comparisons",
        "",
        "| Proposer | Baseline | Method | Success RD | Progress diff. | Harm | Clear advantage |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for proposer, row in payload["scientific_status"]["preflight_primary"].items():
        progress = row["progress_difference"]
        progress_text = "n/a" if progress is None else f"{float(progress):.4f}"
        lines.append(
            f"| {proposer} | `{row['baseline']}` | `{row['method']}` | "
            f"{float(row['success_risk_difference']):.4f} | {progress_text} | "
            f"{float(row['episode_harm_rate']):.4f} | {row['descriptive_advantage']} |"
        )
    lines.extend(
        (
            "",
            "> This freeze authorizes the preregistered broad discovery run. The "
            "eight-episode preflight is descriptive and is not a sealed statistical "
            "significance claim.",
            "",
        )
    )
    return "\n".join(lines)


def finalize_v032_framework_freeze(
    *,
    protocol_path: Path,
    parent_protocol_path: Path,
    authority_plan_path: Path,
    runtime_authority_plan_path: Path,
    future_consensus_freeze_path: Path,
    protocol_amendment_audit_path: Path,
    amendment_path: Path,
    implementation_freeze_path: Path,
    a17_failure_path: Path,
    runtime_config_path: Path,
    runtime_implementation_freeze_path: Path,
    runtime_parity_path: Path,
    runtime_parity_status_path: Path,
    heldout_resource_config_path: Path,
    heldout_implementation_freeze_path: Path,
    development_audit_path: Path,
    heldout_execution_path: Path,
    heldout_pipeline_path: Path,
    heldout_aggregate_path: Path,
    preflight_finalization_path: Path,
    preflight_aggregate_path: Path,
    media_manifest_path: Path,
    media_checksums_path: Path,
    run_artifact_audit_path: Path,
    regression_log_path: Path,
    regression_exit_path: Path,
    matrix_manifest_path: Path,
    scp_commands_path: Path,
    dependencies: Mapping[str, Path],
    output_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    """Validate every pre-scale gate and write immutable freeze records."""
    output_path = output_path.expanduser().resolve()
    summary_path = summary_path.expanduser().resolve()
    if output_path.exists() or summary_path.exists():
        raise FileExistsError("Refusing to overwrite an existing framework freeze")
    if set(dependencies) != REQUIRED_DEPENDENCIES:
        raise ValueError(
            "Dependency names differ from the frozen contract: "
            f"expected={sorted(REQUIRED_DEPENDENCIES)} observed={sorted(dependencies)}"
        )

    artifacts = {
        "protocol": _artifact(protocol_path),
        "parent_protocol": _artifact(parent_protocol_path),
        "authority_plan": _artifact(authority_plan_path),
        "runtime_authority_plan": _artifact(runtime_authority_plan_path),
        "future_consensus_freeze": _artifact(future_consensus_freeze_path),
        "protocol_amendment_audit": _artifact(protocol_amendment_audit_path),
        "a15_amendment": _artifact(amendment_path),
        "a15_implementation_freeze": _artifact(implementation_freeze_path),
        "a17_split_device_failure": _artifact(a17_failure_path),
        "a19_runtime_config": _artifact(runtime_config_path),
        "a19_runtime_implementation_freeze": _artifact(
            runtime_implementation_freeze_path
        ),
        "a19_runtime_parity": _artifact(runtime_parity_path),
        "a19_runtime_parity_status": _artifact(runtime_parity_status_path),
        "a20_heldout_resource_config": _artifact(heldout_resource_config_path),
        "a20_heldout_implementation_freeze": _artifact(
            heldout_implementation_freeze_path
        ),
        "development_audit": _artifact(development_audit_path),
        "heldout_execution": _artifact(heldout_execution_path),
        "heldout_pipeline": _artifact(heldout_pipeline_path),
        "heldout_aggregate": _artifact(heldout_aggregate_path),
        "preflight_finalization": _artifact(preflight_finalization_path),
        "preflight_aggregate": _artifact(preflight_aggregate_path),
        "run_artifact_audit": _artifact(run_artifact_audit_path),
        "regression_log": _artifact(regression_log_path),
        "regression_exit": _artifact(regression_exit_path),
        "matrix_manifest": _artifact(matrix_manifest_path),
        "scp_commands": _artifact(scp_commands_path),
    }
    dependency_artifacts = {name: _artifact(path) for name, path in sorted(dependencies.items())}
    protocol_digest = artifacts["protocol"]["sha256"]
    parent_protocol_digest = artifacts["parent_protocol"]["sha256"]

    protocol = _load_json(protocol_path)
    future_consensus_freeze = _load_json(future_consensus_freeze_path)
    protocol_amendment_audit = _load_json(protocol_amendment_audit_path)
    amendment = _load_json(amendment_path)
    implementation_freeze = _load_json(implementation_freeze_path)
    a17_failure = _load_json(a17_failure_path)
    runtime_config = _load_json(runtime_config_path)
    runtime_freeze = _load_json(runtime_implementation_freeze_path)
    runtime_parity = _load_json(runtime_parity_path)
    runtime_status = _load_json(runtime_parity_status_path)
    heldout_resource_config = _load_json(heldout_resource_config_path)
    heldout_implementation_freeze = _load_json(
        heldout_implementation_freeze_path
    )
    development = _load_json(development_audit_path)
    heldout_execution = _load_json(heldout_execution_path)
    heldout_pipeline = _load_json(heldout_pipeline_path)
    heldout = _load_json(heldout_aggregate_path)
    preflight_finalization = _load_json(preflight_finalization_path)
    preflight = _load_json(preflight_aggregate_path)
    run_artifacts = _load_json(run_artifact_audit_path)
    matrix = _load_json(matrix_manifest_path)

    authority_checks = {
        "current_plan_bound_by_protocol": protocol.get("authority", {}).get(
            "plan_sha256"
        )
        == artifacts["authority_plan"]["sha256"],
        "parent_protocol_bound": protocol.get("authority", {}).get(
            "parent_protocol_sha256"
        )
        == parent_protocol_digest,
        "future_consensus_freeze_bound": protocol.get("authority", {}).get(
            "future_consensus_freeze_sha256"
        )
        == artifacts["future_consensus_freeze"]["sha256"],
        "future_consensus_engineering_passed": future_consensus_freeze.get(
            "engineering_gate_passed"
        )
        is True,
        "future_consensus_heldout_free": future_consensus_freeze.get(
            "heldout_accessed"
        )
        is False,
        "protocol_amendment_audit_passed": protocol_amendment_audit.get("ok")
        is True,
        "protocol_amendment_parent_exact": protocol_amendment_audit.get(
            "parent_protocol_sha256"
        )
        == parent_protocol_digest,
        "protocol_amendment_current_exact": protocol_amendment_audit.get(
            "amended_protocol_sha256"
        )
        == protocol_digest,
        "a15_plan_lineage_internal": amendment.get("authority", {}).get("plan_sha256")
        == implementation_freeze.get("authority", {}).get("plan_sha256"),
        "a15_frozen_before_retry": amendment.get("frozen_before_attempt_2") is True,
        "implementation_freeze_config_digest_exact": implementation_freeze.get("authority", {}).get(
            "config_sha256"
        )
        == artifacts["a15_amendment"]["sha256"],
        "implementation_frozen_before_retry": implementation_freeze.get("frozen_before_attempt_2")
        is True,
        "implementation_freeze_ok": implementation_freeze.get("ok") is True,
        "development_gate_passed": development.get("development_gate_passed") is True,
        "development_heldout_sealed": development.get("heldout_accessed") is False,
    }
    a17_outcome = a17_failure.get("outcome", {})
    runtime_array_rows = runtime_parity.get("array_parity", {})
    reservation = runtime_status.get("startup_reservation", {})
    runtime_checks = {
        "a17_failure_retained": a17_failure.get("ok") is True
        and a17_outcome.get("failure_retained") is True,
        "a17_exact_parity_failed": a17_outcome.get("exact_output_parity") is False,
        "a17_split_heldout_prohibited": a17_outcome.get(
            "heldout_split_runtime_allowed"
        )
        is False,
        "a17_heldout_not_accessed": a17_outcome.get("heldout_accessed") is False,
        "a19_runtime_plan_bound": runtime_config.get("authority", {}).get(
            "plan_sha256"
        )
        == artifacts["runtime_authority_plan"]["sha256"],
        "a19_freeze_plan_digest_exact": runtime_freeze.get("authority", {}).get(
            "plan_sha256"
        )
        == artifacts["runtime_authority_plan"]["sha256"],
        "a19_freeze_config_digest_exact": runtime_freeze.get("authority", {}).get(
            "config_sha256"
        )
        == artifacts["a19_runtime_config"]["sha256"],
        "a19_frozen_before_request": runtime_freeze.get(
            "frozen_before_first_a19_request"
        )
        is True,
        "a19_freeze_ok": runtime_freeze.get("ok") is True,
        "a19_parity_ok": runtime_parity.get("ok") is True,
        "a19_exact_output_parity": runtime_parity.get("exact_output_parity") is True,
        "a19_full_heldout_allowed": runtime_parity.get(
            "heldout_full_runtime_allowed"
        )
        is True,
        "a19_heldout_not_accessed": runtime_parity.get("heldout_accessed") is False,
        "a19_all_arrays_exact": len(runtime_array_rows) == 7
        and all(row.get("exact") is True for row in runtime_array_rows.values()),
        "a19_status_digest_exact": runtime_parity.get("candidate", {})
        .get("server_status", {})
        .get("sha256")
        == artifacts["a19_runtime_parity_status"]["sha256"],
        "a19_one_parity_request": runtime_status.get("request_count") == 1,
        "a19_full_single_gpu_status": runtime_status.get("state") == "ready"
        and runtime_status.get("split_device_runtime") is False
        and runtime_status.get("device") == "cuda:0"
        and runtime_status.get("text_encoder_device") == "cuda:0"
        and len(runtime_status.get("cuda_memory_by_visible_device", [])) == 1,
        "a19_reservation_exact": reservation.get("requested_mib") == 30000,
        "a19_reservation_released": reservation.get(
            "released_before_model_to"
        )
        is True
        and reservation.get("active_chunk_count_after_release") == 0,
        "a20_runtime_plan_bound": heldout_resource_config.get("authority", {}).get(
            "plan_sha256"
        )
        == artifacts["runtime_authority_plan"]["sha256"],
        "a20_scientific_amendment_bound": heldout_resource_config.get(
            "authority", {}
        ).get("a15_scientific_amendment_sha256")
        == artifacts["a15_amendment"]["sha256"],
        "a20_parity_bound": heldout_resource_config.get("authority", {}).get(
            "a19_parity_report_sha256"
        )
        == artifacts["a19_runtime_parity"]["sha256"],
        "a20_status_bound": heldout_resource_config.get("authority", {}).get(
            "a19_parity_status_snapshot_sha256"
        )
        == artifacts["a19_runtime_parity_status"]["sha256"],
        "a20_freeze_config_bound": heldout_implementation_freeze.get(
            "authority", {}
        ).get("config_sha256")
        == artifacts["a20_heldout_resource_config"]["sha256"],
        "a20_freeze_parity_bound": heldout_implementation_freeze.get(
            "authority", {}
        ).get("parity_report_sha256")
        == artifacts["a19_runtime_parity"]["sha256"],
        "a20_frozen_before_heldout": heldout_implementation_freeze.get(
            "frozen_before_first_a20_heldout_request"
        )
        is True,
        "a20_freeze_ok": heldout_implementation_freeze.get("ok") is True,
    }
    heldout_checks = {
        "bounded_collection_complete": heldout_execution.get("collection_complete") is True,
        "single_evaluation_authorized": heldout_execution.get(
            "scientific_task_ood_evaluation_allowed"
        )
        is True,
        "resource_config_ancestry": heldout_execution.get(
            "resource_amendment", {}
        ).get("sha256")
        == artifacts["a20_heldout_resource_config"]["sha256"],
        "runtime_parity_ancestry": heldout_execution.get("parity_report", {}).get(
            "sha256"
        )
        == artifacts["a19_runtime_parity"]["sha256"],
        "heldout_freeze_ancestry": heldout_execution.get(
            "implementation_freeze", {}
        ).get("sha256")
        == artifacts["a20_heldout_implementation_freeze"]["sha256"],
        "pipeline_passed": heldout_pipeline.get("ok") is True,
        "heldout_not_used_for_fit": heldout_pipeline.get(
            "heldout_used_for_fit_or_threshold_selection"
        )
        is False,
        "task_ood_split_exact": heldout.get("split") == "test"
        and heldout.get("split_protocol") == "task_ood",
        "parent_protocol_digest_exact": heldout.get("protocol_sha256")
        == parent_protocol_digest,
        "branch_amendment_bridge_passed": protocol_amendment_audit.get("ok")
        is True,
        "evidence_gate_passed": heldout.get("evidence_gate", {}).get("passed") is True,
        "aggregate_ok": heldout.get("ok") is True,
    }
    preflight_checks = {
        "finalizer_authorized_freeze": preflight_finalization.get("framework_freeze_allowed")
        is True,
        "smoke_split_exact": preflight.get("split_role") == "smoke",
        "protocol_digest_exact": preflight.get("protocol_sha256_values") == [protocol_digest],
        "eight_reports": preflight.get("report_count") == 8,
        "ninety_six_branch_episodes": preflight.get("branch_episode_count") == 96,
        "framework_acceptance_passed": preflight.get("framework_acceptance", {}).get("passed")
        is True,
        "pre_scale_evidence_passed": preflight.get("pre_scale_evidence_gate", {}).get("passed")
        is True,
    }
    runpack_checks = {
        "eight_formal_runs": run_artifacts.get("run_count") == 8,
        "all_formal_runs_valid": run_artifacts.get("valid_count") == 8
        and run_artifacts.get("invalid_count") == 0,
        "artifact_warnings_zero": run_artifacts.get("warning_count") == 0,
    }
    matrix_checks = {
        "protocol_digest_exact": matrix.get("protocol_sha256") == protocol_digest,
        "matrix_counts_exact": matrix.get("counts")
        == {"screen": 24, "smoke": 8, "discovery": 160, "evaluation": 400},
        "discovery_unexecuted": matrix.get("status_counts", {}).get("discovery", {}).get("pending")
        == 160
        and matrix.get("status_counts", {}).get("discovery", {}).get("complete") == 0,
        "evaluation_locked": matrix.get("evaluation_unlocked") is False
        and matrix.get("status_counts", {}).get("evaluation", {}).get("locked") == 400,
    }
    for scope, checks in (
        ("authority", authority_checks),
        ("runtime", runtime_checks),
        ("heldout", heldout_checks),
        ("preflight", preflight_checks),
        ("runpack", runpack_checks),
        ("matrix", matrix_checks),
    ):
        _require(checks, scope)

    regression_exit = regression_exit_path.read_text(encoding="utf-8").strip()
    regression_log = regression_log_path.read_text(encoding="utf-8", errors="replace")
    pass_matches = re.findall(r"(\d+) passed", regression_log)
    regression_passed = int(pass_matches[-1]) if pass_matches else 0
    regression_checks = {
        "exit_zero": regression_exit == "0",
        "pass_marker_present": bool(pass_matches),
        "minimum_full_suite": regression_passed >= MINIMUM_FULL_REGRESSION_TESTS,
    }
    _require(regression_checks, "regression")

    media = _validate_media_package(
        media_manifest_path,
        media_checksums_path,
        protocol_sha256=protocol_digest,
        preflight_aggregate_sha256=artifacts["preflight_aggregate"]["sha256"],
    )
    scp_text = scp_commands_path.read_text(encoding="utf-8")
    scp_checks = {
        "flat_media_directory_referenced": media["directory"] in scp_text,
        "checksum_file_referenced": "99_SHA256SUMS.txt" in scp_text,
    }
    _require(scp_checks, "SCP commands")

    primary_rows = _comparison_rows(preflight)
    scientific_checks = {
        "both_primary_non_harmful": all(
            float(row["episode_harm_rate"])
            <= float(protocol["scale_gate"]["maximum_harm_rate"])
            for row in primary_rows.values()
        ),
        "at_least_one_clear_primary_advantage": any(
            bool(row["descriptive_advantage"]) for row in primary_rows.values()
        ),
    }
    _require(scientific_checks, "scientific pre-scale")

    payload = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "framework_id": protocol["framework_id"],
        "freeze_status": "frozen_for_broad_discovery",
        "artifacts": artifacts,
        "dependencies": dependency_artifacts,
        "authority_checks": authority_checks,
        "runtime_checks": runtime_checks,
        "heldout_checks": heldout_checks,
        "preflight_checks": preflight_checks,
        "media": media,
        "scp_checks": scp_checks,
        "runpack_checks": runpack_checks,
        "regression": {
            "passed": regression_passed,
            "checks": regression_checks,
        },
        "matrix_checks": matrix_checks,
        "scientific_status": {
            "development_gate_passed": True,
            "fixed_task_ood_gate_passed": True,
            "preflight_primary": primary_rows,
            "checks": scientific_checks,
            "claim_scope": "positive_non_harmful_pre_scale_descriptive_evidence",
            "sealed_statistical_significance_claim": False,
        },
        "release": {
            "next_stage": "frozen_160_assignment_discovery",
            "broad_discovery_launch_ready": True,
            "broad_discovery_executed": False,
            "sealed_400_assignment_evaluation_unlocked": False,
            "heldout_task_ood_repeat_allowed": False,
            "post_freeze_method_or_threshold_change_requires_new_version": True,
        },
        "ok": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(_render_summary(payload), encoding="utf-8")
    return payload


def _named_paths(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        if not separator or not name or not raw_path or name in result:
            raise ValueError(f"Invalid named dependency: {value!r}")
        result[name] = Path(raw_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--parent-protocol-config", type=Path, required=True)
    parser.add_argument("--authority-plan", type=Path, required=True)
    parser.add_argument("--runtime-authority-plan", type=Path, required=True)
    parser.add_argument("--future-consensus-freeze", type=Path, required=True)
    parser.add_argument("--protocol-amendment-audit", type=Path, required=True)
    parser.add_argument("--a15-amendment", type=Path, required=True)
    parser.add_argument("--a15-implementation-freeze", type=Path, required=True)
    parser.add_argument("--a17-failure", type=Path, required=True)
    parser.add_argument("--a19-runtime-config", type=Path, required=True)
    parser.add_argument(
        "--a19-runtime-implementation-freeze", type=Path, required=True
    )
    parser.add_argument("--a19-runtime-parity", type=Path, required=True)
    parser.add_argument("--a19-runtime-parity-status", type=Path, required=True)
    parser.add_argument("--a20-heldout-resource-config", type=Path, required=True)
    parser.add_argument(
        "--a20-heldout-implementation-freeze", type=Path, required=True
    )
    parser.add_argument("--development-audit", type=Path, required=True)
    parser.add_argument("--heldout-execution", type=Path, required=True)
    parser.add_argument("--heldout-pipeline", type=Path, required=True)
    parser.add_argument("--heldout-aggregate", type=Path, required=True)
    parser.add_argument("--preflight-finalization", type=Path, required=True)
    parser.add_argument("--preflight-aggregate", type=Path, required=True)
    parser.add_argument("--media-manifest", type=Path, required=True)
    parser.add_argument("--media-checksums", type=Path, required=True)
    parser.add_argument("--run-artifact-audit", type=Path, required=True)
    parser.add_argument("--regression-log", type=Path, required=True)
    parser.add_argument("--regression-exit", type=Path, required=True)
    parser.add_argument("--matrix-manifest", type=Path, required=True)
    parser.add_argument("--scp-commands", type=Path, required=True)
    parser.add_argument("--dependency-artifact", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    payload = finalize_v032_framework_freeze(
        protocol_path=args.protocol_config,
        parent_protocol_path=args.parent_protocol_config,
        authority_plan_path=args.authority_plan,
        runtime_authority_plan_path=args.runtime_authority_plan,
        future_consensus_freeze_path=args.future_consensus_freeze,
        protocol_amendment_audit_path=args.protocol_amendment_audit,
        amendment_path=args.a15_amendment,
        implementation_freeze_path=args.a15_implementation_freeze,
        a17_failure_path=args.a17_failure,
        runtime_config_path=args.a19_runtime_config,
        runtime_implementation_freeze_path=args.a19_runtime_implementation_freeze,
        runtime_parity_path=args.a19_runtime_parity,
        runtime_parity_status_path=args.a19_runtime_parity_status,
        heldout_resource_config_path=args.a20_heldout_resource_config,
        heldout_implementation_freeze_path=args.a20_heldout_implementation_freeze,
        development_audit_path=args.development_audit,
        heldout_execution_path=args.heldout_execution,
        heldout_pipeline_path=args.heldout_pipeline,
        heldout_aggregate_path=args.heldout_aggregate,
        preflight_finalization_path=args.preflight_finalization,
        preflight_aggregate_path=args.preflight_aggregate,
        media_manifest_path=args.media_manifest,
        media_checksums_path=args.media_checksums,
        run_artifact_audit_path=args.run_artifact_audit,
        regression_log_path=args.regression_log,
        regression_exit_path=args.regression_exit,
        matrix_manifest_path=args.matrix_manifest,
        scp_commands_path=args.scp_commands,
        dependencies=_named_paths(args.dependency_artifact),
        output_path=args.output,
        summary_path=args.summary,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
