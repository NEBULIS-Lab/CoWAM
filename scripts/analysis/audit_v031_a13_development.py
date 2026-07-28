#!/usr/bin/env python3
"""Audit the A13 deployment-only uncertainty parity amendment."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SOURCES = ("structured", "xwam")


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(repository_root: Path, configured: str) -> Path:
    path = Path(configured).expanduser()
    return (repository_root / path).resolve() if not path.is_absolute() else path.resolve()


def _artifact(
    repository_root: Path,
    config: dict[str, Any],
    name: str,
) -> tuple[Path, dict[str, Any]]:
    path = _resolve(repository_root, str(config[name]))
    digest = _sha256(path)
    if digest != config[f"{name}_sha256"]:
        raise ValueError(f"A13 prerequisite digest drifted: {name}")
    return path, _load_json(path)


def _runtime_scope_audit(
    repository_root: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    contract = config["implementation_contract"]
    unchanged = {}
    for configured, expected in contract["unchanged_sha256"].items():
        path = _resolve(repository_root, configured)
        digest = _sha256(path)
        unchanged[configured] = digest
        if digest != expected:
            raise ValueError(f"A13 changed a frozen implementation file: {configured}")

    runtime_path = _resolve(repository_root, contract["allowed_changed_file"])
    runtime_digest = _sha256(runtime_path)
    manifest_path = _resolve(repository_root, contract["postchange_manifest"])
    manifest = _load_json(manifest_path)
    runtime_change = manifest.get("runtime_change", {})
    source = runtime_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    method = next(
        (
            child
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "DualSourceOnlineEnsemble"
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            and child.name == "score_xwam_variant"
        ),
        None,
    )
    if method is None:
        raise ValueError("A13 runtime scope symbol is missing")
    method_source = ast.get_source_segment(source, method) or ""
    checks = {
        "manifest_config": manifest.get("config_sha256") == config["_sha256"],
        "manifest_authority": manifest.get("authority_sha256")
        == config["authority_sha256"],
        "prechange_bound": runtime_change.get("prechange_sha256")
        == contract["prechange_runtime_sha256"],
        "runtime_changed": runtime_digest != contract["prechange_runtime_sha256"],
        "runtime_postchange_bound": runtime_change.get("postchange_sha256")
        == runtime_digest,
        "symbol_bound": runtime_change.get("symbol") == contract["allowed_symbol"],
        "probability_path_unchanged": runtime_change.get("probability_path_changed")
        is False,
        "progress_path_unchanged": runtime_change.get("progress_path_changed") is False,
        "two_corrected_variances": method_source.count(
            ".var(dim=2, unbiased=True)"
        )
        == 2,
        "no_uncorrected_variance": ".var(dim=2, unbiased=False)" not in method_source,
        "heldout_sealed": manifest.get("heldout_accessed") is False,
    }
    return {
        "unchanged_sha256": unchanged,
        "runtime": str(runtime_path),
        "runtime_sha256": runtime_digest,
        "implementation_freeze": str(manifest_path),
        "implementation_freeze_sha256": _sha256(manifest_path),
        "checks": checks,
        "ok": all(checks.values()),
    }


def _test_audit(repository_root: Path, result_root: Path, runtime_sha256: str) -> dict[str, Any]:
    path = result_root / "test_audit.json"
    payload = _load_json(path)
    log_path = _resolve(repository_root, str(payload["log"]))
    test_path = repository_root / "tests/unit/test_dual_source_runtime.py"
    checks = {
        "passed": payload.get("passed") is True and payload.get("ok") is True,
        "ten_tests": int(payload.get("test_count", -1)) == 10,
        "log_digest": _sha256(log_path) == payload.get("log_sha256"),
        "pass_marker": "10 passed" in log_path.read_text(encoding="utf-8"),
        "runtime_digest": payload.get("runtime_sha256") == runtime_sha256,
        "test_digest": payload.get("runtime_test_sha256") == _sha256(test_path),
        "heldout_sealed": payload.get("heldout_accessed") is False,
    }
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "checks": checks,
        "ok": all(checks.values()),
    }


def _a12_artifact_audit(
    repository_root: Path,
    config: dict[str, Any],
    a12_config: dict[str, Any],
    a12_aggregate: dict[str, Any],
    a12_parity: dict[str, Any],
    a12_audit: dict[str, Any],
) -> dict[str, Any]:
    expected = config["scientific_contract"]
    scientific = a12_audit.get("scientific", {})
    checks = {
        "a12_scientific_passed": scientific.get("passed") is True,
        "a12_engineering_failed": a12_audit.get("engineering_passed") is False,
        "a12_release_refused": a12_audit.get("heldout_release_allowed") is False,
        "a12_probability_parity": a12_audit.get("parity_checks", {}).get(
            "probability_error"
        )
        is True,
        "a12_auxiliary_parity_failed": a12_audit.get("parity_checks", {}).get(
            "auxiliary_error"
        )
        is False,
        "a12_selector_parity_failed": a12_audit.get("parity_checks", {}).get(
            "selector_parity"
        )
        is False,
        "a12_heldout_sealed": a12_audit.get("heldout_accessed") is False,
        "aggregate_ok": a12_aggregate.get("ok") is True,
        "negative_parity_preserved": a12_parity.get("ok") is False,
    }
    for source in SOURCES:
        source_scientific = scientific.get("sources", {}).get(source, {})
        checks[f"{source}_learned_current_exact"] = math.isclose(
            float(source_scientific.get("mean_learned_minus_current_auprc", math.nan)),
            float(expected["expected_mean_learned_minus_current_auprc"][source]),
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        checks[f"{source}_learned_no_future_exact"] = math.isclose(
            float(source_scientific.get("mean_learned_minus_no_future_auprc", math.nan)),
            float(expected["expected_mean_learned_minus_no_future_auprc"][source]),
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        checks[f"{source}_zero_harm"] = int(
            source_scientific.get("selector", {}).get("harm_count", -1)
        ) <= int(expected["maximum_coordination_harm_count_each_source"])
    checks["intervention_count_exact"] = int(
        scientific.get("total_nonfallback_interventions", -1)
    ) == int(expected["expected_total_nonfallback_interventions"])

    seed_artifacts = a12_audit.get("artifact_sha256", {}).get("seeds", {})
    baselines = {int(row["seed"]): row for row in a12_config["frozen_baselines"]}
    checkpoint_root = Path(config["output_contract"]["checkpoint_root"]).expanduser().resolve()
    artifact_rows = {}
    for seed in (int(value) for value in config["training_seeds"]):
        recorded = seed_artifacts[str(seed)]
        seed_root = checkpoint_root / f"seed-{seed}"
        paths = {
            "future_checkpoint_sha256": seed_root / "learned_cowam_dual_source.pt",
            "training_history_sha256": seed_root / "training_history.json",
            "seed_summary_sha256": seed_root / "seed_summary.json",
            "structured_report_sha256": seed_root / "structured_validation_calibration.json",
            "xwam_report_sha256": seed_root / "xwam_validation_calibration.json",
        }
        row = {name: _sha256(path) for name, path in paths.items()}
        row["baseline_checkpoint_sha256"] = _sha256(
            Path(baselines[seed]["checkpoint"]).expanduser().resolve()
        )
        artifact_rows[str(seed)] = row
        checks[f"seed_{seed}_artifacts_byte_identical"] = row == recorded
    return {
        "checks": checks,
        "seed_artifact_sha256": artifact_rows,
        "scientific": scientific,
        "ok": all(checks.values()),
    }


def _parity_audit(config: dict[str, Any], parity: dict[str, Any]) -> dict[str, Any]:
    maximum = float(config["development_gate"]["maximum_online_offline_absolute_error"])
    checks = {
        "schema": parity.get("schema_version") == "0.3.1",
        "selector_digest": parity.get("selector_config_sha256")
        == config["selector_config_sha256"],
        "all_seeds": parity.get("all_model_seeds_checked") is True,
        "source_set": set(parity.get("sources", {})) == set(SOURCES),
        "parity_ok": parity.get("ok") is True,
    }
    source_rows = {}
    for source in SOURCES:
        result = parity.get("sources", {}).get(source, {})
        rows = result.get("rows", [])
        source_checks = {
            "all_24_groups": int(result.get("group_count", -1)) == 24,
            "both_variants": int(result.get("variant_count", -1)) == 2
            and len(rows) == 48,
            "probability_error": float(
                result.get("maximum_absolute_error", math.inf)
            )
            <= maximum,
            "auxiliary_error": float(
                result.get("maximum_auxiliary_absolute_error", math.inf)
            )
            <= maximum,
            "auxiliary_compared": bool(rows)
            and all(int(row.get("auxiliary_comparison_count", 0)) > 0 for row in rows),
            "row_parity": bool(rows) and all(row.get("ok") is True for row in rows),
            "selector_parity": result.get("selector_parity_required") is True
            and result.get("selector_parity_ok") is True,
            "source_ok": result.get("ok") is True,
        }
        source_rows[source] = {
            "maximum_absolute_error": result.get("maximum_absolute_error"),
            "maximum_auxiliary_absolute_error": result.get(
                "maximum_auxiliary_absolute_error"
            ),
            "checks": source_checks,
            "ok": all(source_checks.values()),
        }
        checks[f"{source}_complete"] = source_rows[source]["ok"]
    return {"checks": checks, "sources": source_rows, "ok": all(checks.values())}


def audit_a13_development(
    *,
    config_path: Path,
    parity_path: Path,
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    parity_path = parity_path.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[2]
    config = _load_json(config_path)
    config["_sha256"] = _sha256(config_path)
    authority_path = _resolve(repository_root, str(config["authority"]))
    a12_config_path, a12_config = _artifact(repository_root, config, "a12_config")
    a12_aggregate_path, a12_aggregate = _artifact(
        repository_root, config, "a12_aggregate"
    )
    a12_parity_path, a12_parity = _artifact(
        repository_root, config, "a12_negative_parity"
    )
    a12_audit_path, a12_audit = _artifact(repository_root, config, "a12_negative_audit")
    selector_path = _resolve(repository_root, str(config["selector_config"]))
    protocol_path = _resolve(repository_root, str(config["protocol_config"]))
    config_checks = {
        "experiment": config.get("experiment_id")
        == "Learned-CoWAM-v0.3.1-A13-xwam-uncertainty-parity",
        "authority_digest": _sha256(authority_path) == config["authority_sha256"],
        "selector_digest": _sha256(selector_path) == config["selector_config_sha256"],
        "protocol_digest": _sha256(protocol_path) == config["protocol_config_sha256"],
        "frozen_before_implementation": config.get(
            "frozen_before_corrected_implementation_tests"
        )
        is True,
        "frozen_before_parity": config.get("frozen_before_corrected_parity_outcome")
        is True,
        "no_retraining": config.get("checkpoint_contract", {}).get("retrain_allowed")
        is False,
        "no_recalibration": config.get("checkpoint_contract", {}).get(
            "recalibration_allowed"
        )
        is False,
        "heldout_sealed": config.get("heldout_accessed") is False,
    }
    result_root = _resolve(repository_root, str(config["output_contract"]["result_root"]))
    scope = _runtime_scope_audit(repository_root, config)
    tests = _test_audit(repository_root, result_root, scope["runtime_sha256"])
    a12 = _a12_artifact_audit(
        repository_root,
        config,
        a12_config,
        a12_aggregate,
        a12_parity,
        a12_audit,
    )
    parity = _load_json(parity_path)
    parity_result = _parity_audit(config, parity)
    passed = bool(
        all(config_checks.values())
        and scope["ok"]
        and tests["ok"]
        and a12["ok"]
        and parity_result["ok"]
    )
    return {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-v0.3.1-A13-development-audit-v0.1",
        "config": str(config_path),
        "config_sha256": config["_sha256"],
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "config_checks": config_checks,
        "scope_audit": scope,
        "test_audit": tests,
        "a12_artifact_audit": a12,
        "a12_artifacts": {
            "config": str(a12_config_path),
            "aggregate": str(a12_aggregate_path),
            "negative_parity": str(a12_parity_path),
            "negative_audit": str(a12_audit_path),
        },
        "parity": str(parity_path),
        "parity_sha256": _sha256(parity_path),
        "parity_audit": parity_result,
        "heldout_accessed": False,
        "claim_eligible": False,
        "engineering_passed": passed,
        "scientific_passed": a12["scientific"].get("passed") is True,
        "development_gate_passed": passed,
        "heldout_release_allowed": passed,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A13 development audit: {output}")
    payload = audit_a13_development(config_path=args.config, parity_path=args.parity)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["heldout_release_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
