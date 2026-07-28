#!/usr/bin/env python3
"""Aggregate EC-R1/R2 with task-seed cluster bootstrap and frozen gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from cowam.evaluation.cluster_bootstrap import (
    cluster_bootstrap_auprc_difference,
    holm_adjust,
)
from cowam.evidence_consolidation import validate_finite_report

SOURCES = ("structured", "xwam")
REQUIRED_VARIANTS = (
    "learned_future",
    "current_only",
    "no_future",
    "future_shuffled",
    "action_shuffled",
)


def _claim_wording(*, g1_passed: bool, g2_passed: bool) -> str:
    if not g1_passed:
        return "no confirmatory coordination-ranking claim"
    if g2_passed:
        return "future-conditioned coordination ranking"
    return "world-model-augmented coordination ranking"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _load_reports(
    paths: Sequence[Path],
    *,
    source: str,
    expected_model_seeds: set[int],
    protocol_path: Path,
    collection_path: Path,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    reports = {}
    audit_rows = []
    for configured in paths:
        path = configured.expanduser().resolve()
        report = _load_json(path)
        seed = int(report.get("training_seed", -1))
        checks = {
            "source": report.get("source") == source,
            "experiment": report.get("experiment_id")
            == "Learned-CoWAM-evidence-consolidation-EC-R1-R2",
            "test_primary": report.get("split") == "test"
            and report.get("split_protocol") == "primary",
            "frozen_calibration": report.get("calibration", {}).get(
                "temperature_source"
            )
            == "frozen_manifest",
            "protocol": report.get("protocol_sha256") == _sha256(protocol_path),
            "collection": report.get("collection_config_sha256")
            == _sha256(collection_path),
            "variants": set(report.get("required_ablations", ()))
            >= set(REQUIRED_VARIANTS),
            "records": bool(report.get("prediction_records")),
            "input_audit": report.get("confirmatory_input_audit", {}).get("ok")
            is True,
            "ok": report.get("ok") is True,
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise ValueError(f"Confirmatory report failed {path}: {failed}")
        if seed in reports:
            raise ValueError(f"Duplicate {source} model seed: {seed}")
        reports[seed] = report
        audit_rows.append(
            {
                "training_seed": seed,
                "path": str(path),
                "sha256": _sha256(path),
                "checks": checks,
            }
        )
    if set(reports) != expected_model_seeds:
        raise ValueError(
            f"{source} requires model seeds {sorted(expected_model_seeds)}, "
            f"got {sorted(reports)}"
        )
    return reports, audit_rows


def _aligned_model_arrays(reports: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    seeds = sorted(reports)
    reference = reports[seeds[0]]["prediction_records"]
    keys = [
        (str(row["group_id"]), str(row["candidate_id"])) for row in reference
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate candidate identity in confirmatory report")
    targets = np.asarray(
        [
            float(row["targets"]["coordination_failure"])
            for row in reference
        ],
        dtype=np.float64,
    )
    tasks = [str(row["task"]) for row in reference]
    environment_seeds = [int(row["environment_seed"]) for row in reference]
    clusters = [
        f"{task}:seed-{seed}"
        for task, seed in zip(tasks, environment_seeds, strict=True)
    ]
    probabilities: dict[str, list[np.ndarray]] = {
        variant: [] for variant in REQUIRED_VARIANTS
    }
    for seed in seeds:
        rows = reports[seed]["prediction_records"]
        observed_keys = [
            (str(row["group_id"]), str(row["candidate_id"])) for row in rows
        ]
        if observed_keys != keys:
            raise ValueError(f"Candidate order mismatch for model seed {seed}")
        observed_targets = np.asarray(
            [
                float(row["targets"]["coordination_failure"])
                for row in rows
            ],
            dtype=np.float64,
        )
        observed_clusters = [
            f"{row['task']}:seed-{int(row['environment_seed'])}" for row in rows
        ]
        if not np.array_equal(observed_targets, targets) or observed_clusters != clusters:
            raise ValueError(f"Target/cluster mismatch for model seed {seed}")
        for variant in REQUIRED_VARIANTS:
            probabilities[variant].append(
                np.asarray(
                    [
                        float(
                            row["probabilities"][variant][
                                "coordination_failure"
                            ]
                        )
                        for row in rows
                    ],
                    dtype=np.float64,
                )
            )
    return {
        "model_seeds": seeds,
        "keys": keys,
        "targets": targets,
        "tasks": tasks,
        "environment_seeds": environment_seeds,
        "clusters": clusters,
        "probabilities": {
            variant: np.stack(values)
            for variant, values in probabilities.items()
        },
    }


def _load_future_consensus(
    details_path: Path,
    *,
    source: str,
    keys: Sequence[tuple[str, str]],
    targets: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    details_path = details_path.expanduser().resolve()
    rows = [
        json.loads(line)
        for line in details_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    score_by_key = {}
    target_by_key = {}
    for row in rows:
        if row.get("source") != source:
            raise ValueError(f"Future-Consensus source mismatch in {details_path}")
        group_id = str(row["group_id"])
        for candidate_id, score, target in zip(
            row["candidate_ids"],
            row["scores"],
            row["candidate_coordination_failure"],
            strict=True,
        ):
            key = (group_id, str(candidate_id))
            if key in score_by_key:
                raise ValueError(f"Duplicate Future-Consensus candidate: {key}")
            score_by_key[key] = -float(score)
            target_by_key[key] = float(bool(target))
    if set(score_by_key) != set(keys):
        raise ValueError(f"Future-Consensus candidate set mismatch for {source}")
    observed_targets = np.asarray([target_by_key[key] for key in keys])
    if not np.array_equal(observed_targets, targets):
        raise ValueError(f"Future-Consensus targets mismatch for {source}")
    return np.asarray([score_by_key[key] for key in keys]), {
        "path": str(details_path),
        "sha256": _sha256(details_path),
        "group_count": len(rows),
        "candidate_count": len(score_by_key),
    }


def _safe_effect(
    *,
    target: np.ndarray,
    lhs: np.ndarray,
    rhs: np.ndarray,
    clusters: Sequence[str],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    try:
        result = cluster_bootstrap_auprc_difference(
            target=target,
            lhs_score=lhs,
            rhs_score=rhs,
            clusters=clusters,
            resamples=resamples,
            seed=seed,
        )
        result["estimable"] = True
        return result
    except ValueError as error:
        return {
            "estimable": False,
            "error": str(error),
            "difference": None,
            "confidence_interval": None,
            "two_sided_sign_tail_p_value": None,
        }


def _source_result(
    *,
    source: str,
    reports: Mapping[int, Mapping[str, Any]],
    future_consensus_details: Path,
    resamples: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], float | None]:
    aligned = _aligned_model_arrays(reports)
    targets = aligned["targets"]
    clusters = aligned["clusters"]
    ensemble = {
        variant: values.mean(axis=0)
        for variant, values in aligned["probabilities"].items()
    }
    consensus, consensus_audit = _load_future_consensus(
        future_consensus_details,
        source=source,
        keys=aligned["keys"],
        targets=targets,
    )
    comparisons = {
        "cowam_minus_current_action": (ensemble["learned_future"], ensemble["current_only"]),
        "cowam_minus_future_consensus": (ensemble["learned_future"], consensus),
        "cowam_minus_no_future": (ensemble["learned_future"], ensemble["no_future"]),
        "cowam_minus_future_shuffled": (
            ensemble["learned_future"],
            ensemble["future_shuffled"],
        ),
        "cowam_minus_action_future_mismatch": (
            ensemble["learned_future"],
            ensemble["action_shuffled"],
        ),
    }
    effects = {
        name: _safe_effect(
            target=targets,
            lhs=lhs,
            rhs=rhs,
            clusters=clusters,
            resamples=resamples,
            seed=bootstrap_seed + index,
        )
        for index, (name, (lhs, rhs)) in enumerate(comparisons.items())
    }
    individual_models = []
    for model_index, model_seed in enumerate(aligned["model_seeds"]):
        learned = aligned["probabilities"]["learned_future"][model_index]
        current = aligned["probabilities"]["current_only"][model_index]
        individual_models.append(
            {
                "training_seed": model_seed,
                "learned_future_auprc": float(
                    average_precision_score(targets, learned)
                ),
                "current_action_auprc": float(
                    average_precision_score(targets, current)
                ),
                "learned_minus_current": float(
                    average_precision_score(targets, learned)
                    - average_precision_score(targets, current)
                ),
            }
        )
    primary = effects["cowam_minus_current_action"]
    p_value = (
        float(primary["two_sided_sign_tail_p_value"])
        if primary["estimable"]
        else None
    )
    correspondence_names = (
        "cowam_minus_future_shuffled",
        "cowam_minus_action_future_mismatch",
    )
    correspondence_pass = any(
        effects[name]["estimable"]
        and float(effects[name]["difference"]) > 0.0
        and float(effects[name]["confidence_interval"][0]) > 0.0
        for name in correspondence_names
    )
    return {
        "source": source,
        "model_seeds": aligned["model_seeds"],
        "task_seed_count": len(set(clusters)),
        "task_seed_ids": list(dict.fromkeys(clusters)),
        "candidate_count": len(targets),
        "positive_count": int(targets.sum()),
        "ensemble_auprc": {
            **{
                variant: float(average_precision_score(targets, values))
                for variant, values in ensemble.items()
            },
            "future_consensus": float(
                average_precision_score(targets, consensus)
            ),
        },
        "effects": effects,
        "individual_models": individual_models,
        "future_consensus": consensus_audit,
        "g1_positive_effect": bool(
            primary["estimable"] and float(primary["difference"]) > 0.0
        ),
        "g2_correspondence_pass": correspondence_pass,
    }, p_value


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Evidence Consolidation EC-R1/R2",
        "",
        f"- G1 coordination ranking: **{payload['gates']['g1_passed']}**",
        f"- G2 future correspondence: **{payload['gates']['g2_passed']}**",
        f"- EC-R3/R4 authorized: **{payload['gates']['closed_loop_authorized']}**",
        f"- Claim wording: `{payload['gates']['claim_wording']}`",
        "",
        "| Source | Units | Positives | CoWAM AUPRC | Current+Action | "
        "Future-Consensus | CoWAM-Current | 95% CI | Holm p | G2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source in SOURCES:
        result = payload["sources"][source]
        primary = result["effects"]["cowam_minus_current_action"]
        interval = primary["confidence_interval"]
        interval_text = (
            "n/a" if interval is None else f"[{interval[0]:.4f}, {interval[1]:.4f}]"
        )
        lines.append(
            f"| {source} | {result['task_seed_count']} | {result['positive_count']} | "
            f"{result['ensemble_auprc']['learned_future']:.4f} | "
            f"{result['ensemble_auprc']['current_only']:.4f} | "
            f"{result['ensemble_auprc']['future_consensus']:.4f} | "
            f"{primary['difference'] if primary['difference'] is not None else 'n/a'} | "
            f"{interval_text} | "
            f"{payload['multiplicity']['holm_adjusted_p_values'].get(source, 'n/a')} | "
            f"{result['g2_correspondence_pass']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structured-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--xwam-reports", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--structured-future-consensus-details",
        type=Path,
        required=True,
    )
    parser.add_argument("--xwam-future-consensus-details", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--feasibility-audit", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite EC-R1/R2 aggregate")
    protocol_path = args.protocol_config.expanduser().resolve()
    collection_path = args.collection_config.expanduser().resolve()
    feasibility_path = args.feasibility_audit.expanduser().resolve()
    protocol = _load_json(protocol_path)
    feasibility = _load_json(feasibility_path)
    statistics = protocol["statistics"]
    expected_model_seeds = {
        int(value) for value in protocol["verifier"]["model_seeds"]
    }
    reports_by_source = {}
    report_audit = {}
    for source, paths in (
        ("structured", args.structured_reports),
        ("xwam", args.xwam_reports),
    ):
        reports_by_source[source], report_audit[source] = _load_reports(
            paths,
            source=source,
            expected_model_seeds=expected_model_seeds,
            protocol_path=protocol_path,
            collection_path=collection_path,
        )
    source_results = {}
    raw_p_values = {}
    for source_index, source in enumerate(SOURCES):
        details = (
            args.structured_future_consensus_details
            if source == "structured"
            else args.xwam_future_consensus_details
        )
        result, p_value = _source_result(
            source=source,
            reports=reports_by_source[source],
            future_consensus_details=details,
            resamples=int(statistics["cluster_bootstrap_samples"]),
            bootstrap_seed=int(statistics["cluster_bootstrap_seed"])
            + source_index * 100,
        )
        source_results[source] = result
        if p_value is not None:
            raw_p_values[source] = p_value
    adjusted = holm_adjust(raw_p_values) if raw_p_values else {}
    alpha = float(statistics["family_alpha"])
    same_units = (
        source_results["structured"]["task_seed_ids"]
        == source_results["xwam"]["task_seed_ids"]
    )
    g1_positive = all(
        result["g1_positive_effect"] for result in source_results.values()
    )
    g1_holm = set(adjusted) == set(SOURCES) and all(
        value < alpha for value in adjusted.values()
    )
    g1_passed = bool(g1_positive and g1_holm)
    g2_passed = all(
        result["g2_correspondence_pass"] for result in source_results.values()
    )
    closed_loop_authorized = bool(g1_passed and g2_passed and same_units)
    claim_wording = _claim_wording(
        g1_passed=g1_passed,
        g2_passed=g2_passed,
    )
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-evidence-consolidation-EC-R1-R2-aggregate",
        "authority": {
            "protocol": str(protocol_path),
            "protocol_sha256": _sha256(protocol_path),
            "collection": str(collection_path),
            "collection_sha256": _sha256(collection_path),
            "feasibility_audit": str(feasibility_path),
            "feasibility_audit_sha256": _sha256(feasibility_path),
        },
        "independent_unit": "task_seed_cluster",
        "master_denominator": {
            "assignment_count": feasibility["expected_assignment_count"],
            "eligible_assignment_count": feasibility["eligible_assignment_count"],
            "status_counts": feasibility["status_counts"],
        },
        "same_task_seed_units_across_sources": same_units,
        "report_audit": report_audit,
        "sources": source_results,
        "multiplicity": {
            "method": "holm_two_source_primary_family",
            "family_alpha": alpha,
            "raw_p_values": raw_p_values,
            "holm_adjusted_p_values": adjusted,
        },
        "gates": {
            "g1_positive_each_source": g1_positive,
            "g1_holm_adjusted_two_source_family": g1_holm,
            "g1_passed": g1_passed,
            "g2_correspondence_each_source": g2_passed,
            "g2_passed": g2_passed,
            "closed_loop_authorized": closed_loop_authorized,
            "claim_wording": claim_wording,
            "threshold_or_method_tuning_allowed": False,
        },
        "ok": bool(same_units and feasibility.get("complete") is True),
    }
    validate_finite_report(payload)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["ok"]:
        return 1
    return 0 if closed_loop_authorized else 2


if __name__ == "__main__":
    raise SystemExit(main())
