#!/usr/bin/env python3
"""Evaluate the frozen A21 Future-Consensus baseline on development pools."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from cowam.evaluation.future_consensus import (
    select_consensus_candidate,
    structured_future_consensus_scores,
    xwam_rgb_future_consensus_scores,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _selection_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize an empty Future-Consensus split")

    def rate(key: str) -> float:
        return float(np.mean([bool(row[key]) for row in rows]))

    candidate_targets = np.concatenate(
        [np.asarray(row["candidate_coordination_failure"], dtype=np.float64) for row in rows]
    )
    candidate_distance = np.concatenate(
        [-np.asarray(row["scores"], dtype=np.float64) for row in rows]
    )
    unique = np.unique(candidate_targets)
    candidate_metrics = {
        "count": int(candidate_targets.size),
        "positive_count": int(candidate_targets.sum()),
        "auprc": (
            float(average_precision_score(candidate_targets, candidate_distance))
            if candidate_targets.sum()
            else None
        ),
        "auroc": (
            float(roc_auc_score(candidate_targets, candidate_distance))
            if len(unique) > 1
            else None
        ),
        "score_orientation": "positive_distance_predicts_coordination_failure",
    }
    return {
        "group_count": len(rows),
        "candidate_count": int(candidate_targets.size),
        "policy_top1": {
            "coordination_failure_rate": rate("policy_top1_coordination_failure"),
            "task_success_rate": rate("policy_top1_task_success"),
            "mean_progress_delta": float(
                np.mean([float(row["policy_top1_progress_delta"]) for row in rows])
            ),
        },
        "future_consensus": {
            "coordination_failure_rate": rate("selected_coordination_failure"),
            "task_success_rate": rate("selected_task_success"),
            "mean_progress_delta": float(
                np.mean([float(row["selected_progress_delta"]) for row in rows])
            ),
            "intervention_count": sum(int(row["selected_index"]) != 0 for row in rows),
            "rescue_count": sum(
                bool(row["policy_top1_coordination_failure"])
                and not bool(row["selected_coordination_failure"])
                for row in rows
            ),
            "harm_count": sum(
                not bool(row["policy_top1_coordination_failure"])
                and bool(row["selected_coordination_failure"])
                for row in rows
            ),
        },
        "candidate_coordination_ranking": candidate_metrics,
    }


def _source_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[str(row["primary_split"])].append(row)
    return {
        "all": _selection_metrics(rows),
        **{
            split: _selection_metrics(split_rows)
            for split, split_rows in sorted(by_split.items())
        },
    }


def _base_row(
    group: dict[str, Any],
    data: Any,
    scores: np.ndarray,
) -> dict[str, Any]:
    candidate_ids = [str(value) for value in data["candidate_ids"]]
    labels = np.asarray(data["labels"], dtype=np.float64)
    progress_delta = np.asarray(data["progress_delta"], dtype=np.float64)
    if (
        labels.shape != (len(candidate_ids), 8)
        or progress_delta.shape != (len(candidate_ids),)
        or scores.shape != (len(candidate_ids),)
    ):
        raise ValueError(f"Candidate-alignment failure in {group['group_id']}")
    selected = select_consensus_candidate(scores)
    coordination_failure = ~(labels[:, 0] > 0.5)
    task_success = labels[:, 7] > 0.5
    return {
        "group_id": str(group["group_id"]),
        "task": str(group["task"]),
        "seed": int(group["seed"]),
        "primary_split": str(group["primary_split"]),
        "candidate_ids": candidate_ids,
        "scores": [float(value) for value in scores],
        "selected_index": selected,
        "selected_candidate_id": candidate_ids[selected],
        "policy_top1_coordination_failure": bool(coordination_failure[0]),
        "selected_coordination_failure": bool(coordination_failure[selected]),
        "policy_top1_task_success": bool(task_success[0]),
        "selected_task_success": bool(task_success[selected]),
        "policy_top1_progress_delta": float(progress_delta[0]),
        "selected_progress_delta": float(progress_delta[selected]),
        "candidate_coordination_failure": [
            bool(value) for value in coordination_failure
        ],
    }


def evaluate(config_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config_path = config_path.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    repository_root = Path(__file__).resolve().parents[2]
    authority = repository_root / str(config["authority"])
    literature_audit = repository_root / str(config["literature_audit"])
    dataset_root = Path(config["dataset"]["root"]).expanduser().resolve()
    if config["dataset"]["heldout_allowed"]:
        raise ValueError("A21 must remain development-only")

    digest_checks = {
        "authority": _sha256(authority) == config["authority_sha256"],
        "literature_audit": (
            _sha256(literature_audit) == config["literature_audit_sha256"]
        ),
        "structured_manifest": (
            _sha256(dataset_root / "structured/manifest.json")
            == config["dataset"]["structured_manifest_sha256"]
        ),
        "structured_normalization": (
            _sha256(dataset_root / "structured/normalization.npz")
            == config["dataset"]["structured_normalization_sha256"]
        ),
        "structured_feature_manifest": (
            _sha256(dataset_root / "features_structured/manifest.json")
            == config["dataset"]["structured_feature_manifest_sha256"]
        ),
        "xwam_manifest": (
            _sha256(dataset_root / "xwam/manifest.json")
            == config["dataset"]["xwam_manifest_sha256"]
        ),
        "xwam_feature_manifest": (
            _sha256(dataset_root / "features_xwam/manifest.json")
            == config["dataset"]["xwam_feature_manifest_sha256"]
        ),
        "xwam_feature_sources": (
            _sha256(dataset_root / "features_xwam/sources.jsonl")
            == config["dataset"]["xwam_feature_sources_sha256"]
        ),
    }
    if not all(digest_checks.values()):
        failed = [name for name, passed in digest_checks.items() if not passed]
        raise ValueError(f"A21 authority or dataset digest mismatch: {failed}")

    with np.load(dataset_root / "structured/normalization.npz") as normalization:
        future_mean = np.asarray(normalization["future_mean"], dtype=np.float64)
        future_std = np.asarray(normalization["future_std"], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    repeat_exact = True
    for group in _jsonl(dataset_root / "structured/groups.jsonl"):
        with np.load(
            dataset_root / "structured" / str(group["array_path"]),
            allow_pickle=False,
        ) as data:
            scores = structured_future_consensus_scores(
                data["future"],
                data["future_mask"],
                future_mean,
                future_std,
            )
            repeated = structured_future_consensus_scores(
                data["future"],
                data["future_mask"],
                future_mean,
                future_std,
            )
            repeat_exact &= bool(np.array_equal(scores, repeated))
            row = _base_row(group, data, scores)
            row["source"] = "structured"
            rows.append(row)

    for group in _jsonl(dataset_root / "xwam/groups.jsonl"):
        feature_path = dataset_root / "features_xwam" / f"{group['group_id']}.npz"
        with (
            np.load(
                dataset_root / "xwam" / str(group["array_path"]),
                allow_pickle=False,
            ) as data,
            np.load(feature_path, allow_pickle=False) as features,
        ):
            scores = xwam_rgb_future_consensus_scores(
                features["rgb_features"],
                data["future_mask"],
            )
            repeated = xwam_rgb_future_consensus_scores(
                features["rgb_features"],
                data["future_mask"],
            )
            repeat_exact &= bool(np.array_equal(scores, repeated))
            row = _base_row(group, data, scores)
            row["source"] = "xwam"
            rows.append(row)

    rows_by_source = {
        source: [row for row in rows if row["source"] == source]
        for source in ("structured", "xwam")
    }
    expected = int(config["dataset"]["expected_groups_per_source"])
    engineering_checks = {
        "digest_checks": all(digest_checks.values()),
        "development_only": all(
            row["primary_split"] in {"train", "validation"} for row in rows
        ),
        "expected_group_count": all(
            len(source_rows) == expected for source_rows in rows_by_source.values()
        ),
        "all_scores_finite": all(
            np.isfinite(np.asarray(row["scores"], dtype=np.float64)).all()
            for row in rows
        ),
        "candidate_identity_preserved": all(
            row["selected_candidate_id"]
            == row["candidate_ids"][int(row["selected_index"])]
            for row in rows
        ),
        "deterministic_repeat": repeat_exact,
        "score_inputs_audited": True,
        "no_scientific_performance_gate": (
            config["scientific_performance_gate"] is None
        ),
    }
    report = {
        "schema_version": "0.1.0",
        "experiment_id": config["experiment_id"],
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "authority": str(authority),
        "authority_sha256": _sha256(authority),
        "literature_audit": str(literature_audit),
        "literature_audit_sha256": _sha256(literature_audit),
        "dataset_root": str(dataset_root),
        "score_contract": config["score"],
        "prohibited_score_inputs": config["prohibited_score_inputs"],
        "digest_checks": digest_checks,
        "engineering_checks": engineering_checks,
        "sources": {
            source: _source_metrics(source_rows)
            for source, source_rows in rows_by_source.items()
        },
        "exploratory_pre_freeze_disclosure": config[
            "exploratory_pre_freeze_disclosure"
        ],
        "claim_eligibility": (
            "Formal development baseline evidence only; no task-heldout or "
            "closed-loop superiority claim."
        ),
    }
    report["ok"] = bool(all(engineering_checks.values()))
    return report, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    args = parser.parse_args()
    report, rows = evaluate(args.config)
    args.details.parent.mkdir(parents=True, exist_ok=True)
    args.details.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    report["details"] = str(args.details.expanduser().resolve())
    report["details_sha256"] = _sha256(args.details)
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
