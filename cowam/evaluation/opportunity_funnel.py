"""Candidate-pool stages for the evidence-consolidation opportunity funnel."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected non-empty JSON objects: {path}")
    return rows


def _rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _decision_index(group: Mapping[str, Any]) -> int:
    if "decision_index" in group:
        return int(group["decision_index"])
    for key in ("decision_id", "episode_id"):
        match = re.search(r"decision-(\d+)$", str(group.get(key, "")))
        if match is not None:
            return int(match.group(1))
    raise ValueError(f"Group lacks a decision index: {group.get('group_id')}")


def summarize_candidate_pool(dataset_dir: Path) -> dict[str, Any]:
    """Summarize candidate sufficiency and Oracle headroom by task-seed."""
    root = dataset_dir.expanduser().resolve()
    manifest = _load_json(root / "manifest.json")
    groups = _load_jsonl(root / "groups.jsonl")
    label_names = list(manifest.get("label_names", ()))
    required_labels = {"coordination_valid", "task_success"}
    if not required_labels.issubset(label_names):
        raise ValueError(
            f"Dataset labels must include {sorted(required_labels)}: {label_names}"
        )
    coordination_index = label_names.index("coordination_valid")
    success_index = label_names.index("task_success")

    group_rows = []
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    candidate_total = 0
    for group in groups:
        array_path = root / str(group["array_path"])
        with np.load(array_path, allow_pickle=False) as arrays:
            labels = np.asarray(arrays["labels"])
            candidate_ids = np.asarray(arrays["candidate_ids"])
        if labels.ndim != 2 or labels.shape[0] == 0:
            raise ValueError(f"Invalid labels in {array_path}: {labels.shape}")
        if labels.shape[0] != candidate_ids.shape[0]:
            raise ValueError(f"Candidate identity mismatch in {array_path}")
        if labels.shape[1] != len(label_names) or not np.isfinite(labels).all():
            raise ValueError(f"Invalid label matrix in {array_path}")
        if int(group["candidate_count"]) != labels.shape[0]:
            raise ValueError(f"Candidate count mismatch in {array_path}")

        coordination_valid = labels[:, coordination_index].astype(bool)
        task_success = labels[:, success_index].astype(bool)
        baseline_coordination_valid = bool(coordination_valid[0])
        baseline_task_success = bool(task_success[0])
        row = {
            "group_id": str(group["group_id"]),
            "task": str(group["task"]),
            "environment_seed": int(group["seed"]),
            "decision_index": _decision_index(group),
            "candidate_count": int(labels.shape[0]),
            "baseline_candidate_id": str(candidate_ids[0]),
            "coordination_candidate_sufficient": bool(coordination_valid.any()),
            "task_success_candidate_sufficient": bool(task_success.any()),
            "coordination_oracle_headroom": bool(
                not baseline_coordination_valid and coordination_valid.any()
            ),
            "task_success_oracle_headroom": bool(
                not baseline_task_success and task_success.any()
            ),
            "baseline_coordination_valid": baseline_coordination_valid,
            "baseline_task_success": baseline_task_success,
        }
        group_rows.append(row)
        by_cluster[
            f"{row['task']}:seed-{row['environment_seed']}"
        ].append(row)
        candidate_total += int(labels.shape[0])

    cluster_rows = []
    for cluster_id in sorted(by_cluster):
        rows = by_cluster[cluster_id]
        cluster_rows.append(
            {
                "task_seed": cluster_id,
                "task": rows[0]["task"],
                "environment_seed": rows[0]["environment_seed"],
                "group_count": len(rows),
                "candidate_count": sum(row["candidate_count"] for row in rows),
                "coordination_candidate_sufficient": any(
                    row["coordination_candidate_sufficient"] for row in rows
                ),
                "task_success_candidate_sufficient": any(
                    row["task_success_candidate_sufficient"] for row in rows
                ),
                "coordination_oracle_headroom": any(
                    row["coordination_oracle_headroom"] for row in rows
                ),
                "task_success_oracle_headroom": any(
                    row["task_success_oracle_headroom"] for row in rows
                ),
            }
        )

    def count(rows: list[Mapping[str, Any]], key: str) -> int:
        return sum(bool(row[key]) for row in rows)

    by_task = {}
    for task in sorted({str(row["task"]) for row in cluster_rows}):
        members = [row for row in cluster_rows if row["task"] == task]
        by_task[task] = {
            "task_seed_count": len(members),
            "coordination_candidate_sufficient_count": count(
                members, "coordination_candidate_sufficient"
            ),
            "task_success_candidate_sufficient_count": count(
                members, "task_success_candidate_sufficient"
            ),
            "coordination_oracle_headroom_count": count(
                members, "coordination_oracle_headroom"
            ),
            "task_success_oracle_headroom_count": count(
                members, "task_success_oracle_headroom"
            ),
        }

    cluster_count = len(cluster_rows)
    group_count = len(group_rows)
    stage_counts = {
        "task_seed": {
            "denominator": cluster_count,
            "coordination_candidate_sufficient_count": count(
                cluster_rows, "coordination_candidate_sufficient"
            ),
            "task_success_candidate_sufficient_count": count(
                cluster_rows, "task_success_candidate_sufficient"
            ),
            "coordination_oracle_headroom_count": count(
                cluster_rows, "coordination_oracle_headroom"
            ),
            "task_success_oracle_headroom_count": count(
                cluster_rows, "task_success_oracle_headroom"
            ),
        },
        "group": {
            "denominator": group_count,
            "coordination_candidate_sufficient_count": count(
                group_rows, "coordination_candidate_sufficient"
            ),
            "task_success_candidate_sufficient_count": count(
                group_rows, "task_success_candidate_sufficient"
            ),
            "coordination_oracle_headroom_count": count(
                group_rows, "coordination_oracle_headroom"
            ),
            "task_success_oracle_headroom_count": count(
                group_rows, "task_success_oracle_headroom"
            ),
        },
    }
    for unit in stage_counts.values():
        denominator = int(unit["denominator"])
        for key, value in list(unit.items()):
            if key.endswith("_count"):
                unit[key.removesuffix("_count") + "_rate"] = _rate(
                    int(value), denominator
                )

    return {
        "dataset": str(root),
        "group_count": group_count,
        "task_seed_count": cluster_count,
        "candidate_count": candidate_total,
        "stage_counts": stage_counts,
        "by_task": by_task,
        "task_seed_rows": cluster_rows,
        "group_rows": group_rows,
    }
