#!/usr/bin/env python3
"""Freeze E9-B from the completed E9-A headroom aggregate."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.protocol import assignments, validate_protocol  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_confirmation_authority(
    *,
    authority_path: Path,
    phase_protocol_path: Path,
    phase_matrix_path: Path,
    phase_aggregate_path: Path,
    protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    phase_protocol = json.loads(phase_protocol_path.read_text(encoding="utf-8"))
    phase_matrix = json.loads(phase_matrix_path.read_text(encoding="utf-8"))
    aggregate = json.loads(phase_aggregate_path.read_text(encoding="utf-8"))
    if phase_protocol["phase_map"]["authority_sha256"] != _sha256(authority_path):
        raise ValueError("E9 authority changed after E9-A freeze")
    if phase_matrix["protocol_sha256"] != _sha256(phase_protocol_path):
        raise ValueError("E9-A protocol no longer matches its matrix")
    if not aggregate.get("engineering_complete"):
        raise ValueError("E9-B requires complete E9-A engineering evidence")
    if not aggregate["release_gate"]["passed"]:
        raise ValueError("E9-A release gate did not authorize E9-B")
    if aggregate.get("heldout_accessed") is not False:
        raise ValueError("E9-A aggregate accessed heldout data")

    confirmation = authority["closed_loop_confirmation"]
    selected_tasks = tuple(str(task) for task in aggregate["selected_confirmation_tasks"])
    if len(selected_tasks) != int(confirmation["selected_task_count"]):
        raise ValueError("E9-A selected the wrong number of confirmation tasks")
    if not set(selected_tasks) <= set(authority["development_tasks"]):
        raise ValueError("E9-B selected a task outside the development portfolio")
    if aggregate["task_selection_inputs"] != [
        "union_opportunity_count",
        "opportunity_cluster_count",
        "task_success_rescue_opportunity_count",
        "engineering_completeness",
    ]:
        raise ValueError("E9-A task selection consumed a prohibited input")

    protocol = copy.deepcopy(phase_protocol)
    protocol["framework_id"] = "Learned-CoWAM-v0.4-OC-closed-loop-confirmation-v0.1"
    protocol["framework_status"] = "oc-cowam-closed-loop-confirmation-frozen"
    protocol.pop("phase_map", None)
    protocol["proposers"]["xwam"]["sample_count"] = int(
        confirmation["candidate_count"]
    )
    protocol["runtime"]["replan_steps"] = int(confirmation["replan_steps"])
    protocol["runtime"]["max_branch_steps_by_split"]["evaluation"] = int(
        confirmation["maximum_executed_steps"]
    )
    protocol["runtime"]["max_branch_steps_by_split"]["smoke"] = int(
        confirmation["maximum_executed_steps"]
    )
    protocol["runtime"]["media"]["crf"] = int(authority["visualization"]["crf"])
    protocol["seed_protocol"]["evaluation"] = {
        "count_per_task": int(confirmation["count_per_task"]),
        "seed_start_by_task": {
            task: int(seed)
            for task, seed in confirmation["seed_start_by_task"].items()
        },
    }
    protocol["closed_loop_confirmation"] = {
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "selected_tasks": list(selected_tasks),
        "task_selection": {
            task: copy.deepcopy(aggregate["task_headroom"][task])
            for task in selected_tasks
        },
        "task_selection_inputs": list(aggregate["task_selection_inputs"]),
        "count_per_task": int(confirmation["count_per_task"]),
        "candidate_count": int(confirmation["candidate_count"]),
        "branches": list(confirmation["branches"]),
        "maximum_executed_steps": int(confirmation["maximum_executed_steps"]),
        "positive_gates": copy.deepcopy(authority["closed_loop_positive_gates"]),
        "statistics": copy.deepcopy(authority["statistics"]),
        "visualization": copy.deepcopy(authority["visualization"]),
        "paper_claim_boundary": copy.deepcopy(authority["paper_claim_boundary"]),
        "source_phase_protocol": str(phase_protocol_path),
        "source_phase_protocol_sha256": _sha256(phase_protocol_path),
        "source_phase_matrix": str(phase_matrix_path),
        "source_phase_matrix_sha256": _sha256(phase_matrix_path),
        "source_phase_aggregate": str(phase_aggregate_path),
        "source_phase_aggregate_sha256": _sha256(phase_aggregate_path),
        "development_only": True,
        "heldout_accessed": False,
    }
    validate_protocol(protocol)

    matrix_rows = [
        {"task": item.task, "seed": int(item.seed)}
        for item in assignments(protocol, "evaluation")
        if item.task in selected_tasks
    ]
    expected = len(selected_tasks) * int(confirmation["count_per_task"])
    if len(matrix_rows) != expected:
        raise ValueError("E9-B matrix has the wrong assignment count")
    if any(
        row["task"] in protocol["task_portfolio"]["verifier_heldout"]
        for row in matrix_rows
    ):
        raise ValueError("E9-B matrix includes a verifier-heldout task")

    matrix = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "stage": "E9-B-new-seed-closed-loop-confirmation",
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(protocol_path),
        "selected_tasks": list(selected_tasks),
        "task_selection": copy.deepcopy(
            protocol["closed_loop_confirmation"]["task_selection"]
        ),
        "task_selection_inputs": list(aggregate["task_selection_inputs"]),
        "branches": list(confirmation["branches"]),
        "candidate_count": int(confirmation["candidate_count"]),
        "assignments": matrix_rows,
        "assignment_count": len(matrix_rows),
        "positive_gates": copy.deepcopy(authority["closed_loop_positive_gates"]),
        "source_phase_aggregate": str(phase_aggregate_path),
        "source_phase_aggregate_sha256": _sha256(phase_aggregate_path),
        "model_requests_before_freeze": 0,
        "oracle_requests_before_freeze": 0,
        "heldout_accessed": False,
    }
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "stage": "E9-B-new-seed-closed-loop-confirmation",
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "selected_tasks": list(selected_tasks),
        "assignment_count": len(matrix_rows),
        "branches": list(confirmation["branches"]),
        "candidate_count": int(confirmation["candidate_count"]),
        "source_phase_aggregate": str(phase_aggregate_path),
        "source_phase_aggregate_sha256": _sha256(phase_aggregate_path),
        "model_requests_before_freeze": 0,
        "oracle_requests_before_freeze": 0,
        "heldout_accessed": False,
        "ok": True,
    }
    return protocol, matrix, freeze


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--phase-protocol", type=Path, required=True)
    parser.add_argument("--phase-matrix", type=Path, required=True)
    parser.add_argument("--phase-aggregate", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--matrix-tsv", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()

    authority_path = args.authority.expanduser().resolve()
    phase_protocol_path = args.phase_protocol.expanduser().resolve()
    phase_matrix_path = args.phase_matrix.expanduser().resolve()
    phase_aggregate_path = args.phase_aggregate.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    matrix_path = args.matrix.expanduser().resolve()
    matrix_tsv_path = args.matrix_tsv.expanduser().resolve()
    freeze_path = args.freeze.expanduser().resolve()
    protocol, matrix, freeze = build_confirmation_authority(
        authority_path=authority_path,
        phase_protocol_path=phase_protocol_path,
        phase_matrix_path=phase_matrix_path,
        phase_aggregate_path=phase_aggregate_path,
        protocol_path=protocol_path,
    )
    _write_json(protocol_path, protocol)
    matrix["protocol_sha256"] = _sha256(protocol_path)
    _write_json(matrix_path, matrix)
    matrix_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_tsv_path.write_text(
        "".join(f"{row['task']}\t{row['seed']}\n" for row in matrix["assignments"]),
        encoding="utf-8",
    )
    freeze.update(
        {
            "protocol": str(protocol_path),
            "protocol_sha256": _sha256(protocol_path),
            "matrix": str(matrix_path),
            "matrix_sha256": _sha256(matrix_path),
            "matrix_tsv": str(matrix_tsv_path),
            "matrix_tsv_sha256": _sha256(matrix_tsv_path),
        }
    )
    _write_json(freeze_path, freeze)
    print(json.dumps(freeze, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
