#!/usr/bin/env python3
"""Freeze the E9-A common-carrier phase-map protocol and matrix."""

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


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_verified(path: Path, expected: str, *, label: str) -> dict[str, Any]:
    if not path.is_file() or _sha256(path) != expected:
        raise ValueError(f"{label} is missing or changed: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_phase_map_authority(
    *,
    authority_path: Path,
    protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    source_path = _resolve(authority["source_protocol"])
    scaling_path = _resolve(authority["source_scaling_aggregate"])
    source = _read_verified(
        source_path,
        authority["source_protocol_sha256"],
        label="source protocol",
    )
    scaling = _read_verified(
        scaling_path,
        authority["source_scaling_aggregate_sha256"],
        label="source E8 aggregate",
    )
    if not scaling.get("engineering_complete"):
        raise ValueError("E9 requires the complete E8 engineering audit")
    if scaling.get("heldout_accessed") is not False:
        raise ValueError("E8 aggregate accessed heldout data")

    phase = authority["phase_map"]
    development_tasks = tuple(str(task) for task in authority["development_tasks"])
    if set(development_tasks) != set(source["task_portfolio"]["development"]):
        raise ValueError("E9-A must cover the complete frozen development portfolio")
    if int(phase["candidate_count"]) != 4:
        raise ValueError("E9-A requires the frozen K=4 candidate pool")
    if int(phase["maximum_replans"]) != 4:
        raise ValueError("E9-A requires exactly four possible decision stages")
    if phase["carrier_branch"] != "xwam_top1":
        raise ValueError("E9-A state distribution must use the Policy Top-1 carrier")
    if phase["selector_choices_control_carrier"] is not False:
        raise ValueError("E9-A selector choices may not control the carrier")
    if authority["paper_claim_boundary"]["heldout_access_allowed"] is not False:
        raise ValueError("E9 must keep heldout access disabled")

    protocol = copy.deepcopy(source)
    protocol["framework_id"] = "Learned-CoWAM-v0.4-OC-phase-map-v0.1"
    protocol["framework_status"] = "oc-cowam-phase-map-frozen"
    protocol["proposers"]["xwam"]["sample_count"] = int(phase["candidate_count"])
    protocol["runtime"]["replan_steps"] = int(phase["replan_steps"])
    protocol["runtime"]["max_branch_steps_by_split"]["discovery"] = int(
        phase["maximum_executed_steps"]
    )
    protocol["runtime"]["media"]["crf"] = int(authority["visualization"]["crf"])
    protocol["seed_protocol"]["discovery"] = {
        "count_per_task": int(phase["count_per_task"]),
        "seed_start_by_task": {
            task: int(seed) for task, seed in phase["seed_start_by_task"].items()
        },
    }
    protocol["phase_map"] = {
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "development_tasks": list(development_tasks),
        "count_per_task": int(phase["count_per_task"]),
        "maximum_replans": int(phase["maximum_replans"]),
        "candidate_count": int(phase["candidate_count"]),
        "carrier_branch": str(phase["carrier_branch"]),
        "selectors": list(phase["selectors"]),
        "freeze_all_non_oracle_decisions_before_oracle": bool(
            phase["freeze_all_non_oracle_decisions_before_oracle"]
        ),
        "one_oracle_batch_per_replan": bool(phase["one_oracle_batch_per_replan"]),
        "selector_choices_control_carrier": False,
        "simulator_restore_required": bool(phase["simulator_restore_required"]),
        "hard_wall_seconds_per_case": int(phase["hard_wall_seconds_per_case"]),
        "release_gates": copy.deepcopy(authority["phase_map_release_gates"]),
        "task_selection": {
            "selected_task_count": int(
                authority["closed_loop_confirmation"]["selected_task_count"]
            ),
            "tie_break_order": list(authority["task_tie_break_order"]),
            "allowed_inputs": [
                "union_opportunity_count",
                "opportunity_cluster_count",
                "task_success_rescue_opportunity_count",
                "engineering_completeness",
            ],
            "prohibited_inputs": [
                "oc_cowam_performance",
                "future_consensus_performance",
                "visual_quality",
            ],
        },
        "statistics": copy.deepcopy(authority["statistics"]),
        "visualization": copy.deepcopy(authority["visualization"]),
        "paper_claim_boundary": copy.deepcopy(authority["paper_claim_boundary"]),
        "source_scaling_aggregate": str(scaling_path),
        "source_scaling_aggregate_sha256": _sha256(scaling_path),
        "development_only": True,
        "heldout_accessed": False,
    }
    validate_protocol(protocol)

    matrix_rows = [
        {"task": item.task, "seed": int(item.seed)}
        for item in assignments(protocol, "discovery")
        if item.task in development_tasks
    ]
    expected = len(development_tasks) * int(phase["count_per_task"])
    if len(matrix_rows) != expected:
        raise ValueError("E9-A matrix has the wrong assignment count")
    if any(
        row["task"] in source["task_portfolio"]["verifier_heldout"]
        for row in matrix_rows
    ):
        raise ValueError("E9-A matrix includes a verifier-heldout task")

    matrix = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "stage": "E9-A-common-carrier-phase-map",
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(protocol_path),
        "candidate_count": int(phase["candidate_count"]),
        "maximum_replans": int(phase["maximum_replans"]),
        "carrier_branch": str(phase["carrier_branch"]),
        "assignments": matrix_rows,
        "assignment_count": len(matrix_rows),
        "release_gates": copy.deepcopy(authority["phase_map_release_gates"]),
        "task_selection": copy.deepcopy(protocol["phase_map"]["task_selection"]),
        "oracle_outcomes_consumed": False,
        "model_requests_before_freeze": 0,
        "development_only": True,
        "heldout_accessed": False,
    }
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "stage": "E9-A-common-carrier-phase-map",
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "source_protocol": str(source_path),
        "source_protocol_sha256": _sha256(source_path),
        "source_scaling_aggregate": str(scaling_path),
        "source_scaling_aggregate_sha256": _sha256(scaling_path),
        "assignment_count": len(matrix_rows),
        "candidate_count": int(phase["candidate_count"]),
        "maximum_replans": int(phase["maximum_replans"]),
        "oracle_requests_before_freeze": 0,
        "model_requests_before_freeze": 0,
        "heldout_accessed": False,
        "ok": True,
    }
    return protocol, matrix, freeze


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--matrix-tsv", type=Path, required=True)
    args = parser.parse_args()

    authority_path = args.authority.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    matrix_path = args.matrix.expanduser().resolve()
    freeze_path = args.freeze.expanduser().resolve()
    matrix_tsv_path = args.matrix_tsv.expanduser().resolve()
    protocol, matrix, freeze = build_phase_map_authority(
        authority_path=authority_path,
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
