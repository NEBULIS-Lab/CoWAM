#!/usr/bin/env python3
"""Freeze the E10-A guidance-expanded common-carrier protocol and matrix."""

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

from cowam.guided_xwam import validate_cfg_schedule  # noqa: E402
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


def build_guided_headroom_authority(
    *,
    authority_path: Path,
    protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    source_path = _resolve(authority["source_protocol"])
    e9_path = _resolve(authority["source_e9_aggregate"])
    guidance_design_path = _resolve(authority["source_independent_guidance_design"])
    source = _read_verified(
        source_path,
        authority["source_protocol_sha256"],
        label="source protocol",
    )
    e9 = _read_verified(
        e9_path,
        authority["source_e9_aggregate_sha256"],
        label="source E9 aggregate",
    )
    _read_verified(
        guidance_design_path,
        authority["source_independent_guidance_design_sha256"],
        label="independent guidance design",
    )
    if not e9.get("engineering_complete"):
        raise ValueError("E10 requires the complete E9 engineering audit")
    if e9.get("release_gate", {}).get("passed") is not False:
        raise ValueError("E10 is authorized only by the failed E9 headroom gate")
    if e9.get("opportunities", {}).get("union_count") != 0:
        raise ValueError("E10 source E9 aggregate no longer has zero headroom")
    if e9.get("heldout_accessed") is not False:
        raise ValueError("E9 aggregate accessed heldout data")

    guided = authority["guided_headroom"]
    development_tasks = tuple(str(task) for task in authority["development_tasks"])
    if set(development_tasks) != set(source["task_portfolio"]["development"]):
        raise ValueError("E10-A must cover the complete development portfolio")
    candidate_counts = tuple(int(value) for value in guided["candidate_counts"])
    if candidate_counts != (4, 8):
        raise ValueError("E10-A requires exact K4/K8 nested pools")
    initial_count = int(guided["initial_candidate_count"])
    expanded_count = int(guided["expanded_candidate_count"])
    if (initial_count, expanded_count) != candidate_counts:
        raise ValueError("E10-A candidate counts are inconsistent")
    cfg_schedule = validate_cfg_schedule(
        guided["cfg_schedule"],
        initial_count=initial_count,
        expanded_count=expanded_count,
    )
    if tuple(cfg_schedule) != (0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 4.0):
        raise ValueError("E10-A guidance schedule must remain frozen")
    if int(guided["maximum_replans"]) != 4:
        raise ValueError("E10-A requires exactly four possible decision stages")
    if guided["carrier_branch"] != "xwam_top1":
        raise ValueError("E10-A state distribution must use Policy Top-1")
    if guided["selector_choices_control_carrier"] is not False:
        raise ValueError("E10-A selectors may not control the carrier")
    if authority["paper_claim_boundary"]["heldout_access_allowed"] is not False:
        raise ValueError("E10 must keep heldout access disabled")

    protocol = copy.deepcopy(source)
    protocol.pop("phase_map", None)
    protocol["framework_id"] = "Learned-CoWAM-v0.5-guided-headroom-v0.1"
    protocol["framework_status"] = "oc-cowam-guided-headroom-frozen"
    protocol["proposers"]["xwam"]["sample_count"] = expanded_count
    protocol["runtime"]["replan_steps"] = int(guided["replan_steps"])
    protocol["runtime"]["max_branch_steps_by_split"]["discovery"] = int(
        guided["maximum_executed_steps"]
    )
    protocol["runtime"]["media"]["crf"] = int(authority["visualization"]["crf"])
    protocol["seed_protocol"]["discovery"] = {
        "count_per_task": int(guided["count_per_task"]),
        "seed_start_by_task": {
            task: int(seed)
            for task, seed in guided["seed_start_by_task"].items()
        },
    }
    protocol["guided_headroom"] = {
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "development_tasks": list(development_tasks),
        "count_per_task": int(guided["count_per_task"]),
        "maximum_replans": int(guided["maximum_replans"]),
        "candidate_counts": list(candidate_counts),
        "initial_candidate_count": initial_count,
        "expanded_candidate_count": expanded_count,
        "cfg_schedule": list(cfg_schedule),
        "extra_seed_namespace_start": int(
            guided["extra_seed_namespace_start"]
        ),
        "initial_seed_schedule": str(guided["initial_seed_schedule"]),
        "extra_seed_schedule": str(guided["extra_seed_schedule"]),
        "carrier_branch": str(guided["carrier_branch"]),
        "selectors": list(guided["selectors"]),
        "strict_extra_utility_floor": float(
            guided["strict_extra_utility_floor"]
        ),
        "strict_extra_score_margin": float(
            guided["strict_extra_score_margin"]
        ),
        "minimum_material_progress_delta": float(
            guided["minimum_material_progress_delta"]
        ),
        "freeze_all_non_oracle_decisions_before_oracle": bool(
            guided["freeze_all_non_oracle_decisions_before_oracle"]
        ),
        "one_oracle_batch_per_replan": bool(
            guided["one_oracle_batch_per_replan"]
        ),
        "selector_choices_control_carrier": False,
        "simulator_restore_required": bool(
            guided["simulator_restore_required"]
        ),
        "eager_guided_generation_for_development_audit": bool(
            guided["eager_guided_generation_for_development_audit"]
        ),
        "hard_wall_seconds_per_case": int(guided["hard_wall_seconds_per_case"]),
        "release_gates": copy.deepcopy(
            authority["guided_headroom_release_gates"]
        ),
        "conditional_closed_loop_confirmation": copy.deepcopy(
            authority["conditional_closed_loop_confirmation"]
        ),
        "statistics": copy.deepcopy(authority["statistics"]),
        "visualization": copy.deepcopy(authority["visualization"]),
        "paper_claim_boundary": copy.deepcopy(authority["paper_claim_boundary"]),
        "source_e9_aggregate": str(e9_path),
        "source_e9_aggregate_sha256": _sha256(e9_path),
        "source_independent_guidance_design": str(guidance_design_path),
        "source_independent_guidance_design_sha256": _sha256(
            guidance_design_path
        ),
        "development_only": True,
        "heldout_accessed": False,
    }
    validate_protocol(protocol)

    matrix_rows = [
        {"task": item.task, "seed": int(item.seed)}
        for item in assignments(protocol, "discovery")
        if item.task in development_tasks
    ]
    expected = len(development_tasks) * int(guided["count_per_task"])
    if len(matrix_rows) != expected:
        raise ValueError("E10-A matrix has the wrong assignment count")
    if any(
        row["task"] in source["task_portfolio"]["verifier_heldout"]
        for row in matrix_rows
    ):
        raise ValueError("E10-A matrix includes a verifier-heldout task")

    matrix = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "stage": "E10-A-guided-common-carrier-headroom",
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(protocol_path),
        "candidate_counts": list(candidate_counts),
        "cfg_schedule": list(cfg_schedule),
        "maximum_replans": int(guided["maximum_replans"]),
        "carrier_branch": str(guided["carrier_branch"]),
        "assignments": matrix_rows,
        "assignment_count": len(matrix_rows),
        "release_gates": copy.deepcopy(
            authority["guided_headroom_release_gates"]
        ),
        "oracle_outcomes_consumed": False,
        "model_requests_before_freeze": 0,
        "development_only": True,
        "heldout_accessed": False,
    }
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "stage": "E10-A-guided-common-carrier-headroom",
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "source_protocol": str(source_path),
        "source_protocol_sha256": _sha256(source_path),
        "source_e9_aggregate": str(e9_path),
        "source_e9_aggregate_sha256": _sha256(e9_path),
        "assignment_count": len(matrix_rows),
        "candidate_counts": list(candidate_counts),
        "cfg_schedule": list(cfg_schedule),
        "maximum_replans": int(guided["maximum_replans"]),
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
    protocol, matrix, freeze = build_guided_headroom_authority(
        authority_path=authority_path,
        protocol_path=protocol_path,
    )
    _write_json(protocol_path, protocol)
    matrix["protocol_sha256"] = _sha256(protocol_path)
    _write_json(matrix_path, matrix)
    matrix_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_tsv_path.write_text(
        "".join(
            f"{row['task']}\t{row['seed']}\n"
            for row in matrix["assignments"]
        ),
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
