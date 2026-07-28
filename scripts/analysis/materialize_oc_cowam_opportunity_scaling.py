#!/usr/bin/env python3
"""Freeze the OC-CoWAM K=4/8/16 opportunity-scaling protocol and matrix."""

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--matrix-tsv", type=Path, required=True)
    args = parser.parse_args()

    authority_path = args.authority.expanduser().resolve()
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    source_path = _resolve(authority["source_protocol"])
    screen_path = _resolve(authority["source_screen_aggregate"])
    confirmation_path = _resolve(authority["source_confirmation_aggregate"])
    source = _read_verified(
        source_path,
        authority["source_protocol_sha256"],
        label="source protocol",
    )
    screen = _read_verified(
        screen_path,
        authority["source_screen_aggregate_sha256"],
        label="source screen aggregate",
    )
    confirmation = _read_verified(
        confirmation_path,
        authority["source_confirmation_aggregate_sha256"],
        label="source confirmation aggregate",
    )
    if not screen.get("ok") or not confirmation.get("ok"):
        raise ValueError("Opportunity scaling requires completed source audits")
    if screen.get("heldout_accessed") is not False:
        raise ValueError("Source screen accessed heldout data")
    if confirmation.get("heldout_accessed") is not False:
        raise ValueError("Source confirmation accessed heldout data")
    if authority["paper_claim_boundary"]["heldout_access_allowed"] is not False:
        raise ValueError("Opportunity scaling must keep heldout access disabled")

    candidate_counts = tuple(int(value) for value in authority["candidate_counts"])
    if candidate_counts != tuple(sorted(set(candidate_counts))):
        raise ValueError("candidate_counts must be unique and increasing")
    if candidate_counts != (4, 8, 16):
        raise ValueError("The frozen scaling comparison must be K=4/8/16")
    if int(authority["primary_candidate_count"]) != candidate_counts[-1]:
        raise ValueError("Primary candidate count must be the maximum nested prefix")

    protocol = copy.deepcopy(source)
    protocol["framework_id"] = "Learned-CoWAM-v0.4-OC-opportunity-scaling-v0.1"
    protocol["framework_status"] = "oc-cowam-opportunity-scaling-frozen"
    protocol["proposers"]["xwam"]["sample_count"] = candidate_counts[-1]
    protocol["seed_protocol"]["discovery"] = {
        "count_per_task": int(authority["count_per_task"]),
        "seed_start_by_task": {
            task: int(seed)
            for task, seed in authority["seed_start_by_task"].items()
        },
    }
    protocol["opportunity_scaling"] = {
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "confirmation_tasks": list(authority["confirmation_tasks"]),
        "candidate_counts": list(candidate_counts),
        "primary_candidate_count": int(authority["primary_candidate_count"]),
        "candidate_pool": copy.deepcopy(authority["candidate_pool"]),
        "evaluation": copy.deepcopy(authority["evaluation"]),
        "primary_gates": copy.deepcopy(authority["primary_gates"]),
        "statistics": copy.deepcopy(authority["statistics"]),
        "visualization": copy.deepcopy(authority["visualization"]),
        "paper_claim_boundary": copy.deepcopy(authority["paper_claim_boundary"]),
        "source_screen_aggregate": str(screen_path),
        "source_screen_aggregate_sha256": _sha256(screen_path),
        "source_confirmation_aggregate": str(confirmation_path),
        "source_confirmation_aggregate_sha256": _sha256(confirmation_path),
        "development_only": True,
        "heldout_accessed": False,
    }
    validate_protocol(protocol)

    discovery = assignments(protocol, "discovery")
    confirmation_tasks = set(authority["confirmation_tasks"])
    matrix_rows = [
        {"task": item.task, "seed": int(item.seed)}
        for item in discovery
        if item.task in confirmation_tasks
    ]
    expected = len(confirmation_tasks) * int(authority["count_per_task"])
    if len(matrix_rows) != expected:
        raise ValueError("Opportunity-scaling matrix has the wrong assignment count")
    if any(
        row["task"] in source["task_portfolio"]["verifier_heldout"]
        for row in matrix_rows
    ):
        raise ValueError("Opportunity-scaling matrix includes a heldout task")

    protocol_path = args.protocol.expanduser().resolve()
    _write_json(protocol_path, protocol)
    matrix = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "candidate_counts": list(candidate_counts),
        "primary_candidate_count": candidate_counts[-1],
        "assignments": matrix_rows,
        "assignment_count": len(matrix_rows),
        "selection_rule": "all preregistered task-seed assignments; no outcome filtering",
        "oracle_outcomes_consumed": False,
        "development_only": True,
        "heldout_accessed": False,
    }
    matrix_path = args.matrix.expanduser().resolve()
    _write_json(matrix_path, matrix)
    tsv_path = args.matrix_tsv.expanduser().resolve()
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path.write_text(
        "".join(f"{row['task']}\t{row['seed']}\n" for row in matrix_rows),
        encoding="utf-8",
    )
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "matrix": str(matrix_path),
        "matrix_sha256": _sha256(matrix_path),
        "matrix_tsv": str(tsv_path),
        "matrix_tsv_sha256": _sha256(tsv_path),
        "source_protocol": str(source_path),
        "source_protocol_sha256": _sha256(source_path),
        "assignment_count": len(matrix_rows),
        "candidate_counts": list(candidate_counts),
        "oracle_requests_before_freeze": 0,
        "model_requests_before_freeze": 0,
        "heldout_accessed": False,
        "ok": True,
    }
    _write_json(args.freeze.expanduser().resolve(), freeze)
    print(json.dumps(freeze, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
