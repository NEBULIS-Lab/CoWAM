#!/usr/bin/env python3
"""Freeze the first expert-only eligible E11 seeds into the formal matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _launch_manifest(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {
        key: value
        for line in path.read_text(encoding="utf-8").splitlines()
        if "=" in line
        for key, value in (line.split("=", 1),)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument(
        "--expert-protocol",
        type=Path,
        help=(
            "Protocol used for expert-only eligibility. Defaults to --protocol; "
            "set this only for a preregistered eligibility reuse."
        ),
    )
    parser.add_argument("--expert-runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol_path = args.protocol.expanduser().resolve()
    expert_protocol_path = (
        args.expert_protocol.expanduser().resolve()
        if args.expert_protocol
        else protocol_path
    )
    expert_root = args.expert_runs_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expert_protocol_sha256 = _digest(expert_protocol_path)
    search = protocol["formal_seed_search"]
    required = int(search["required_expert_successes_per_task"])
    assignments = []
    attempts = []
    for task in protocol["tasks"]:
        start = int(search["seed_start_by_task"][task])
        maximum = int(search["maximum_attempts_per_task"])
        eligible = []
        for path in sorted(expert_root.glob(f"{task}__seed-*/metrics.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            launch_path = path.with_name("launch_manifest.txt")
            launch = _launch_manifest(launch_path)
            seed = int(payload["seed"])
            if not start <= seed < start + maximum:
                continue
            row = {
                "task": task,
                "seed": seed,
                "path": str(path),
                "expert_only": bool(payload.get("expert_only")),
                "expert_success": bool(payload.get("expert_success")),
                "target_boundary_reached": bool(
                    payload.get("target_boundary_reached")
                ),
                "full_evaluation_absent": payload.get("full_evaluation") is None,
                "launch_manifest": str(launch_path),
                "expert_protocol_sha256": launch.get("e11_protocol_sha256"),
                "expert_protocol_matches": (
                    launch.get("e11_protocol_sha256")
                    == expert_protocol_sha256
                ),
            }
            attempts.append(row)
            if all(
                (
                    row["expert_only"],
                    row["expert_success"],
                    row["target_boundary_reached"],
                    row["full_evaluation_absent"],
                    row["expert_protocol_matches"],
                )
            ):
                eligible.append(seed)
        eligible = sorted(set(eligible))
        if len(eligible) < required:
            raise RuntimeError(
                f"{task} has {len(eligible)}/{required} expert-only eligible seeds"
            )
        for seed in eligible[:required]:
            assignments.append(
                {
                    "assignment_index": len(assignments),
                    "task": task,
                    "seed": seed,
                    "decision_index": int(
                        protocol["decision_index_by_task"][task]
                    ),
                    "split_role": "formal_controlled",
                }
            )
    matrix = {
        "schema_version": "0.1.0",
        "experiment_id": protocol["experiment_id"],
        "protocol_path": str(protocol_path),
        "protocol_sha256": _digest(protocol_path),
        "expert_protocol_path": str(expert_protocol_path),
        "expert_protocol_sha256": expert_protocol_sha256,
        "selection_rule": (
            "first ascending expert-only successful seeds with matching launch "
            "protocol; no X-WAM, learned score, or Oracle candidate labels accessed"
        ),
        "assignments": assignments,
        "expert_attempt_audit": attempts,
        "heldout_accessed": False,
    }
    _write(output, matrix)
    freeze = {
        "schema_version": "0.1.0",
        "formal_matrix_path": str(output),
        "formal_matrix_sha256": _digest(output),
        "protocol_sha256": _digest(protocol_path),
        "assignment_count": len(assignments),
        "task_count": len(set(item["task"] for item in assignments)),
        "oracle_accessed_for_assignment": False,
    }
    _write(output.with_name("formal_matrix_freeze.json"), freeze)
    print(json.dumps(freeze, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
