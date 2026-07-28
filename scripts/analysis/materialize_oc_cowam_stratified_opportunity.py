#!/usr/bin/env python3
"""Materialize and hash the E11 controlled opportunity preflight protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[2]
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    allowed_statuses = {
        "preflight_frozen_before_oracle",
        "preflight_refrozen_after_engineering_smoke_before_formal",
    }
    if protocol.get("protocol_status") not in allowed_statuses:
        raise ValueError("E11 materializer only accepts a frozen preflight protocol")
    source_protocol = (repository_root / protocol["source_protocol"]).resolve()
    if not source_protocol.is_file():
        raise FileNotFoundError(source_protocol)
    assignments = [
        {
            "assignment_index": index,
            "task": str(item["task"]),
            "seed": int(item["seed"]),
            "decision_index": int(item["decision_index"]),
            "split_role": "preflight",
        }
        for index, item in enumerate(protocol["preflight_assignments"])
    ]
    if len(assignments) != 2 or len(
        {(item["task"], item["seed"]) for item in assignments}
    ) != len(assignments):
        raise ValueError("E11 preflight requires two unique task-seed assignments")

    materialized_protocol = {
        **protocol,
        "materialized_from": str(config_path),
        "materialized_from_sha256": _digest(config_path),
        "source_protocol": str(source_protocol),
        "source_protocol_sha256": _digest(source_protocol),
    }
    protocol_path = output_root / "protocol.json"
    matrix_path = output_root / "preflight_matrix.json"
    _write(protocol_path, materialized_protocol)
    _write(
        matrix_path,
        {
            "schema_version": "0.1.0",
            "experiment_id": protocol["experiment_id"],
            "matrix_role": "engineering_preflight",
            "assignments": assignments,
            "heldout_accessed": False,
        },
    )
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": protocol["experiment_id"],
        "protocol_path": str(protocol_path),
        "protocol_sha256": _digest(protocol_path),
        "preflight_matrix_path": str(matrix_path),
        "preflight_matrix_sha256": _digest(matrix_path),
        "source_protocol_path": str(source_protocol),
        "source_protocol_sha256": _digest(source_protocol),
        "implementation_freeze_required_after_smoke": True,
        "prior_version_engineering_oracle_accessed": bool(
            protocol.get("prior_version_engineering_oracle_accessed", False)
        ),
        "formal_oracle_accessed": False,
    }
    _write(output_root / "protocol_freeze.json", freeze)
    print(json.dumps(freeze, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
