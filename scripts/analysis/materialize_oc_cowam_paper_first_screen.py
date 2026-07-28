#!/usr/bin/env python3
"""Materialize the paper-first OC-CoWAM intervention-screen protocol."""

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

from cowam.protocol import validate_protocol  # noqa: E402


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _verify(path: Path, expected: str, *, label: str) -> dict[str, Any]:
    if not path.is_file() or _sha256(path) != expected:
        raise ValueError(f"{label} is missing or changed: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()

    authority_path = args.authority.expanduser().resolve()
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    source_path = _resolve(authority["source_protocol"])
    parity_path = _resolve(authority["adoption_parity"])
    stop_path = _resolve(authority["runtime_stop_audit"])
    source = _verify(
        source_path,
        authority["source_protocol_sha256"],
        label="source protocol",
    )
    parity = _verify(
        parity_path,
        authority["adoption_parity_sha256"],
        label="adoption parity",
    )
    stop = _verify(
        stop_path,
        authority["runtime_stop_audit_sha256"],
        label="runtime stop audit",
    )
    if (
        parity.get("ok") is not True
        or parity.get("heldout_accessed") is not False
        or stop.get("ok") is not True
        or stop.get("heldout_accessed") is not False
    ):
        raise ValueError("Paper-first screen inputs are not eligible")
    if authority.get("heldout_access_allowed") is not False:
        raise ValueError("Paper-first screen must keep heldout access disabled")
    if authority["development_tasks"] != source["task_portfolio"]["development"]:
        raise ValueError("Development task portfolio changed")
    if authority["verifier_heldout_tasks"] != source["task_portfolio"]["verifier_heldout"]:
        raise ValueError("Verifier-heldout task portfolio changed")

    protocol = copy.deepcopy(source)
    protocol["framework_id"] = "Learned-CoWAM-v0.4-OC-paper-first-screen-v0.1"
    protocol["framework_status"] = "oc-cowam-paper-first-screen-frozen"
    protocol["seed_protocol"]["discovery"] = {
        "count_per_task": int(authority["screen"]["count_per_task"]),
        "seed_start_by_task": {
            task: int(seed)
            for task, seed in authority["screen"]["seed_start_by_task"].items()
        },
    }
    protocol["paper_first_screen"] = {
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "runtime_stop_audit": str(stop_path),
        "runtime_stop_audit_sha256": _sha256(stop_path),
        "development_tasks": list(authority["development_tasks"]),
        "screen": copy.deepcopy(authority["screen"]),
        "trigger": copy.deepcopy(authority["trigger"]),
        "confirmation": copy.deepcopy(authority["confirmation"]),
        "paper_claim_boundary": copy.deepcopy(authority["paper_claim_boundary"]),
        "development_only": True,
        "heldout_accessed": False,
    }
    validate_protocol(protocol)

    output_path = args.output.expanduser().resolve()
    _write_json(output_path, protocol)
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(output_path),
        "protocol_sha256": _sha256(output_path),
        "source_protocol": str(source_path),
        "source_protocol_sha256": _sha256(source_path),
        "adoption_parity": str(parity_path),
        "adoption_parity_sha256": _sha256(parity_path),
        "runtime_stop_audit": str(stop_path),
        "runtime_stop_audit_sha256": _sha256(stop_path),
        "development_assignment_count": (
            len(authority["development_tasks"])
            * int(authority["screen"]["count_per_task"])
        ),
        "simulator_actions_per_screen": 0,
        "oracle_accessed": False,
        "heldout_accessed": False,
        "ok": True,
    }
    _write_json(args.freeze.expanduser().resolve(), freeze)
    print(json.dumps(freeze, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
