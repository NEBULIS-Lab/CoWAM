#!/usr/bin/env python3
"""Build a model-independent reserve-screen protocol without changing v0.3.1."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from cowam.protocol import validate_protocol


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize_feasibility_screen_protocol(
    *,
    source_protocol_path: Path,
    source_collection_path: Path,
    registry_path: Path,
) -> dict[str, Any]:
    source_protocol_path = source_protocol_path.expanduser().resolve()
    source_collection_path = source_collection_path.expanduser().resolve()
    registry_path = registry_path.expanduser().resolve()
    source = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if _sha256(source_protocol_path) != registry["source_protocol_sha256"]:
        raise ValueError("Reserve registry source protocol digest drifted")
    if _sha256(source_collection_path) != registry["source_collection_config_sha256"]:
        raise ValueError("Reserve registry source collection digest drifted")
    if registry.get("registered_before_reserve_outcomes") is not True:
        raise ValueError("Reserve registry was not frozen before outcomes")

    development = list(source["task_portfolio"]["development"])
    rows = registry["development_tasks"]
    if [str(row["task"]) for row in rows] != development:
        raise ValueError("Reserve task order must equal the development portfolio")
    expected_seeds = [
        125000 + 100 * task_index + offset
        for task_index in range(len(development))
        for offset in range(3)
    ]
    observed_seeds = [int(seed) for row in rows for seed in row["reserve_seeds"]]
    if observed_seeds != expected_seeds:
        raise ValueError("Reserve seeds violate the frozen deterministic formula")

    payload = deepcopy(source)
    payload["framework_id"] = (
        f"{source['framework_id']}-feasibility-reserve-screen-v0.1"
    )
    payload["framework_status"] = "model-independent-feasibility-only"
    payload["authority"] = registry["authority"]
    for row in rows:
        payload["seed_protocol"]["screen"]["seeds_by_task"][row["task"]] = list(
            row["reserve_seeds"]
        )
    payload["feasibility_screen"] = {
        "registry": str(registry_path),
        "registry_sha256": _sha256(registry_path),
        "source_protocol": str(source_protocol_path),
        "source_protocol_sha256": _sha256(source_protocol_path),
        "source_collection_config": str(source_collection_path),
        "source_collection_config_sha256": _sha256(source_collection_path),
        "method_evidence_eligible": False,
        "heldout_accessed": False,
        "forbidden_selection_signals": registry["forbidden_selection_signals"],
    }
    return validate_protocol(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-protocol", type=Path, required=True)
    parser.add_argument("--source-collection-config", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite screen protocol: {output}")
    payload = materialize_feasibility_screen_protocol(
        source_protocol_path=args.source_protocol,
        source_collection_path=args.source_collection_config,
        registry_path=args.registry,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["feasibility_screen"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
