#!/usr/bin/env python3
"""Select bounded trigger/control confirmations without using Oracle outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen-aggregate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--max-triggers", type=int, default=8)
    parser.add_argument("--control-count", type=int, default=2)
    args = parser.parse_args()

    aggregate_path = args.screen_aggregate.expanduser().resolve()
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    if not aggregate.get("ok"):
        raise ValueError("Confirmation matrix requires a passing complete screen")
    if aggregate.get("oracle_accessed") is not False:
        raise ValueError("Confirmation matrix must be frozen before Oracle access")
    rows = sorted(
        (row for row in aggregate["rows"] if row["ok"]),
        key=lambda row: (row["task"], int(row["seed"])),
    )
    triggers = [row for row in rows if row["intervention"]][: args.max_triggers]
    nontriggers = [row for row in rows if not row["intervention"]]
    controls = []
    used_tasks: set[str] = set()
    for row in nontriggers:
        if row["task"] in used_tasks:
            continue
        controls.append(row)
        used_tasks.add(row["task"])
        if len(controls) == args.control_count:
            break
    if len(controls) < args.control_count:
        selected = {(row["task"], int(row["seed"])) for row in controls}
        controls.extend(
            row
            for row in nontriggers
            if (row["task"], int(row["seed"])) not in selected
        )
        controls = controls[: args.control_count]

    assignments = [
        {"task": row["task"], "seed": int(row["seed"]), "role": "trigger"}
        for row in triggers
    ] + [
        {"task": row["task"], "seed": int(row["seed"]), "role": "control"}
        for row in controls
    ]
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-paper-first-confirmation-matrix-v0.2",
        "screen_aggregate": str(aggregate_path),
        "screen_aggregate_sha256": _sha256(aggregate_path),
        "selection_rule": {
            "trigger": "first at most 8 sorted intervention cases",
            "control": "first sorted non-intervention cases from distinct tasks",
            "oracle_outcomes_consumed": False,
        },
        "trigger_count": len(triggers),
        "control_count": len(controls),
        "assignments": assignments,
        "development_only": True,
        "heldout_accessed": False,
        "oracle_accessed": False,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tsv = args.tsv.expanduser().resolve()
    tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv.write_text(
        "".join(
            f"{row['task']}\t{row['seed']}\t{row['role']}\n"
            for row in assignments
        ),
        encoding="utf-8",
    )
    print(json.dumps({"triggers": len(triggers), "controls": len(controls)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
