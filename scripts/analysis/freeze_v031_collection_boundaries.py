#!/usr/bin/env python3
"""Create collection v0.2 from label-free successful expert boundary censuses."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from cowam.data.decision_boundaries import evenly_spaced_boundary_indices


def _write_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-runs-root", type=Path, required=True)
    parser.add_argument("--base-collection-config", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--selected-count", type=int, default=4)
    args = parser.parse_args()
    for name in (
        "contract_runs_root",
        "base_collection_config",
        "protocol_config",
        "output_config",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    base = json.loads(args.base_collection_config.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol_config.read_text(encoding="utf-8"))
    protocol_sha256 = hashlib.sha256(args.protocol_config.read_bytes()).hexdigest()
    reports: dict[str, dict[str, Any]] = {}
    for path in sorted(args.contract_runs_root.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        task = str(payload["task"])
        if task in reports:
            raise ValueError(f"Duplicate expert contract report for {task!r}")
        payload["_path"] = str(path)
        reports[task] = payload

    tasks = tuple(str(task) for task in protocol["tasks"])
    missing = sorted(set(tasks) - set(reports))
    if missing:
        raise ValueError(f"Missing expert boundary census reports: {missing}")
    rows = []
    indices_by_task = {}
    for task in tasks:
        report = reports[task]
        checks = report.get("checks", {})
        eligibility = {
            "expert_success": bool(checks.get("expert_success")),
            "media_qa": bool(checks.get("media_qa")),
            "global_camera_workspace_coverage": bool(
                checks.get("global_camera_workspace_coverage")
            ),
            "protocol_match": report.get("protocol_sha256") == protocol_sha256,
        }
        if not all(eligibility.values()):
            raise ValueError(
                f"Expert boundary census for {task!r} is ineligible: {eligibility}"
            )
        boundary_count = int(report["expert_boundary_count"])
        indices = evenly_spaced_boundary_indices(
            boundary_count,
            selected_count=args.selected_count,
        )
        indices_by_task[task] = list(indices)
        rows.append(
            {
                "task": task,
                "seed": int(report["seed"]),
                "source_report": report["_path"],
                "boundary_count": boundary_count,
                "selected_indices": list(indices),
                "eligibility": eligibility,
            }
        )

    revised = copy.deepcopy(base)
    revised["schema_version"] = "0.2.0"
    revised["collection_id"] = "Learned-CoWAM-v0.3.1-counterfactual-v0.2"
    revised["supersedes"] = str(args.base_collection_config)
    revised["amendment_reason"] = (
        "v0.1 fixed indices [0,2,4,6] exceeded the five available lift_pot "
        "boundaries; v0.2 deterministically selects four indices from independent "
        "successful expert censuses without candidate or label access"
    )
    revised["protocol_sha256_at_freeze"] = protocol_sha256
    revised.pop("decision_indices", None)
    revised["decision_indices_by_task"] = indices_by_task
    revised["decision_selection"] = {
        "source": str(args.contract_runs_root),
        "eligibility": "successful expert plus media and global-camera QA",
        "information_allowed": "expert boundary count only; no candidate, future, or label data",
        "rule": "first and last plus half-up-rounded equally spaced interior indices",
        "selected_count_per_task": args.selected_count,
    }
    development_count = len(revised["development_assignments"]) * args.selected_count
    heldout_count = len(revised["heldout_assignments"]) * args.selected_count
    revised["expected_state_counts"] = {
        "development": development_count,
        "heldout_after_unlock": heldout_count,
        "total_after_unlock": development_count + heldout_count,
    }
    _write_json(args.output_config, revised)
    output_sha256 = hashlib.sha256(args.output_config.read_bytes()).hexdigest()
    audit = {
        "schema_version": "0.1.0",
        "experiment_id": "v031-label-free-boundary-freeze",
        "base_collection_config": str(args.base_collection_config),
        "protocol_config": str(args.protocol_config),
        "protocol_sha256": protocol_sha256,
        "output_config": str(args.output_config),
        "output_config_sha256": output_sha256,
        "task_rows": rows,
        "expected_state_counts": revised["expected_state_counts"],
        "heldout_accessed": False,
        "candidate_labels_accessed": False,
        "ok": len(rows) == len(tasks),
    }
    _write_json(args.report, audit)
    print(json.dumps(audit, indent=2))
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
