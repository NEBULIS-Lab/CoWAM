#!/usr/bin/env python3
"""Audit X-WAM collection attempts and curate one valid run per assignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cowam.data.v031_xwam import (
    V031_XWAM_COLLECTION_MODE,
    validate_v031_xwam_collection_coverage,
    xwam_execution_reliability_passes,
    xwam_expert_phase_observation_sync_passes,
)


def _attempt_payload(run_dir: Path) -> dict[str, Any]:
    report_path = run_dir / "metrics.json"
    log_path = run_dir / "run.log"
    exit_path = run_dir / "exit_code"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else None
    )
    log_tail = ""
    if log_path.is_file():
        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
    if (
        report is not None
        and report.get("ok") is True
        and report.get("collection_mode") != V031_XWAM_COLLECTION_MODE
    ):
        status = "invalid_collection_mode"
    elif report is not None and report.get("ok") is True:
        status = "accepted"
    elif "OutOfMemoryError" in log_tail or "CUDA out of memory" in log_tail:
        status = "infrastructure_oom"
    elif report is not None and report.get("expert_success") is False:
        status = "expert_failure"
    elif report is not None:
        status = "data_acceptance_failure"
    elif run_dir.exists():
        status = "incomplete_or_interrupted"
    else:
        status = "not_started"
    return {
        "run_dir": str(run_dir),
        "report": str(report_path) if report_path.is_file() else None,
        "exit_code": (
            int(exit_path.read_text(encoding="utf-8").strip())
            if exit_path.is_file()
            else None
        ),
        "status": status,
        "report_payload": report,
    }


def _link_success(success_root: Path, name: str, source: Path) -> None:
    destination = success_root / name
    target = source.resolve()
    if destination.is_symlink():
        if destination.resolve() == target:
            return
        destination.unlink()
    elif destination.exists():
        raise FileExistsError(f"Refusing to replace non-symlink success path: {destination}")
    destination.symlink_to(target, target_is_directory=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--attempt-root", type=Path, action="append", required=True)
    parser.add_argument("--success-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--include-heldout", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    collection_config = args.collection_config.expanduser().resolve()
    attempt_roots = tuple(path.expanduser().resolve() for path in args.attempt_root)
    success_root = args.success_root.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    success_root.mkdir(parents=True, exist_ok=True)
    collection = json.loads(collection_config.read_text(encoding="utf-8"))
    rows = []
    missing = []
    status_counts: dict[str, int] = {}
    assignments = list(collection["development_assignments"])
    if args.include_heldout:
        assignments.extend(collection["heldout_assignments"])
    for assignment in assignments:
        task = str(assignment["task"])
        seed = int(assignment["seed"])
        name = f"{task}__seed-{seed}"
        attempts = [_attempt_payload(root / name) for root in attempt_roots]
        selected = next(
            (
                attempt
                for attempt in attempts
                if attempt["status"] == "accepted"
                and attempt["report_payload"]["source"] == "xwam"
                and attempt["report_payload"]["collection_id"]
                == collection["collection_id"]
                and attempt["report_payload"]["protocol_sha256"]
                == collection["protocol_sha256_at_freeze"]
                and attempt["report_payload"]["requested_decision_indices"]
                == collection["decision_indices_by_task"][task]
                and attempt["report_payload"]["collection_mode"]
                == V031_XWAM_COLLECTION_MODE
                and xwam_execution_reliability_passes(
                    attempt["report_payload"], collection, task=task, seed=seed
                )
                and xwam_expert_phase_observation_sync_passes(
                    attempt["report_payload"], collection, task=task, seed=seed
                )
            ),
            None,
        )
        for attempt in attempts:
            status = attempt["status"]
            status_counts[status] = status_counts.get(status, 0) + 1
            attempt.pop("report_payload", None)
        if selected is None:
            missing.append({"task": task, "seed": seed})
        else:
            _link_success(success_root, name, Path(selected["run_dir"]))
        rows.append(
            {
                "task": task,
                "seed": seed,
                "split": assignment["dataset_split"],
                "attempts": attempts,
                "selected_run_dir": selected["run_dir"] if selected else None,
            }
        )

    complete = not missing
    coverage_audit = None
    if complete:
        coverage_audit = validate_v031_xwam_collection_coverage(
            runs_root=success_root,
            collection_config=collection_config,
            include_heldout=args.include_heldout,
        )
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "v031-xwam-counterfactual-collection-attempt-aggregation",
        "collection_config": str(collection_config),
        "attempt_roots": [str(path) for path in attempt_roots],
        "success_root": str(success_root),
        "include_heldout": args.include_heldout,
        "assignment_count": len(rows),
        "accepted_assignment_count": len(rows) - len(missing),
        "missing_assignments": missing,
        "attempt_status_counts": dict(sorted(status_counts.items())),
        "rows": rows,
        "coverage_audit": coverage_audit,
        "complete": complete,
        "ok": complete,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps(payload, indent=2))
    return 0 if complete or not args.require_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
