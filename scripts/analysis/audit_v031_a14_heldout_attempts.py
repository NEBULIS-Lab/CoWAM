#!/usr/bin/env python3
"""Audit bounded same-seed heldout collection attempts for A14."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_IDS = {
    "structured": "Learned-CoWAM-v031-counterfactual-collection",
    "xwam": "Learned-CoWAM-v031-XWAM-counterfactual-collection",
}
INFRASTRUCTURE_MARKERS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "ConnectionRefusedError",
    "Connection reset by peer",
    "No space left on device",
    "Killed",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": _sha256(path)}


def _resolve_authority_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def _attempt_status(
    run_dir: Path,
    *,
    source: str,
    task: str,
    seed: int,
    expected_indices: tuple[int, ...],
    required_acceptance: tuple[str, ...],
    required_report_values: dict[str, Any],
) -> dict[str, Any]:
    report_path = run_dir / "metrics.json"
    log_path = run_dir / "run.log"
    exit_path = run_dir / "exit_code"
    log_tail = (
        log_path.read_text(encoding="utf-8", errors="replace")[-16000:]
        if log_path.is_file()
        else ""
    )
    base: dict[str, Any] = {
        "run_dir": str(run_dir.resolve()),
        "report": str(report_path.resolve()) if report_path.is_file() else None,
        "report_sha256": _sha256(report_path) if report_path.is_file() else None,
        "exit_code": (
            int(exit_path.read_text(encoding="utf-8").strip())
            if exit_path.is_file()
            else None
        ),
    }
    if not report_path.is_file():
        if any(marker in log_tail for marker in INFRASTRUCTURE_MARKERS):
            status = "infrastructure_failure"
        elif run_dir.exists() and not exit_path.is_file():
            status = "incomplete_or_running"
        elif run_dir.exists():
            status = "infrastructure_failure"
        else:
            status = "not_started"
        return {
            **base,
            "status": status,
            "eligible": False,
            "retry_eligible": True,
            "identity_checks": {},
            "report_value_checks": {},
            "acceptance_checks": {},
        }

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    identity_checks = {
        "schema_version": payload.get("schema_version") == "0.3.1",
        "experiment_id": payload.get("experiment_id") == EXPERIMENT_IDS[source],
        "task": payload.get("task") == task,
        "seed": int(payload.get("seed", -1)) == seed,
        "dataset_split": payload.get("dataset_split") == "test",
        "heldout_unlocked": payload.get("heldout_unlocked") is True,
        "requested_decision_indices": tuple(
            int(value) for value in payload.get("requested_decision_indices", ())
        )
        == expected_indices,
    }
    acceptance = payload.get("data_acceptance") or {}
    acceptance_checks = {
        key: acceptance.get(key) is True for key in required_acceptance
    }
    report_value_checks = {
        key: payload.get(key) == value for key, value in required_report_values.items()
    }
    common_checks = {
        "missing_decision_indices": payload.get("missing_decision_indices") == [],
        "scanned_state_count": int(payload.get("scanned_state_count", -1)) == 4,
        "report_ok": payload.get("ok") is True,
    }
    eligible = bool(
        all(identity_checks.values())
        and all(report_value_checks.values())
        and all(acceptance_checks.values())
        and all(common_checks.values())
    )
    if eligible:
        status = "eligible"
        retry_eligible = False
    elif not all(identity_checks.values()):
        status = "identity_or_release_mismatch"
        retry_eligible = False
    elif not all(report_value_checks.values()):
        status = "superseded_execution_mode"
        retry_eligible = True
    else:
        if source == "structured":
            expert_keys = (
                "expert_execution_completed_without_exception",
                "all_registered_boundaries_present",
            )
        else:
            expert_keys = (
                "expert_trajectory_succeeded",
                "all_registered_boundaries_present",
                "expert_initial_snapshot_roundtrip",
                "expert_phase_observation_sync",
            )
        if any(acceptance.get(key) is not True for key in expert_keys):
            status = "expert_execution_incomplete"
            retry_eligible = True
        elif any(marker in log_tail for marker in INFRASTRUCTURE_MARKERS):
            status = "infrastructure_failure"
            retry_eligible = True
        else:
            status = "post_expert_scan_contract_failure"
            retry_eligible = False
    return {
        **base,
        "status": status,
        "eligible": eligible,
        "retry_eligible": retry_eligible,
        "identity_checks": identity_checks,
        "report_value_checks": report_value_checks,
        "acceptance_checks": {**acceptance_checks, **common_checks},
    }


def _link_success(success_root: Path, name: str, source_dir: Path) -> None:
    destination = success_root / name
    target = source_dir.resolve()
    if destination.is_symlink():
        if destination.resolve() == target:
            return
        raise FileExistsError(f"Refusing to replace selected A14 report: {destination}")
    if destination.exists():
        raise FileExistsError(f"Refusing existing A14 success path: {destination}")
    destination.symlink_to(target, target_is_directory=True)


def audit_attempts(
    *,
    source: str,
    amendment_config: Path,
    collection_config: Path,
    attempt_roots: list[Path],
    success_root: Path,
) -> dict[str, Any]:
    amendment_config = amendment_config.expanduser().resolve()
    collection_config = collection_config.expanduser().resolve()
    attempt_roots = [path.expanduser().resolve() for path in attempt_roots]
    success_root = success_root.expanduser().resolve()
    amendment = json.loads(amendment_config.read_text(encoding="utf-8"))
    collection = json.loads(collection_config.read_text(encoding="utf-8"))
    authority = amendment["authority"]
    plan_path = _resolve_authority_path(str(authority["plan"]))
    authority_checks = {
        "amendment_id": amendment.get("amendment_id")
        in {
            "Learned-CoWAM-v0.3.1-A14-heldout-execution-reliability",
            "Learned-CoWAM-v0.3.1-A15-structured-expert-first",
        },
        "source_registered": source in amendment.get("sources", ()),
        "plan_sha256": _sha256(plan_path) == authority.get("plan_sha256"),
        "collection_config_sha256": _sha256(collection_config)
        == authority.get("collection_config_sha256"),
        "frozen_before_attempt_2": amendment.get("frozen_before_attempt_2") is True,
    }
    max_attempts = int(
        amendment["attempt_policy"]["maximum_attempts_per_source_assignment"]
    )
    if not 1 <= len(attempt_roots) <= max_attempts:
        raise ValueError(
            f"A14 permits 1..{max_attempts} attempt roots, received {len(attempt_roots)}"
        )
    fixed = [
        (str(row["task"]), int(row["seed"]))
        for row in amendment["fixed_assignments"]
    ]
    collection_fixed = [
        (str(row["task"]), int(row["seed"]))
        for row in collection["heldout_assignments"]
    ]
    authority_checks["fixed_assignments_exact"] = fixed == collection_fixed
    required_by_source = amendment["eligibility"][
        f"{source}_required_acceptance"
    ]
    required_report_values = dict(
        amendment["eligibility"].get(f"{source}_required_report_values", {})
    )
    expected_indices_by_task = collection["decision_indices_by_task"]
    success_root.mkdir(parents=True, exist_ok=True)

    rows = []
    retry_assignments = []
    blocked_assignments = []
    status_counts: dict[str, int] = {}
    for task, seed in fixed:
        name = f"{task}__seed-{seed}"
        attempts = [
            _attempt_status(
                root / name,
                source=source,
                task=task,
                seed=seed,
                expected_indices=tuple(
                    int(value) for value in expected_indices_by_task[task]
                ),
                required_acceptance=tuple(str(key) for key in required_by_source),
                required_report_values=required_report_values,
            )
            for root in attempt_roots
        ]
        selected_index = next(
            (index for index, attempt in enumerate(attempts) if attempt["eligible"]),
            None,
        )
        for attempt in attempts:
            status = str(attempt["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
        if selected_index is not None:
            selected = attempts[selected_index]
            _link_success(success_root, name, Path(selected["run_dir"]))
        else:
            has_non_retryable = any(
                not bool(attempt["retry_eligible"])
                for attempt in attempts
                if attempt["status"] not in {"not_started", "incomplete_or_running"}
            )
            if has_non_retryable or len(attempt_roots) >= max_attempts:
                blocked_assignments.append({"task": task, "seed": seed})
            else:
                retry_assignments.append({"task": task, "seed": seed})
        rows.append(
            {
                "task": task,
                "seed": seed,
                "attempts": attempts,
                "selected_attempt_index": (
                    selected_index + 1 if selected_index is not None else None
                ),
                "selected_run_dir": (
                    attempts[selected_index]["run_dir"]
                    if selected_index is not None
                    else None
                ),
            }
        )

    accepted = sum(row["selected_attempt_index"] is not None for row in rows)
    complete = accepted == len(fixed)
    return {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-v0.3.1-A14-heldout-attempt-audit",
        "source": source,
        "amendment_config": _artifact(amendment_config),
        "collection_config": _artifact(collection_config),
        "authority_checks": authority_checks,
        "attempt_roots": [str(path) for path in attempt_roots],
        "maximum_attempts": max_attempts,
        "success_root": str(success_root),
        "selection_rule": "first_eligible_in_declared_attempt_root_order",
        "assignment_count": len(rows),
        "accepted_assignment_count": accepted,
        "status_counts": dict(sorted(status_counts.items())),
        "retry_assignments": retry_assignments,
        "blocked_assignments": blocked_assignments,
        "rows": rows,
        "complete": complete,
        "retry_authorized": bool(
            not complete
            and retry_assignments
            and not blocked_assignments
            and all(authority_checks.values())
        ),
        "scientific_evaluation_allowed": bool(
            complete and all(authority_checks.values())
        ),
        "candidate_or_label_outcomes_used_for_selection": False,
        "ok": all(authority_checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=sorted(EXPERIMENT_IDS), required=True)
    parser.add_argument("--amendment-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    parser.add_argument("--attempt-root", type=Path, action="append", required=True)
    parser.add_argument("--success-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    payload = audit_attempts(
        source=args.source,
        amendment_config=args.amendment_config,
        collection_config=args.collection_config,
        attempt_roots=args.attempt_root,
        success_root=args.success_root,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        raise FileExistsError(f"Refusing to overwrite A14 audit: {args.report}")
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["ok"]:
        return 2
    if args.require_complete and not payload["complete"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
