#!/usr/bin/env python3
"""Relabel persisted policy-trajectory futures without simulator replay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_futures(path: Path) -> tuple[Any, ...]:
    from cowam.schemas import FutureFrame, FutureSource, PredictedFuture

    payload = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        PredictedFuture(
            candidate_id=str(future["candidate_id"]),
            source=FutureSource(future["source"]),
            frames=tuple(
                FutureFrame(
                    step=int(frame["step"]),
                    state=tuple(float(value) for value in frame["state"]),
                    agent_states=frame["agent_states"],
                    object_states=frame["object_states"],
                    contacts=tuple(frame["contacts"]),
                    progress=(
                        float(frame["progress"])
                        if frame["progress"] is not None
                        else None
                    ),
                )
                for frame in future["frames"]
            ),
            uncertainty=float(future["uncertainty"]),
            metadata=future["metadata"],
        )
        for future in payload
    )


def _label_signature(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "coordination_valid": bool(payload["coordination_valid"]),
        "task_success": bool(payload["task_success"]),
        "failure_modes": list(payload["failure_modes"]),
        "event_timestamps": payload["event_timestamps"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--coordination-config", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    for name in (
        "cowam_root",
        "coordination_config",
        "source_run",
        "output_dir",
        "report",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    sys.path.insert(0, str(args.cowam_root))

    from cowam.coordination import OracleCoordinationLabeler, load_pilot_coordination_specs
    from cowam.evaluation import select_oracle_candidate
    from cowam.evaluation.opportunity_audit import summarize_selection_opportunity
    from cowam.schemas import to_jsonable

    source_report = json.loads((args.source_run / "metrics.json").read_text(encoding="utf-8"))
    task_name = str(source_report["task"])
    spec = load_pilot_coordination_specs(args.coordination_config)[task_name]
    source_replans = args.source_run / "artifacts" / "replans"
    replan_dirs = sorted(path for path in source_replans.glob("replan-*") if path.is_dir())
    if not replan_dirs:
        raise ValueError(f"No replan artifacts found under {source_replans}")

    summaries = []
    source_versions: set[str] = set()
    changed_candidate_count = 0
    source_valid_count = 0
    relabeled_valid_count = 0
    source_opportunity_count = 0
    relabeled_opportunity_count = 0
    candidate_count = 0
    for replan_dir in replan_dirs:
        replan_index = int(replan_dir.name.removeprefix("replan-"))
        decision_state = json.loads(
            (replan_dir / "decision_state.json").read_text(encoding="utf-8")
        )
        old_labels = json.loads(
            (replan_dir / "screening_labels.json").read_text(encoding="utf-8")
        )
        futures = _load_futures(replan_dir / "screening_futures.json")
        if [label["candidate_id"] for label in old_labels] != [
            future.candidate_id for future in futures
        ]:
            raise ValueError(f"Candidate/label mismatch at replan {replan_index}")

        labeler = OracleCoordinationLabeler(
            spec,
            initial_contacts=decision_state["contacts"],
            initial_object_states=decision_state["object_states"],
            initial_progress=decision_state["progress"],
            initial_agent_states=decision_state["agent_states"],
        )
        labels = tuple(labeler.label(future) for future in futures)
        serialized = [to_jsonable(label) for label in labels]
        baseline_id = futures[0].candidate_id
        oracle_id = select_oracle_candidate(labels)
        opportunity = summarize_selection_opportunity(
            [
                {
                    "candidate_id": label.candidate_id,
                    "jointly_valid": label.coordination_valid,
                    "task_success": label.task_success,
                    "baseline_selected": label.candidate_id == baseline_id,
                    "oracle_selected": label.candidate_id == oracle_id,
                }
                for label in labels
            ]
        )
        old_opportunity = json.loads(
            (replan_dir / "opportunity.json").read_text(encoding="utf-8")
        )
        changes = []
        for old, new in zip(old_labels, serialized, strict=True):
            source_versions.add(str(old["metadata"]["labeler_version"]))
            old_signature = _label_signature(old)
            new_signature = _label_signature(new)
            if old_signature != new_signature:
                changes.append(
                    {
                        "candidate_id": old["candidate_id"],
                        "source": old_signature,
                        "relabeled": new_signature,
                    }
                )

        output_replan = args.output_dir / "replans" / replan_dir.name
        summary = {
            "schema_version": "0.1.0",
            "replan_index": replan_index,
            "policy_step": decision_state["policy_step"],
            "candidate_count": len(labels),
            "source_jointly_valid_count": sum(
                bool(label["coordination_valid"]) for label in old_labels
            ),
            "relabeled_jointly_valid_count": sum(
                label.coordination_valid for label in labels
            ),
            "changed_candidate_count": len(changes),
            "changes": changes,
            "source_opportunity": old_opportunity,
            "relabeled_opportunity": opportunity,
        }
        _write_json(output_replan / "labels.json", serialized)
        _write_json(output_replan / "opportunity.json", opportunity)
        _write_json(output_replan / "summary.json", summary)
        summaries.append(summary)

        candidate_count += len(labels)
        changed_candidate_count += len(changes)
        source_valid_count += summary["source_jointly_valid_count"]
        relabeled_valid_count += summary["relabeled_jointly_valid_count"]
        source_opportunity_count += int(
            old_opportunity["coordination_rescue_opportunity"]
            or old_opportunity["task_rescue_opportunity"]
        )
        relabeled_opportunity_count += int(
            opportunity["coordination_rescue_opportunity"]
            or opportunity["task_rescue_opportunity"]
        )
        print(
            f"replan={replan_index} valid="
            f"{summary['source_jointly_valid_count']}->"
            f"{summary['relabeled_jointly_valid_count']} "
            f"changed={len(changes)}",
            flush=True,
        )

    report = {
        "schema_version": "0.1.0",
        "experiment_id": "E0-policy-trajectory-relabel",
        "source_run": str(args.source_run),
        "task": task_name,
        "source_labeler_versions": sorted(source_versions),
        "relabeled_labeler_version": serialized[0]["metadata"]["labeler_version"],
        "replan_count": len(summaries),
        "candidate_count": candidate_count,
        "source_jointly_valid_count": source_valid_count,
        "relabeled_jointly_valid_count": relabeled_valid_count,
        "changed_candidate_count": changed_candidate_count,
        "source_opportunity_count": source_opportunity_count,
        "relabeled_opportunity_count": relabeled_opportunity_count,
        "replans": summaries,
        "evidence_scope": "offline-relabel-of-frozen-natural-futures",
        "ok": bool(candidate_count and len(summaries) == len(replan_dirs)),
    }
    _write_json(args.report, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
