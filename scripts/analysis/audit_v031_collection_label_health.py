#!/usr/bin/env python3
"""Audit development-only label diversity in accepted v0.3.1 collections."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _source_audit(root: Path, *, source: str) -> dict[str, Any]:
    root = root.expanduser().resolve()
    expected_candidates = 16 if source == "structured" else 4
    rows: list[dict[str, Any]] = []
    for run_link in sorted(root.glob("*__seed-*")):
        task = run_link.name.split("__seed-", 1)[0]
        run_dir = run_link.resolve()
        for labels_path in sorted(
            (run_dir / "artifacts" / "states").glob("decision-*/labels.json")
        ):
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            if len(labels) != expected_candidates:
                raise ValueError(
                    f"{source} candidate count mismatch at {labels_path}: "
                    f"{len(labels)} != {expected_candidates}"
                )
            valid = np.asarray(
                [bool(label["coordination_valid"]) for label in labels], dtype=bool
            )
            success = np.asarray(
                [bool(label["task_success"]) for label in labels], dtype=bool
            )
            progress = np.asarray(
                [float(label.get("progress_delta", 0.0)) for label in labels],
                dtype=np.float64,
            )
            if not np.isfinite(progress).all():
                raise ValueError(f"Non-finite progress labels at {labels_path}")
            summary_path = labels_path.with_name("summary.json")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            natural = summary.get("natural_pool", {})
            expanded = summary.get("expanded_pool", {})
            rows.append(
                {
                    "task": task,
                    "seed": int(run_link.name.rsplit("-", 1)[1]),
                    "decision": labels_path.parent.name,
                    "candidate_count": len(labels),
                    "valid_count": int(valid.sum()),
                    "coordination_mixed": len(set(valid.tolist())) > 1,
                    "success_count": int(success.sum()),
                    "task_success_mixed": len(set(success.tolist())) > 1,
                    "positive_progress_count": int((progress > 1e-4).sum()),
                    "negative_progress_count": int((progress < -1e-4).sum()),
                    "progress_range": float(progress.max() - progress.min()),
                    "natural_ivji_count": int(natural.get("ivji_count", 0)),
                    "expanded_ivji_count": int(expanded.get("ivji_count", 0)),
                    "labels": str(labels_path),
                }
            )
    if not rows:
        raise ValueError(f"No accepted {source} label groups under {root}")

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)

    def summarize(selected: list[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "group_count": len(selected),
            "candidate_count": sum(int(row["candidate_count"]) for row in selected),
            "coordination_mixed_group_count": sum(
                int(row["coordination_mixed"]) for row in selected
            ),
            "task_success_mixed_group_count": sum(
                int(row["task_success_mixed"]) for row in selected
            ),
            "positive_progress_candidate_count": sum(
                int(row["positive_progress_count"]) for row in selected
            ),
            "negative_progress_candidate_count": sum(
                int(row["negative_progress_count"]) for row in selected
            ),
            "progress_range_over_0_05_group_count": sum(
                int(float(row["progress_range"]) > 0.05) for row in selected
            ),
            "mean_progress_range": float(
                np.mean([float(row["progress_range"]) for row in selected])
            ),
            "natural_ivji_count": sum(
                int(row["natural_ivji_count"]) for row in selected
            ),
            "expanded_ivji_count": sum(
                int(row["expanded_ivji_count"]) for row in selected
            ),
        }

    return {
        "source": source,
        "root": str(root),
        "summary": summarize(rows),
        "tasks": {
            task: summarize(task_rows) for task, task_rows in sorted(by_task.items())
        },
        "groups": rows,
        "ok": True,
    }


def audit_v031_collection_label_health(
    *, structured_root: Path, xwam_root: Path
) -> dict[str, Any]:
    sources = {
        "structured": _source_audit(structured_root, source="structured"),
        "xwam": _source_audit(xwam_root, source="xwam"),
    }
    return {
        "schema_version": "0.3.1",
        "experiment_id": "v031-development-collection-label-health",
        "scope": "development_only_partial_or_complete_collection",
        "heldout_accessed": False,
        "claim_eligible": False,
        "sources": sources,
        "ok": all(source["ok"] for source in sources.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structured-root", type=Path, required=True)
    parser.add_argument("--xwam-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    payload = audit_v031_collection_label_health(
        structured_root=args.structured_root,
        xwam_root=args.xwam_root,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
