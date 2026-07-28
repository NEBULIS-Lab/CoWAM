#!/usr/bin/env python3
"""Aggregate native-HD CoWAM rerollouts without changing scientific results."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _case_summary(row: dict[str, Any], run_root: Path) -> dict[str, Any]:
    case_id = str(row["case_id"])
    report_path = run_root / case_id / "hd_report.json"
    if not report_path.is_file():
        return {
            **row,
            "status": "pending",
            "report": str(report_path),
            "ok": False,
        }
    report = _read_json(report_path)
    branches = report.get("branches", {})
    videos = []
    screenshots = []
    paper_sources = []
    qa_checks = []
    eligible_branches = 0
    for role, branch in branches.items():
        manifest = branch.get("media_manifest", {})
        videos.extend(manifest.get("videos", {}).values())
        screenshots.extend(manifest.get("screenshots", ()))
        sources = branch.get("paper_sources", {})
        paper_sources.extend(sources.get("raw_paths", ()))
        if sources.get("process_grid_path"):
            paper_sources.append(sources["process_grid_path"])
        qa = branch.get("hd_media_qa", {})
        for camera, check in qa.get("checks", {}).items():
            qa_checks.append(
                {
                    "role": role,
                    "camera": camera,
                    "passed": bool(check.get("passed", False)),
                    "probe": check.get("probe"),
                    "minimum_sample_variance": check.get(
                        "minimum_sample_variance"
                    ),
                    "minimum_sample_edge_energy": check.get(
                        "minimum_sample_edge_energy"
                    ),
                }
            )
        eligible_branches += int(
            bool(branch.get("eligible_for_paper_selection", False))
        )
    comparisons = [
        item["path"]
        for item in report.get("comparisons", ())
        if item.get("path")
    ]
    all_paths = videos + screenshots + paper_sources + comparisons
    files_exist = all(Path(path).is_file() for path in all_paths)
    return {
        **row,
        "status": "complete" if report.get("ok") and files_exist else "failed",
        "report": str(report_path),
        "ok": bool(report.get("ok", False) and files_exist),
        "task": report.get("task"),
        "seed": report.get("seed"),
        "decision_index": report.get("decision_index"),
        "boundary_state_wrapped_max_abs": report.get(
            "boundary_state_wrapped_max_abs"
        ),
        "scientific_result_changed": report.get("scientific_result_changed"),
        "branch_count": len(branches),
        "eligible_branch_count": eligible_branches,
        "video_count": len(videos),
        "screenshot_count": len(screenshots),
        "paper_source_count": len(paper_sources),
        "comparison_count": len(comparisons),
        "all_referenced_files_exist": files_exist,
        "qa_checks": qa_checks,
    }


def _markdown(payload: dict[str, Any]) -> str:
    totals = payload["totals"]
    lines = [
        "# CoWAM Native-HD Rerollout Aggregate",
        "",
        "This aggregate is a qualitative media audit. Frozen source reports remain "
        "the numerical authorities; the rerollouts do not create new scientific "
        "outcomes.",
        "",
        "## Status",
        "",
        f"- Cases complete: {totals['complete_cases']}/{totals['expected_cases']}",
        f"- Eligible branches: {totals['eligible_branches']}",
        f"- H.264 videos: {totals['videos']}",
        f"- Event screenshots: {totals['screenshots']}",
        f"- Paper source/process images: {totals['paper_sources']}",
        f"- 8x2 comparison grids: {totals['comparisons']}",
        f"- All strict QA checks passed: `{str(payload['ok']).lower()}`",
        "",
        "## Cases",
        "",
        "| Case | Evidence status | Task | Branches | Videos | Images | Status |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for case in payload["cases"]:
        image_count = (
            int(case.get("screenshot_count", 0))
            + int(case.get("paper_source_count", 0))
            + int(case.get("comparison_count", 0))
        )
        lines.append(
            f"| `{case['case_id']}` | `{case['evidence_status']}` | "
            f"{case.get('task') or '-'} | {case.get('eligible_branch_count', 0)}"
            f"/{case.get('branch_count', 0)} | {case.get('video_count', 0)} | "
            f"{image_count} | `{case['status']}` |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- `CONFIRMED_BOUNDED` media may illustrate its cited frozen result.",
            "- `E14_PENDING_AGGREGATE` media remains development material until the "
            "E14 numerical aggregate independently authorizes a caption.",
            "- Visual preference is never used to change a source outcome.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    matrix = _read_json(args.matrix)
    cases = [_case_summary(row, args.run_root) for row in matrix["cases"]]
    status_counts = Counter(case["status"] for case in cases)
    complete = [case for case in cases if case["status"] == "complete"]
    qa_checks = [check for case in complete for check in case["qa_checks"]]
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": "CoWAM-paper-HD-rerollout-aggregate-v0.1",
        "matrix": str(args.matrix.resolve()),
        "run_root": str(args.run_root.resolve()),
        "purpose": "qualitative_native_hd_media_only",
        "source_reports_remain_numerical_authority": True,
        "cases": cases,
        "status_counts": dict(status_counts),
        "totals": {
            "expected_cases": len(cases),
            "complete_cases": len(complete),
            "eligible_branches": sum(
                int(case["eligible_branch_count"]) for case in complete
            ),
            "videos": sum(int(case["video_count"]) for case in complete),
            "screenshots": sum(
                int(case["screenshot_count"]) for case in complete
            ),
            "paper_sources": sum(
                int(case["paper_source_count"]) for case in complete
            ),
            "comparisons": sum(
                int(case["comparison_count"]) for case in complete
            ),
            "qa_checks": len(qa_checks),
        },
    }
    payload["ok"] = bool(
        len(complete) == len(cases)
        and qa_checks
        and all(check["passed"] for check in qa_checks)
        and all(
            case.get("scientific_result_changed") is False for case in complete
        )
    )
    _write_json(args.output_json, payload)
    args.output_md.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["totals"], indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
