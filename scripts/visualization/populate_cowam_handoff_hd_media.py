#!/usr/bin/env python3
"""Populate the paper handoff with a broad, flat native-HD media selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROLE_PRIORITY = (
    "positive_event_cowam",
    "positive_rgb_depth",
    "positive_stress",
    "negative_event_cowam",
    "negative_baseline",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _materialize(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def _preferred_role(roles: set[str]) -> str:
    return next((role for role in ROLE_PRIORITY if role in roles), sorted(roles)[0])


def _selected(
    row: dict[str, Any],
    *,
    preferred_role: str,
) -> bool:
    kind = str(row["kind"])
    role = str(row["role"])
    if kind in {
        "comparison_8x2",
        "comparison_8x2_annotated",
        "process_3x2",
        "process_3x2_annotated",
        "hd_report_json",
    }:
        return True
    if kind in {"composite_video", "front_camera_video"}:
        return True
    if role != preferred_role:
        return False
    if kind in {
        "head_camera_video",
        "left_camera_video",
        "right_camera_video",
        "paper_source_front_camera_png",
        "hd_media_qa_json",
        "media_manifest_json",
    }:
        return True
    return kind in {"event_front_camera_png", "event_composite_png"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--handoff-dir", type=Path, required=True)
    args = parser.parse_args()

    package = args.package_dir.resolve()
    handoff = args.handoff_dir.resolve()
    source_manifest = _read_json(package / "00_HD_MEDIA_MANIFEST.json")
    if not source_manifest.get("ok", False):
        raise ValueError("Source HD package is not complete")
    destination = handoff / "06_CURATED_HD_MEDIA"
    if destination.exists():
        raise FileExistsError(f"Refusing existing handoff HD folder: {destination}")
    destination.mkdir(parents=True)

    roles_by_case: dict[str, set[str]] = defaultdict(set)
    for row in source_manifest["files"]:
        role = str(row["role"])
        if role != "all-branches" and "-vs-" not in role:
            roles_by_case[str(row["case_id"])].add(role)
    preferred_by_case = {
        case_id: _preferred_role(roles)
        for case_id, roles in roles_by_case.items()
    }

    selected_rows = []
    for row in source_manifest["files"]:
        case_id = str(row["case_id"])
        preferred = preferred_by_case[case_id]
        if not _selected(row, preferred_role=preferred):
            continue
        source = package / row["file"]
        target = destination / row["file"]
        mode = _materialize(source, target)
        selected_rows.append(
            {
                **row,
                "handoff_materialization": mode,
                "preferred_case_role": preferred,
            }
        )

    kind_counts = Counter(row["kind"] for row in selected_rows)
    status_counts = Counter(row["evidence_status"] for row in selected_rows)
    readme_path = destination / "00_README_HD_SELECTION.md"
    readme_path.write_text(
        "\n".join(
            [
                "# CoWAM Native-HD Paper Handoff Selection",
                "",
                "Use this flat folder for final qualitative paper drafting. All "
                "simulator MP4s are native 1280x960 per camera or 2560x1920 "
                "four-camera composites, H.264 High/yuv420p, 20 FPS, CRF 14, "
                "with no post-hoc upscaling.",
                "",
                "The selection retains every clean and annotated 3x2/8x2 "
                "group, global/front and composite videos for every eligible "
                "branch, all four views and "
                "raw source frames for one deterministically preferred branch "
                "per case, and the corresponding QA/provenance records.",
                "",
                "Files labeled `E14_PENDING_AGGREGATE` are visual choices only. "
                "They cannot support a confirmed numerical caption until the E14 "
                "aggregate passes independently.",
                "",
                "The older `06_CURATED_MEDIA` directory remains an explicitly "
                "low-resolution provenance archive. Do not use its simulator "
                "rasters or MP4s for final paper figures.",
                "",
                "## Counts",
                "",
                *[
                    f"- `{key}`: {value}"
                    for key, value in sorted(kind_counts.items())
                ],
                "",
            ]
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "0.1.0",
        "experiment_id": "CoWAM-paper-handoff-HD-selection-v0.1",
        "source_package": str(package),
        "source_manifest_sha256": _sha256(
            package / "00_HD_MEDIA_MANIFEST.json"
        ),
        "flat_directory": str(destination),
        "case_count": len(preferred_by_case),
        "preferred_role_by_case": preferred_by_case,
        "selected_file_count": len(selected_rows),
        "kind_counts": dict(kind_counts),
        "evidence_status_counts": dict(status_counts),
        "files": selected_rows,
        "ok": bool(selected_rows),
    }
    manifest_path = destination / "00_HD_SELECTION_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    checksum_paths = sorted(
        path for path in destination.iterdir() if path.name != "99_SHA256SUMS.txt"
    )
    checksum_path = destination / "99_SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in checksum_paths),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "destination": str(destination),
                "cases": len(preferred_by_case),
                "files": len(checksum_paths) + 1,
                "videos": sum(path.suffix == ".mp4" for path in checksum_paths),
                "pngs": sum(path.suffix == ".png" for path in checksum_paths),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
