#!/usr/bin/env python3
"""Build the frozen flat review and paper-media package for v0.3.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import imageio.v2 as imageio

from cowam.media import validate_media_manifest
from scripts.visualization.export_v031_paper_grid import export_paper_grid

TASK_LABELS = {
    "lift_pot": "Pot",
    "pick_dual_bottles": "Bottles",
    "stack_bowls_two": "Bowls-2",
    "place_can_basket": "Can",
    "put_bottles_dustbin": "Dustbin",
    "stack_bowls_three": "Bowls-3",
    "scan_object": "Scan",
    "hanging_mug": "Mug",
}
SCREENSHOT_PATTERN = re.compile(
    r"__event-(?P<event>\d{3})-.*__frame-(?P<frame>\d{4})__(?P<view>[^/]+)\.png$"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _copy_file(source: Path, destination: Path) -> None:
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite curated media: {destination}")
    shutil.copy2(source, destination)


def _progress_estimate(comparison: dict[str, Any]) -> float:
    interval = comparison.get("progress_difference_interval")
    return float("-inf") if interval is None else float(interval["estimate"])


def select_main_proposer(
    aggregate: dict[str, Any], curation: dict[str, Any]
) -> str:
    """Select the visualized proposer using the frozen aggregate-only rule."""
    tie_order = list(curation["proposer_tie_order"])
    candidates = []
    for proposer in tie_order:
        key = aggregate["primary_comparison_keys"][proposer]
        comparison = aggregate["paired_comparisons"][key]
        candidates.append(
            (
                bool(comparison["descriptive_advantage"]),
                float(comparison["pairs"]["risk_difference"]),
                _progress_estimate(comparison),
                -tie_order.index(proposer),
                proposer,
            )
        )
    selected = max(candidates)
    if not selected[0]:
        raise ValueError("No proposer has the required descriptive pre-scale advantage")
    return str(selected[-1])


def select_review_task(
    reports: dict[str, dict[str, Any]],
    tasks: list[str],
    *,
    baseline: str,
    method: str,
) -> str:
    """Select one task without consulting Oracle labels or candidate scores."""
    rows = []
    for task_index, task in enumerate(tasks):
        baseline_row = reports[task]["branches"][baseline]
        method_row = reports[task]["branches"][method]
        rows.append(
            (
                int(bool(method_row["task_success"]))
                - int(bool(baseline_row["task_success"])),
                float(method_row["final_progress"])
                - float(baseline_row["final_progress"]),
                int(method_row["intervention_count"]),
                -task_index,
                task,
            )
        )
    return str(max(rows)[-1])


def evenly_spaced_indices(frame_count: int, count: int) -> list[int]:
    """Return distinct half-up-rounded indices including both endpoints."""
    if count < 2 or frame_count < count:
        raise ValueError("Frame count must be at least the requested sample count")
    indices = [
        int(math.floor(index * (frame_count - 1) / (count - 1) + 0.5))
        for index in range(count)
    ]
    if len(set(indices)) != count or indices[0] != 0 or indices[-1] != frame_count - 1:
        raise ValueError("Even frame sampling did not produce distinct endpoints")
    return indices


def _read_video_frame(video: Path, index: int) -> Any:
    reader = imageio.get_reader(video)
    try:
        return reader.get_data(index)
    finally:
        reader.close()


def _write_video_frame(video: Path, index: int, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite extracted frame: {output}")
    imageio.imwrite(output, _read_video_frame(video, index))


def _screenshot_map(manifest: dict[str, Any]) -> dict[tuple[int, str], Path]:
    mapping = {}
    for raw_path in manifest["screenshots"]:
        path = Path(raw_path)
        match = SCREENSHOT_PATTERN.search(path.name)
        if match is None:
            raise ValueError(f"Unrecognized event screenshot name: {path.name}")
        mapping[(int(match.group("event")), match.group("view"))] = path
    return mapping


def _event_roles(
    manifest: dict[str, Any], priority: list[str]
) -> list[tuple[str, int]]:
    events = list(manifest["events"])
    initial = next(
        (index for index, event in enumerate(events) if event["event"] == "initial"),
        None,
    )
    terminal = next(
        (
            index
            for index in range(len(events) - 1, -1, -1)
            if events[index]["event"] == "task_success"
            or str(events[index]["event"]).startswith("terminal_")
        ),
        None,
    )
    if initial is None or terminal is None:
        raise ValueError("Media manifest lacks initial or terminal event")
    selected = [("initial", initial)]
    priority_index = next(
        (
            index
            for event_name in priority
            for index, event in enumerate(events)
            if event["event"] == event_name
        ),
        None,
    )
    if priority_index is not None and priority_index not in {initial, terminal}:
        selected.append(("key", priority_index))
    selected.append(("terminal", terminal))
    return selected


def _copy_event_screenshot(
    manifest: dict[str, Any],
    mapping: dict[tuple[int, str], Path],
    *,
    event_index: int,
    view: str,
    output: Path,
) -> None:
    source = mapping.get((event_index, view))
    if source is not None:
        _copy_file(source, output)
        return
    frame_index = int(manifest["events"][event_index]["frame_index"])
    _write_video_frame(Path(manifest["videos"][view]), frame_index, output)


def _load_reports(
    protocol: dict[str, Any], success_root: Path
) -> dict[str, dict[str, Any]]:
    reports = {}
    for task in protocol["tasks"]:
        seeds = protocol["seed_protocol"]["smoke"]["seeds_by_task"][task]
        if len(seeds) != 1:
            raise ValueError(f"Expected one smoke seed for {task}")
        path = success_root / f"{task}__seed-{int(seeds[0])}" / "metrics.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("ok") is not True or payload.get("framework_acceptance", {}).get(
            "passed"
        ) is not True:
            raise ValueError(f"Preflight report did not pass: {path}")
        reports[task] = payload
    return reports


def _terminal_source(
    report: dict[str, Any], branch: str, view: str
) -> tuple[Path, int]:
    manifest = report["branches"][branch]["media_manifest"]
    roles = _event_roles(manifest, [])
    terminal_index = next(index for role, index in roles if role == "terminal")
    mapping = _screenshot_map(manifest)
    source = mapping.get((terminal_index, view))
    return (
        source if source is not None else Path(manifest["videos"][view]),
        int(manifest["events"][terminal_index]["frame_index"]),
    )


def _materialize_terminal_panel(
    report: dict[str, Any],
    branch: str,
    view: str,
    output: Path,
) -> None:
    source, frame_index = _terminal_source(report, branch, view)
    if source.suffix.lower() == ".png":
        _copy_file(source, output)
    else:
        _write_video_frame(source, frame_index, output)


def curate_preflight_media(
    *,
    protocol_path: Path,
    curation_path: Path,
    aggregate_path: Path,
    success_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    protocol_path = protocol_path.expanduser().resolve()
    curation_path = curation_path.expanduser().resolve()
    aggregate_path = aggregate_path.expanduser().resolve()
    success_root = success_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing flat review package: {output_dir}")
    output_dir.mkdir(parents=True)

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    curation = json.loads(curation_path.read_text(encoding="utf-8"))
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    if _sha256(protocol_path) != curation["protocol_sha256"]:
        raise ValueError("Media curation protocol hash mismatch")
    if aggregate.get("framework_acceptance", {}).get("passed") is not True:
        raise ValueError("Preflight framework acceptance has not passed")
    if aggregate.get("pre_scale_evidence_gate", {}).get("passed") is not True:
        raise ValueError("Preflight evidence gate has not passed")
    tasks = [str(task) for task in protocol["tasks"]]
    reports = _load_reports(protocol, success_root)
    main_proposer = select_main_proposer(aggregate, curation)
    review_case_baseline_role = str(
        curation.get("review_case_baseline_role", "baseline")
    )
    proposer_tasks = {}
    for proposer, branches in curation["proposers"].items():
        proposer_tasks[proposer] = select_review_task(
            reports,
            tasks,
            baseline=branches[review_case_baseline_role],
            method=branches["method"],
        )

    video_audits = []
    file_counter = 1
    for proposer in curation["proposer_tie_order"]:
        task = proposer_tasks[proposer]
        report = reports[task]
        seed = int(report["seed"])
        branches = curation["proposers"][proposer]
        for branch_role in curation["review_branches_per_proposer"]:
            branch = branches[branch_role]
            manifest = report["branches"][branch]["media_manifest"]
            copied_videos = {}
            for view in curation["required_video_views"]:
                name = (
                    f"{file_counter:02d}_review_{proposer}_{task}_s{seed}_"
                    f"{branch}__{view}.mp4"
                )
                destination = output_dir / name
                _copy_file(Path(manifest["videos"][view]), destination)
                copied_videos[view] = str(destination)
                file_counter += 1
            copied_manifest = {
                **manifest,
                "videos": copied_videos,
            }
            qa = validate_media_manifest(copied_manifest)
            if not qa["passed"]:
                raise ValueError(f"Copied video QA failed for {task}/{branch}")
            video_audits.append(
                {
                    "proposer": proposer,
                    "task": task,
                    "seed": seed,
                    "branch_role": branch_role,
                    "branch": branch,
                    "qa": qa,
                }
            )
            screenshot_mapping = _screenshot_map(manifest)
            for event_role, event_index in _event_roles(
                manifest, list(curation["review_event_priority"])
            ):
                for view in curation["required_video_views"]:
                    destination = output_dir / (
                        f"{file_counter:02d}_review_{proposer}_{task}_s{seed}_"
                        f"{branch}__{event_role}__{view}.png"
                    )
                    _copy_event_screenshot(
                        manifest,
                        screenshot_mapping,
                        event_index=event_index,
                        view=view,
                        output=destination,
                    )
                    file_counter += 1

    primary_view = str(curation["primary_global_camera"])
    main_branches = curation["proposers"][main_proposer]
    process_task = proposer_tasks[main_proposer]
    process_report = reports[process_task]
    process_manifest = process_report["branches"][main_branches["method"]][
        "media_manifest"
    ]
    process_video = Path(process_manifest["videos"][primary_view])
    process_indices = evenly_spaced_indices(int(process_manifest["frame_count"]), 9)
    process_sources = []
    process_labels = []
    for index, frame_index in enumerate(process_indices):
        path = output_dir / (
            f"40_process_{main_proposer}_{process_task}_"
            f"frame-{index + 1:02d}-of-09.png"
        )
        _write_video_frame(process_video, frame_index, path)
        process_sources.append(path)
        process_labels.append(f"{index * 100 // 8}%")

    comparison_sources = []
    comparison_labels = []
    terminal_sources: dict[tuple[str, str], Path] = {}
    comparison_roles = tuple(
        curation.get("main_comparison_roles", ("baseline", "method"))
    )
    appendix_roles = tuple(
        curation.get("appendix_comparison_roles", ("baseline", "method", "oracle"))
    )
    terminal_roles = tuple(dict.fromkeys((*comparison_roles, *appendix_roles)))
    if len(comparison_roles) != 2 or len(appendix_roles) != 3:
        raise ValueError("Paper comparison roles must preserve 8x2 and 8x3 layouts")
    for role in terminal_roles:
        branch = main_branches[role]
        for column, task in enumerate(tasks, start=1):
            path = output_dir / (
                f"50_terminal_{main_proposer}_col-{column:02d}_{task}__{role}.png"
            )
            _materialize_terminal_panel(reports[task], branch, primary_view, path)
            terminal_sources[(role, task)] = path
            if role in comparison_roles:
                comparison_sources.append(path)
                comparison_labels.append(
                    f"{TASK_LABELS[task]} | {role.replace('_', ' ').title()}"
                )

    appendix_sources = [
        terminal_sources[(role, task)]
        for role in appendix_roles
        for task in tasks
    ]
    appendix_labels = [
        f"{TASK_LABELS[task]} | {role.replace('_', ' ').title()}"
        for role in appendix_roles
        for task in tasks
    ]

    process_grid = export_paper_grid(
        process_sources,
        labels=process_labels,
        layout_name="3x3",
        output=output_dir / "60_paper_main_process_3x3.png",
        flat_package_dir=output_dir,
        prefix="60_main_process_source",
    )
    process_grid_manifest = output_dir / "61_paper_main_process_3x3_manifest.json"
    process_grid_manifest.write_text(
        json.dumps(process_grid, indent=2) + "\n", encoding="utf-8"
    )
    comparison_grid = export_paper_grid(
        comparison_sources,
        labels=comparison_labels,
        layout_name="8x2",
        output=output_dir / "70_paper_main_comparison_8x2.png",
        flat_package_dir=output_dir,
        prefix="70_main_comparison_source",
    )
    comparison_grid_manifest = output_dir / "71_paper_main_comparison_8x2_manifest.json"
    comparison_grid_manifest.write_text(
        json.dumps(comparison_grid, indent=2) + "\n", encoding="utf-8"
    )
    appendix_grid = export_paper_grid(
        appendix_sources,
        labels=appendix_labels,
        layout_name="8x3",
        output=output_dir / "80_paper_appendix_comparison_8x3.png",
        flat_package_dir=output_dir,
        prefix="80_appendix_comparison_source",
    )
    appendix_grid_manifest = (
        output_dir / "81_paper_appendix_comparison_8x3_manifest.json"
    )
    appendix_grid_manifest.write_text(
        json.dumps(appendix_grid, indent=2) + "\n", encoding="utf-8"
    )

    if any(path.is_dir() for path in output_dir.iterdir()):
        raise ValueError("Flat media package contains a nested directory")
    payload = {
        "schema_version": "0.1.0",
        "experiment_id": f"{protocol['framework_id']}-preflight-media-curation",
        "protocol": _artifact(protocol_path),
        "curation_protocol": _artifact(curation_path),
        "preflight_aggregate": _artifact(aggregate_path),
        "success_root": str(success_root),
        "selection": {
            "main_proposer": main_proposer,
            "review_tasks_by_proposer": proposer_tasks,
            "process_task": process_task,
            "process_branch": main_branches["method"],
            "process_frame_indices": process_indices,
            "candidate_or_oracle_labels_used": False,
        },
        "video_audits": video_audits,
        "paper_grids": {
            "main_process": process_grid,
            "main_matched_comparison": comparison_grid,
            "appendix_comparison": appendix_grid,
        },
        "flat_package": True,
        "files_before_manifest": [
            _artifact(path)
            for path in sorted(output_dir.iterdir())
            if path.is_file()
        ],
        "ok": bool(
            all(row["qa"]["passed"] for row in video_audits)
            and process_grid["all_sources_copied_losslessly"]
            and process_grid["all_aspect_ratios_preserved"]
            and comparison_grid["all_sources_copied_losslessly"]
            and comparison_grid["all_aspect_ratios_preserved"]
            and appendix_grid["all_sources_copied_losslessly"]
            and appendix_grid["all_aspect_ratios_preserved"]
        ),
    }
    manifest_path = output_dir / "98_PACKAGE_MANIFEST.json"
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    checksum_path = output_dir / "99_SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(
            f"{_sha256(path)}  {path.name}\n"
            for path in sorted(output_dir.iterdir())
            if path.is_file() and path != checksum_path
        ),
        encoding="utf-8",
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--curation-config", type=Path, required=True)
    parser.add_argument("--preflight-aggregate", type=Path, required=True)
    parser.add_argument("--success-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = curate_preflight_media(
        protocol_path=args.protocol_config,
        curation_path=args.curation_config,
        aggregate_path=args.preflight_aggregate,
        success_root=args.success_root,
        output_dir=args.output_dir,
    )
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
