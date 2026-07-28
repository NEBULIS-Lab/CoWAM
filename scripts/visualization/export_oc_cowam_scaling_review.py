#!/usr/bin/env python3
"""Export flat review media for the completed OC-CoWAM K-scaling audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEW_ORDER = ("head_camera", "left_camera", "right_camera")
ROLE_ORDER = ("oc_cowam", "future_consensus")
ROLE_BRANCH = {
    "oc_cowam": "xwam_oc_cowam",
    "future_consensus": "xwam_future_consensus",
}
ROLE_LABEL = {
    "oc_cowam": "OC-CoWAM: preserves policy top-1",
    "future_consensus": "Future-Consensus: outcome-neutral change",
}
ROLE_COLOR = {
    "oc_cowam": (22, 124, 128),
    "future_consensus": (198, 93, 50),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def _three_view(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 5 or frames.shape[1] != 3 or frames.shape[-1] != 3:
        raise ValueError(f"Expected [time,3,height,width,3], got {frames.shape}")
    return np.ascontiguousarray(
        np.concatenate(tuple(frames[:, index] for index in range(3)), axis=2)
    )


def _write_video(path: Path, frames: np.ndarray, *, fps: int = 5) -> None:
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "18", "-movflags", "+faststart"],
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def _selected_row(report: dict[str, Any], branch: str) -> dict[str, Any]:
    rows = [
        row
        for row in report["rows_by_k"]["16"]
        if str(row["branch"]) == branch
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one K16 row for {branch}")
    return rows[0]


def _select_representatives(
    reports: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for report in sorted(reports, key=lambda row: (row["task"], row["seed"])):
        fc = _selected_row(report, "xwam_future_consensus")
        oc = _selected_row(report, "xwam_oc_cowam")
        if fc["intervention"] and not oc["intervention"]:
            selected.setdefault(str(report["task"]), report)
    expected = {"lift_pot", "pick_dual_bottles", "place_can_basket"}
    if set(selected) != expected:
        raise ValueError(f"Missing representative tasks: {sorted(expected - set(selected))}")
    return selected


def _make_future_grid(
    *,
    arrays: dict[str, np.ndarray],
    candidate_indices: dict[str, int],
    output: Path,
    source_dir: Path,
    task: str,
    seed: int,
) -> dict[str, Any]:
    rgb = arrays["rgb_futures"]
    frame_indices = np.rint(np.linspace(0, rgb.shape[1] - 1, 8)).astype(int)
    tile_width, tile_height = int(rgb.shape[4]), int(rgb.shape[3])
    column_header = 38
    row_header = 42
    width = 8 * tile_width
    height = column_header + 2 * (row_header + tile_height)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    header_font = _font(22, bold=True)
    row_font = _font(24, bold=True)
    source_files = []
    for column, frame_index in enumerate(frame_indices):
        label = f"t{frame_index}"
        box = draw.textbbox((0, 0), label, font=header_font)
        x = column * tile_width + (tile_width - (box[2] - box[0])) // 2
        draw.text((x, 6), label, fill=(35, 35, 35), font=header_font)
    for row_index, role in enumerate(ROLE_ORDER):
        y = column_header + row_index * (row_header + tile_height)
        draw.rectangle((0, y, width, y + row_header), fill=ROLE_COLOR[role])
        draw.text((14, y + 6), ROLE_LABEL[role], fill="white", font=row_font)
        candidate_index = candidate_indices[role]
        for column, frame_index in enumerate(frame_indices):
            frame = np.asarray(rgb[candidate_index, frame_index, 0], dtype=np.uint8)
            canvas.paste(Image.fromarray(frame), (column * tile_width, y + row_header))
            source = source_dir / (
                f"paper_source_{task}_seed-{seed}_{role}_"
                f"sample-{column:02d}_frame-{frame_index:02d}_head_camera.png"
            )
            imageio.imwrite(source, frame)
            source_files.append(source)
    canvas.save(output, optimize=True)
    return {
        "task": task,
        "seed": seed,
        "layout": "8x2_double_column",
        "view": "head_camera",
        "frame_indices": frame_indices.tolist(),
        "source_files": [path.name for path in source_files],
        "figure": output.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper-figure", type=Path, required=True)
    args = parser.parse_args()

    aggregate_path = args.aggregate.expanduser().resolve()
    runs_root = args.runs_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    paper_figure = args.paper_figure.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    paper_figure.parent.mkdir(parents=True, exist_ok=True)

    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    if not aggregate["engineering_complete"] or aggregate["complete_case_count"] != 30:
        raise ValueError("Review export requires the complete engineering-valid aggregate")
    reports = list(aggregate["rows"])
    representatives = _select_representatives(reports)

    files: list[dict[str, Any]] = []
    case_metadata: list[dict[str, Any]] = []
    arrays_by_task: dict[str, dict[str, np.ndarray]] = {}
    indices_by_task: dict[str, dict[str, int]] = {}
    for task in ("lift_pot", "pick_dual_bottles", "place_can_basket"):
        report = representatives[task]
        seed = int(report["seed"])
        case_root = runs_root / f"{task}__seed-{seed}"
        pool_path = (
            case_root
            / "artifacts/replan-000/xwam_pool/xwam_paired_candidates.npz"
        )
        with np.load(pool_path, allow_pickle=False) as payload:
            arrays = {
                "candidate_ids": np.asarray(payload["candidate_ids"]),
                "rgb_futures": np.asarray(payload["rgb_futures"], dtype=np.uint8),
                "depth_futures": np.asarray(payload["depth_futures"], dtype=np.uint8),
            }
        candidate_ids = tuple(str(value) for value in arrays["candidate_ids"])
        candidate_indices = {}
        role_rows = {}
        for role in ROLE_ORDER:
            row = _selected_row(report, ROLE_BRANCH[role])
            role_rows[role] = row
            candidate_indices[role] = candidate_ids.index(
                str(row["selected_candidate_id"])
            )
        arrays_by_task[task] = arrays
        indices_by_task[task] = candidate_indices

        for role in ROLE_ORDER:
            candidate_index = candidate_indices[role]
            rgb = arrays["rgb_futures"][candidate_index]
            depth = arrays["depth_futures"][candidate_index]
            for view_index, view_name in enumerate(VIEW_ORDER):
                video = output / (
                    f"video_{task}_seed-{seed}_{role}_{view_name}_rgb.mp4"
                )
                _write_video(video, rgb[:, view_index])
                files.append(
                    {
                        "file": video.name,
                        "kind": "predicted_rgb_video",
                        "task": task,
                        "seed": seed,
                        "role": role,
                        "view": view_name,
                    }
                )
            for modality, frames in (
                ("rgb", _three_view(rgb)),
                ("depth", _three_view(depth)),
            ):
                video = output / (
                    f"video_{task}_seed-{seed}_{role}_three_view_{modality}.mp4"
                )
                _write_video(video, frames)
                files.append(
                    {
                        "file": video.name,
                        "kind": f"predicted_{modality}_three_view_video",
                        "task": task,
                        "seed": seed,
                        "role": role,
                        "view": "head_left_right",
                    }
                )
            for frame_name, frame_index in (
                ("first", 0),
                ("middle", rgb.shape[0] // 2),
                ("last", rgb.shape[0] - 1),
            ):
                frame = output / (
                    f"frame_{task}_seed-{seed}_{role}_{frame_name}_"
                    f"head_camera_rgb.png"
                )
                imageio.imwrite(frame, rgb[frame_index, 0])
                files.append(
                    {
                        "file": frame.name,
                        "kind": "predicted_rgb_frame",
                        "task": task,
                        "seed": seed,
                        "role": role,
                        "view": "head_camera",
                        "source_frame_index": frame_index,
                    }
                )

        for camera, source_value in sorted(report["media"]["files"].items()):
            source = Path(source_value)
            target = output / f"initial_{task}_seed-{seed}_{camera}.png"
            shutil.copy2(source, target)
            files.append(
                {
                    "file": target.name,
                    "kind": "simulator_initial_frame",
                    "task": task,
                    "seed": seed,
                    "role": "shared_initial_state",
                    "view": camera,
                }
            )
        case_metadata.append(
            {
                "task": task,
                "seed": seed,
                "source_report": report["report"],
                "source_report_sha256": report["report_sha256"],
                "source_pool": str(pool_path),
                "source_pool_sha256": _sha256(pool_path),
                "selected_candidate_indices": candidate_indices,
                "selected_candidate_ids": {
                    role: role_rows[role]["selected_candidate_id"]
                    for role in ROLE_ORDER
                },
                "oracle_outcomes": {
                    role: {
                        "coordination_valid": role_rows[role]["coordination_valid"],
                        "task_success_in_horizon": role_rows[role][
                            "task_success_in_horizon"
                        ],
                    }
                    for role in ROLE_ORDER
                },
            }
        )

    figure_task = "pick_dual_bottles"
    figure_case = representatives[figure_task]
    figure_metadata = _make_future_grid(
        arrays=arrays_by_task[figure_task],
        candidate_indices=indices_by_task[figure_task],
        output=paper_figure,
        source_dir=output,
        task=figure_task,
        seed=int(figure_case["seed"]),
    )
    figure_copy = output / paper_figure.name
    shutil.copy2(paper_figure, figure_copy)
    files.append(
        {
            "file": figure_copy.name,
            "kind": "paper_figure_8x2",
            "task": figure_task,
            "seed": int(figure_case["seed"]),
            "role": "oc_vs_future_consensus",
            "view": "head_camera",
        }
    )
    for source_name in figure_metadata["source_files"]:
        files.append(
            {
                "file": source_name,
                "kind": "paper_figure_source_frame",
                "task": figure_task,
                "seed": int(figure_case["seed"]),
                "role": "oc_vs_future_consensus",
                "view": "head_camera",
            }
        )

    source_data = output / "source_data_k_scaling.csv"
    with source_data.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "candidate_count",
                "union_opportunities",
                "future_consensus_interventions",
                "future_consensus_no_effect_interventions",
                "oc_cowam_interventions",
                "oc_cowam_no_effect_interventions",
                "future_consensus_successes",
                "oc_cowam_successes",
                "cluster_sign_test_p_value",
            ),
        )
        writer.writeheader()
        for count in aggregate["candidate_counts"]:
            row = aggregate["scaling"][str(count)]
            fc = row["branch_summary"]["xwam_future_consensus"]
            oc = row["branch_summary"]["xwam_oc_cowam"]
            writer.writerow(
                {
                    "candidate_count": count,
                    "union_opportunities": row["opportunities"]["union"],
                    "future_consensus_interventions": fc["interventions"],
                    "future_consensus_no_effect_interventions": fc[
                        "no_effect_interventions"
                    ],
                    "oc_cowam_interventions": oc["interventions"],
                    "oc_cowam_no_effect_interventions": oc[
                        "no_effect_interventions"
                    ],
                    "future_consensus_successes": fc["task_success_in_horizon"],
                    "oc_cowam_successes": oc["task_success_in_horizon"],
                    "cluster_sign_test_p_value": row[
                        "intervention_cluster_sign_test"
                    ]["exact_two_sided_p_value"],
                }
            )
    files.append({"file": source_data.name, "kind": "source_data"})

    for row in files:
        row["sha256"] = _sha256(output / row["file"])
    manifest = {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-opportunity-scaling-review-v0.1",
        "aggregate": str(aggregate_path),
        "aggregate_sha256": _sha256(aggregate_path),
        "scope": "development-only seed-disjoint K=4/8/16 audit",
        "predicted_future_media": True,
        "predicted_future_media_is_executed_simulator_trajectory": False,
        "selected_action_execution_count": 0,
        "heldout_accessed": False,
        "view_order": list(VIEW_ORDER),
        "global_view": "head_camera",
        "wrist_views": ["left_camera", "right_camera"],
        "video_resolution_per_view": [320, 256],
        "video_resolution_three_view": [960, 256],
        "video_fps": 5,
        "video_crf": 18,
        "representative_cases": case_metadata,
        "paper_figure": figure_metadata,
        "files": files,
        "ok": True,
    }
    manifest_path = output / "00_README.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    checksum = output / "99_SHA256SUMS.txt"
    checksum_files = sorted(path for path in output.iterdir() if path != checksum)
    checksum.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in checksum_files),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output),
                "file_count": len(list(output.iterdir())),
                "paper_figure": str(paper_figure),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
