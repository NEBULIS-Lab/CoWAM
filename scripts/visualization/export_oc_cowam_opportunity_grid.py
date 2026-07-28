#!/usr/bin/env python3
"""Export the bounded OC-CoWAM opportunity case as a flat review package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_sampled_frames(path: Path, count: int) -> tuple[list[np.ndarray], list[int]]:
    reader = imageio.get_reader(path)
    try:
        frame_count = int(reader.count_frames())
        indices = np.rint(np.linspace(0, frame_count - 1, count)).astype(int).tolist()
        frames = [np.asarray(reader.get_data(index), dtype=np.uint8) for index in indices]
    finally:
        reader.close()
    return frames, indices


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def _make_grid(
    rows: tuple[tuple[str, tuple[int, int, int], list[np.ndarray]], ...],
    output: Path,
) -> None:
    tile_width, tile_height = 448, 336
    column_header = 46
    row_header = 54
    width = tile_width * 8
    height = column_header + len(rows) * (row_header + tile_height)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    header_font = _font(26, bold=True)
    row_font = _font(30, bold=True)
    for index in range(8):
        label = f"{round(100 * index / 7):d}%"
        box = draw.textbbox((0, 0), label, font=header_font)
        x = index * tile_width + (tile_width - (box[2] - box[0])) // 2
        draw.text((x, 8), label, fill=(35, 35, 35), font=header_font)
    for row_index, (label, color, frames) in enumerate(rows):
        y = column_header + row_index * (row_header + tile_height)
        draw.rectangle((0, y, width, y + row_header), fill=color)
        draw.text((18, y + 9), label, fill="white", font=row_font)
        for column_index, frame in enumerate(frames):
            tile = Image.fromarray(frame).resize(
                (tile_width, tile_height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(
                tile,
                (
                    column_index * tile_width,
                    y + row_header,
                ),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--paper-figure", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, required=True)
    args = parser.parse_args()

    source_root = args.source_root.expanduser().resolve()
    source_report = args.source_report.expanduser().resolve()
    paper_figure = args.paper_figure.expanduser().resolve()
    review_root = args.review_root.expanduser().resolve()
    if review_root.exists() and any(review_root.iterdir()):
        raise FileExistsError(f"Refusing non-empty review folder: {review_root}")
    review_root.mkdir(parents=True, exist_ok=True)

    prefixes = {
        "policy_top1": "persisted_oracle_lift_pot_s125001_d03_c00",
        "oc_cowam": "persisted_oracle_lift_pot_s125001_d03_c01",
    }
    sampled = {}
    sampled_indices = {}
    for role, prefix in prefixes.items():
        video = source_root / f"{prefix}__front_camera.mp4"
        frames, indices = _read_sampled_frames(video, 8)
        sampled[role] = frames
        sampled_indices[role] = indices
        for index, (frame, source_index) in enumerate(zip(frames, indices, strict=True)):
            imageio.imwrite(
                review_root
                / (
                    f"frame_{role}_lift_pot_s125001_d03_"
                    f"sample-{index:02d}_source-{source_index:04d}.png"
                ),
                frame,
            )

    _make_grid(
        (
            ("Policy Top-1: object inconsistency, task failure", (147, 39, 44), sampled["policy_top1"]),
            ("OC-CoWAM: coordination valid, task success", (24, 111, 78), sampled["oc_cowam"]),
        ),
        paper_figure,
    )
    shutil.copy2(paper_figure, review_root / "figure_oc_cowam_opportunity_8x2.png")

    copied_videos = []
    for role, prefix in prefixes.items():
        for camera in ("head_camera", "front_camera", "left_camera", "right_camera", "composite"):
            source = source_root / f"{prefix}__{camera}.mp4"
            destination = review_root / (
                f"video_{role}_lift_pot_s125001_d03_{camera}.mp4"
            )
            shutil.copy2(source, destination)
            copied_videos.append(str(destination))

    report = json.loads(source_report.read_text(encoding="utf-8"))
    metadata = {
        "schema_version": "0.1.0",
        "experiment_id": "OC-CoWAM-paper-opportunity-visual-v0.1",
        "task": "lift_pot",
        "seed": 125001,
        "decision_index": 3,
        "rows": [
            {
                "role": "policy_top1",
                "candidate_index": 0,
                "coordination_valid": False,
                "task_success": False,
                "failure_mode": "object_consistency",
                "sampled_source_frames": sampled_indices["policy_top1"],
            },
            {
                "role": "oc_cowam",
                "candidate_index": 1,
                "coordination_valid": True,
                "task_success": True,
                "failure_mode": None,
                "sampled_source_frames": sampled_indices["oc_cowam"],
            },
        ],
        "source_report": str(source_report),
        "source_report_sha256": _sha256(source_report),
        "source_evidence_scope": report["evidence_scope"],
        "states_rendered_from_persisted_oracle_trajectory": bool(
            report["states_rendered_from_persisted_oracle_trajectory"]
        ),
        "dynamics_reexecuted": bool(report["dynamics_reexecuted"]),
        "heldout_evaluation_claim_allowed": bool(
            report["heldout_evaluation_claim_allowed"]
        ),
        "paper_figure": str(paper_figure),
        "copied_videos": copied_videos,
        "development_only": True,
    }
    metadata_path = review_root / "00_README.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    files = sorted(path for path in review_root.iterdir() if path.is_file())
    checksums = review_root / "99_SHA256SUMS.txt"
    checksums.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in files),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "paper_figure": str(paper_figure),
                "review_root": str(review_root),
                "file_count": len(files) + 1,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
