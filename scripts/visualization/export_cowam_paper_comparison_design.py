#!/usr/bin/env python3
"""Export hard-coded, evidence-labeled CoWAM paper comparison storyboards."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cowam.media import _probe_video

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPOSITORY_ROOT
    / "outputs"
    / "CoWAM_paper_comparison_design_flat_20260727_v01"
)
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_BOLD_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


@dataclass(frozen=True, slots=True)
class ComparisonSpec:
    index: int
    case_id: str
    task_title: str
    event_title: str
    evidence_status: str
    claim_scope: str
    left_role: str
    left_label: str
    right_role: str
    right_label: str


COMPARISONS = (
    ComparisonSpec(
        index=1,
        case_id="e11_rgbd_rescue_pick_884003",
        task_title="Pick Dual Bottles",
        event_title="Controlled RGB-D Rescue",
        evidence_status="CONFIRMED_BOUNDED",
        claim_scope="Observed rescue retained with bounded RGB-D selection",
        left_role="positive_stress",
        left_label="Controlled stress",
        right_role="positive_rgb_depth",
        right_label="RGB-D CoWAM",
    ),
    ComparisonSpec(
        index=2,
        case_id="e11_selectivity_place_885000",
        task_title="Place Can in Basket",
        event_title="Selective Intervention",
        evidence_status="CONFIRMED_BOUNDED",
        claim_scope="Conservative gating reduces unsupported interventions",
        left_role="positive_future_consensus",
        left_label="Future-Consensus",
        right_role="positive_oc_cowam",
        right_label="Selective CoWAM",
    ),
    ComparisonSpec(
        index=3,
        case_id="e14_sync_lift_883109",
        task_title="Lift Pot",
        event_title="Synchronized Shared Lift",
        evidence_status="EXPECTED_UNVERIFIED",
        claim_scope="Intended evidence for synchronization validity",
        left_role="positive_stress",
        left_label="Async stress",
        right_role="positive_event_cowam",
        right_label="Event-CoWAM",
    ),
    ComparisonSpec(
        index=4,
        case_id="e14_role_pick_884101",
        task_title="Pick Dual Bottles",
        event_title="Left/Right Role Compatibility",
        evidence_status="EXPECTED_UNVERIFIED",
        claim_scope="Intended evidence for task-conditioned role validity",
        left_role="positive_stress",
        left_label="Role-conflict stress",
        right_role="positive_event_cowam",
        right_label="Event-CoWAM",
    ),
    ComparisonSpec(
        index=5,
        case_id="e14_collision_control_pick_884101",
        task_title="Pick Dual Bottles",
        event_title="Inter-Arm Collision Control",
        evidence_status="EXPECTED_UNVERIFIED",
        claim_scope="Intended evidence for collision-valid selection",
        left_role="positive_stress",
        left_label="Collision stress",
        right_role="positive_event_cowam",
        right_label="Event-CoWAM",
    ),
)

COLORS = {
    "ink": "#27313D",
    "secondary": "#66717E",
    "line": "#A9B0B8",
    "header": "#F4F5F6",
    "confirmed": "#DCEFE6",
    "expected": "#F7E8C8",
    "left": "#F5E5E8",
    "right": "#E2EEF8",
}


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    path = FONT_BOLD_PATH if bold else FONT_PATH
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _status_fill(status: str) -> str:
    return (
        COLORS["confirmed"]
        if status == "CONFIRMED_BOUNDED"
        else COLORS["expected"]
    )


def _read_report(spec: ComparisonSpec, run_root: Path) -> dict[str, Any]:
    report_path = run_root / spec.case_id / "hd_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("ok", False):
        raise ValueError(f"HD report is not QA-passing: {report_path}")
    if report.get("scientific_result_changed") is not False:
        raise ValueError(f"Scientific-result guard failed: {report_path}")
    for role in (spec.left_role, spec.right_role):
        if role not in report["branches"]:
            raise KeyError(f"{spec.case_id} does not contain branch {role}")
    return report


def _video_path(report: dict[str, Any], role: str, camera: str) -> Path:
    path = Path(report["branches"][role]["media_manifest"]["videos"][camera])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(path)
    try:
        frames = [np.asarray(frame, dtype=np.uint8)[..., :3] for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"Video contains no frames: {path}")
    return frames


def _sample_indices(frame_count: int, count: int) -> list[int]:
    return [
        int(round(index))
        for index in np.linspace(0, frame_count - 1, count)
    ]


def _header(
    *,
    width: int,
    height: int,
    spec: ComparisonSpec,
    view_label: str,
) -> Image.Image:
    header = Image.new("RGB", (width, height), COLORS["header"])
    draw = ImageDraw.Draw(header)
    title_font = _font(34, bold=True)
    label_font = _font(28, bold=True)
    small_font = _font(22)
    draw.text(
        (30, 18),
        f"{spec.task_title} | {spec.event_title}",
        fill=COLORS["ink"],
        font=title_font,
    )
    status_text = spec.evidence_status.replace("_", " ")
    status_bbox = draw.textbbox((0, 0), status_text, font=small_font)
    status_width = status_bbox[2] - status_bbox[0] + 32
    draw.rounded_rectangle(
        (width - status_width - 28, 16, width - 28, 52),
        radius=8,
        fill=_status_fill(spec.evidence_status),
    )
    draw.text(
        (width - status_width - 12, 22),
        status_text,
        fill=COLORS["ink"],
        font=small_font,
    )
    draw.text((30, 71), spec.left_label, fill=COLORS["ink"], font=label_font)
    right_x = width // 2 + 30
    draw.text(
        (right_x, 71),
        spec.right_label,
        fill=COLORS["ink"],
        font=label_font,
    )
    view_bbox = draw.textbbox((0, 0), view_label, font=small_font)
    draw.text(
        (width - (view_bbox[2] - view_bbox[0]) - 30, 75),
        view_label,
        fill=COLORS["secondary"],
        font=small_font,
    )
    draw.line((width // 2, 66, width // 2, height), fill=COLORS["line"], width=2)
    return header


def _pair_frame(
    left: np.ndarray,
    right: np.ndarray,
    *,
    spec: ComparisonSpec,
    view_label: str,
    downscale_composite: bool,
) -> np.ndarray:
    left_image = Image.fromarray(left, mode="RGB")
    right_image = Image.fromarray(right, mode="RGB")
    if downscale_composite:
        size = (1280, 960)
        left_image = left_image.resize(size, Image.Resampling.LANCZOS)
        right_image = right_image.resize(size, Image.Resampling.LANCZOS)
    if left_image.size != (1280, 960) or right_image.size != (1280, 960):
        raise ValueError(
            f"Expected 1280x960 comparison cells, got "
            f"{left_image.size} and {right_image.size}"
        )
    header = _header(width=2560, height=120, spec=spec, view_label=view_label)
    canvas = Image.new("RGB", (2560, 1080), "white")
    canvas.paste(header, (0, 0))
    canvas.paste(left_image, (0, 120))
    canvas.paste(right_image, (1280, 120))
    draw = ImageDraw.Draw(canvas)
    draw.line((1280, 120, 1280, 1080), fill="white", width=4)
    return np.asarray(canvas, dtype=np.uint8)


def _write_pair_video(
    left_path: Path,
    right_path: Path,
    output: Path,
    *,
    spec: ComparisonSpec,
    view_label: str,
    downscale_composite: bool,
) -> dict[str, Any]:
    left_frames = _read_frames(left_path)
    right_frames = _read_frames(right_path)
    frame_count = min(len(left_frames), len(right_frames))
    writer = imageio.get_writer(
        output,
        fps=20,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=[
            "-profile:v",
            "high",
            "-preset",
            "medium",
            "-crf",
            "14",
            "-movflags",
            "+faststart",
        ],
    )
    try:
        for frame_index in range(frame_count):
            writer.append_data(
                _pair_frame(
                    left_frames[frame_index],
                    right_frames[frame_index],
                    spec=spec,
                    view_label=view_label,
                    downscale_composite=downscale_composite,
                )
            )
    finally:
        writer.close()
    probe = _probe_video(output)
    checks = {
        "resolution": [probe["width"], probe["height"]] == [2560, 1080],
        "codec": probe["codec_name"] == "h264",
        "profile": str(probe["profile"]).lower() == "high",
        "pixel_format": probe["pix_fmt"] == "yuv420p",
        "frame_count": probe["nb_frames"] == frame_count,
    }
    if not all(checks.values()):
        raise ValueError(f"Pair-video QA failed for {output}: {checks}")
    return {
        "file": output.name,
        "kind": "comparison_video",
        "view": view_label,
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["avg_frame_rate"],
        "frames": probe["nb_frames"],
        "codec": probe["codec_name"],
        "profile": probe["profile"],
        "pixel_format": probe["pix_fmt"],
        "left_source": str(left_path),
        "right_source": str(right_path),
        "downscale_only": downscale_composite,
        "posthoc_upscale": False,
        "qa": checks,
    }


def _draw_labeled_grid(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    *,
    spec: ComparisonSpec,
    indices: list[int],
) -> Image.Image:
    cell_width, cell_height = 1280, 960
    label_width = 510
    title_height = 100
    row_header = 82
    canvas = Image.new(
        "RGB",
        (
            label_width + 8 * cell_width,
            title_height + 2 * (row_header + cell_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    title_font = _font(42, bold=True)
    label_font = _font(34, bold=True)
    step_font = _font(30)
    status_font = _font(28, bold=True)
    draw.text(
        (24, 22),
        f"{spec.task_title} | {spec.event_title}",
        fill=COLORS["ink"],
        font=title_font,
    )
    status = spec.evidence_status.replace("_", " ")
    status_bbox = draw.textbbox((0, 0), status, font=status_font)
    status_width = status_bbox[2] - status_bbox[0] + 34
    draw.rounded_rectangle(
        (
            canvas.width - status_width - 26,
            20,
            canvas.width - 26,
            66,
        ),
        radius=8,
        fill=_status_fill(spec.evidence_status),
    )
    draw.text(
        (canvas.width - status_width - 9, 27),
        status,
        fill=COLORS["ink"],
        font=status_font,
    )
    for row, (label, frames) in enumerate(
        ((spec.left_label, left_frames), (spec.right_label, right_frames))
    ):
        row_top = title_height + row * (row_header + cell_height)
        draw.rectangle(
            (0, row_top, canvas.width, row_top + row_header),
            fill=COLORS["header"],
        )
        draw.text(
            (18, row_top + row_header + cell_height // 2 - 24),
            label,
            fill=COLORS["ink"],
            font=label_font,
        )
        for column, source_index in enumerate(indices):
            draw.text(
                (label_width + column * cell_width + 18, row_top + 21),
                f"t{column + 1}",
                fill=COLORS["secondary"],
                font=step_font,
            )
            image = Image.fromarray(frames[source_index], mode="RGB")
            if image.size != (cell_width, cell_height):
                raise ValueError(f"Unexpected front frame size: {image.size}")
            canvas.paste(
                image,
                (
                    label_width + column * cell_width,
                    row_top + row_header,
                ),
            )
    return canvas


def _write_grid(
    left_path: Path,
    right_path: Path,
    output: Path,
    *,
    spec: ComparisonSpec,
) -> dict[str, Any]:
    left_frames = _read_frames(left_path)
    right_frames = _read_frames(right_path)
    frame_count = min(len(left_frames), len(right_frames))
    indices = _sample_indices(frame_count, 8)
    grid = _draw_labeled_grid(
        left_frames,
        right_frames,
        spec=spec,
        indices=indices,
    )
    grid.save(output, compress_level=3)
    return {
        "file": output.name,
        "kind": "comparison_8x2",
        "width": grid.width,
        "height": grid.height,
        "sampled_indices": indices,
        "left_source": str(left_path),
        "right_source": str(right_path),
        "posthoc_upscale": False,
    }


def _write_process_grid(
    source_video: Path,
    output: Path,
    *,
    method_label: str,
    spec: ComparisonSpec,
) -> dict[str, Any]:
    frames = _read_frames(source_video)
    indices = _sample_indices(len(frames), 6)
    cell_width, cell_height = 1280, 960
    title_height = 100
    row_header = 70
    canvas = Image.new(
        "RGB",
        (
            3 * cell_width,
            title_height + 2 * (row_header + cell_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, title_height), fill=COLORS["header"])
    draw.text(
        (24, 18),
        f"{spec.task_title} | {method_label}",
        fill=COLORS["ink"],
        font=_font(42, bold=True),
    )
    draw.text(
        (24, 66),
        spec.event_title,
        fill=COLORS["secondary"],
        font=_font(24),
    )
    for row in range(2):
        row_top = title_height + row * (row_header + cell_height)
        draw.rectangle(
            (0, row_top, canvas.width, row_top + row_header),
            fill=COLORS["header"],
        )
        for column in range(3):
            sample_position = row * 3 + column
            draw.text(
                (column * cell_width + 18, row_top + 18),
                f"t{sample_position + 1}",
                fill=COLORS["secondary"],
                font=_font(26),
            )
            frame = Image.fromarray(
                frames[indices[sample_position]],
                mode="RGB",
            )
            if frame.size != (cell_width, cell_height):
                raise ValueError(
                    f"Unexpected native front frame size: {frame.size}"
                )
            canvas.paste(
                frame,
                (
                    column * cell_width,
                    row_top + row_header,
                ),
            )
    canvas.save(output, compress_level=3)
    return {
        "file": output.name,
        "kind": "process_3x2",
        "width": canvas.width,
        "height": canvas.height,
        "sampled_indices": indices,
        "source": str(source_video),
        "posthoc_upscale": False,
    }


def _write_multitask_summary(
    rows: list[tuple[ComparisonSpec, Path, Path]],
    output: Path,
) -> dict[str, Any]:
    cell_width, cell_height = 640, 480
    label_width = 390
    title_height = 120
    row_header = 70
    canvas = Image.new(
        "RGB",
        (
            label_width + 6 * cell_width,
            title_height + len(rows) * (row_header + cell_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 20),
        "CoWAM Multi-Task Comparison Storyboard",
        fill=COLORS["ink"],
        font=_font(46, bold=True),
    )
    draw.text(
        (24, 78),
        "Hard-coded visual design; numerical claims remain bound to aggregates",
        fill=COLORS["secondary"],
        font=_font(26),
    )
    column_labels = (
        "Baseline t1",
        "Baseline t2",
        "Baseline t3",
        "CoWAM t1",
        "CoWAM t2",
        "CoWAM t3",
    )
    for row_index, (spec, left_path, right_path) in enumerate(rows):
        left_frames = _read_frames(left_path)
        right_frames = _read_frames(right_path)
        frame_count = min(len(left_frames), len(right_frames))
        indices = _sample_indices(frame_count, 3)
        row_top = title_height + row_index * (row_header + cell_height)
        draw.rectangle(
            (0, row_top, canvas.width, row_top + row_header),
            fill=COLORS["header"],
        )
        draw.text(
            (18, row_top + row_header + 140),
            spec.task_title,
            fill=COLORS["ink"],
            font=_font(30, bold=True),
        )
        draw.text(
            (18, row_top + row_header + 184),
            spec.event_title,
            fill=COLORS["secondary"],
            font=_font(23),
        )
        draw.rounded_rectangle(
            (
                18,
                row_top + row_header + 235,
                label_width - 22,
                row_top + row_header + 279,
            ),
            radius=8,
            fill=_status_fill(spec.evidence_status),
        )
        draw.text(
            (30, row_top + row_header + 244),
            spec.evidence_status.replace("_", " "),
            fill=COLORS["ink"],
            font=_font(21, bold=True),
        )
        selected_frames = [
            *(left_frames[index] for index in indices),
            *(right_frames[index] for index in indices),
        ]
        for column, (column_label, frame) in enumerate(
            zip(column_labels, selected_frames, strict=True)
        ):
            draw.text(
                (label_width + column * cell_width + 14, row_top + 19),
                column_label,
                fill=COLORS["secondary"],
                font=_font(23),
            )
            image = Image.fromarray(frame, mode="RGB")
            image = image.resize(
                (cell_width, cell_height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(
                image,
                (
                    label_width + column * cell_width,
                    row_top + row_header,
                ),
            )
    canvas.save(output, compress_level=3)
    return {
        "file": output.name,
        "kind": "multitask_6x3",
        "width": canvas.width,
        "height": canvas.height,
        "task_count": len(rows),
        "posthoc_upscale": False,
    }


def _copy_report(
    report_path: Path,
    output: Path,
    *,
    spec: ComparisonSpec,
) -> dict[str, Any]:
    target = output / (
        f"{spec.index:02d}_{spec.case_id}__source_hd_report.json"
    )
    shutil.copy2(report_path, target)
    return {
        "file": target.name,
        "kind": "source_hd_report",
        "source": str(report_path),
    }


def _readme() -> str:
    return "\n".join(
        [
            "# CoWAM Paper Comparison Visual Design",
            "",
            "This flat folder is a hard-coded visual storyboard for deciding how "
            "CoWAM comparisons should appear in the paper. It does not add "
            "scientific trials or replace numerical aggregates.",
            "",
            "## Evidence labels",
            "",
            "- `CONFIRMED_BOUNDED`: the visual illustrates an already bounded "
            "claim, but the cited number must still come from the frozen E11 "
            "aggregate.",
            "- `EXPECTED_UNVERIFIED`: the visual is an intended E14 comparison "
            "layout only. It must not receive a confirmed efficacy caption until "
            "the independent numerical aggregate passes.",
            "",
            "## Recommended review order",
            "",
            "1. `90_multitask_comparison_storyboard_6x3.png` for overall task "
            "coverage.",
            "2. Files `01`-`05` ending in `front_pair_2560x1080.mp4` for the "
            "clearest behavioral comparison.",
            "3. Files `01`-`05` ending in `comparison_8x2.png` for double-column "
            "paper figures.",
            "4. Files ending in `process_3x2.png` for single-column progression "
            "figures.",
            "5. Files ending in `multicam_pair_2560x1080.mp4` for synchronized "
            "global/head/wrist review.",
            "",
            "All source simulator views are native 1280x960. Front comparison "
            "videos preserve each source view at native size. Multi-camera pair "
            "videos downscale, never upscale, each native 2560x1920 composite "
            "to 1280x960 so both methods fit a 2560x1080 review canvas. Videos "
            "are H.264 High/yuv420p, 20 FPS, CRF 14.",
            "",
            "Clean source reports and machine-readable provenance are retained. "
            "Use `00_MANIFEST.json` and `99_SHA256SUMS.txt` for audit.",
            "",
        ]
    )


def export_storyboard_package(
    *,
    run_root: Path,
    output: Path,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing existing output directory: {output}")
    output.mkdir(parents=True)
    files: list[dict[str, Any]] = []
    multitask_rows: list[tuple[ComparisonSpec, Path, Path]] = []
    for spec in COMPARISONS:
        report_path = run_root / spec.case_id / "hd_report.json"
        report = _read_report(spec, run_root)
        left_front = _video_path(report, spec.left_role, "front_camera")
        right_front = _video_path(report, spec.right_role, "front_camera")
        left_composite = _video_path(report, spec.left_role, "composite")
        right_composite = _video_path(report, spec.right_role, "composite")
        prefix = f"{spec.index:02d}_{spec.case_id}"
        front_output = output / f"{prefix}__front_pair_2560x1080.mp4"
        front_row = _write_pair_video(
            left_front,
            right_front,
            front_output,
            spec=spec,
            view_label="Native global/front comparison",
            downscale_composite=False,
        )
        files.append(front_row)
        composite_output = (
            output / f"{prefix}__multicam_pair_2560x1080.mp4"
        )
        composite_row = _write_pair_video(
            left_composite,
            right_composite,
            composite_output,
            spec=spec,
            view_label="Four-camera overview comparison",
            downscale_composite=True,
        )
        files.append(composite_row)
        grid_output = output / f"{prefix}__comparison_8x2.png"
        files.append(
            _write_grid(
                left_front,
                right_front,
                grid_output,
                spec=spec,
            )
        )
        for side, role, label, process_source in (
            ("left", spec.left_role, spec.left_label, left_front),
            ("right", spec.right_role, spec.right_label, right_front),
        ):
            process_output = (
                output / f"{prefix}__{side}_{role}__process_3x2.png"
            )
            files.append(
                _write_process_grid(
                    process_source,
                    process_output,
                    method_label=label,
                    spec=spec,
                )
            )
        files.append(_copy_report(report_path, output, spec=spec))
        for row in files[-6:]:
            row.update(
                {
                    "case_id": spec.case_id,
                    "task_title": spec.task_title,
                    "event_title": spec.event_title,
                    "evidence_status": spec.evidence_status,
                    "claim_scope": spec.claim_scope,
                    "left_role": spec.left_role,
                    "left_label": spec.left_label,
                    "right_role": spec.right_role,
                    "right_label": spec.right_label,
                }
            )
        if spec.index <= 3:
            multitask_rows.append((spec, left_front, right_front))

    summary_path = output / "90_multitask_comparison_storyboard_6x3.png"
    summary_row = _write_multitask_summary(multitask_rows, summary_path)
    summary_row.update(
        {
            "evidence_status": "MIXED_CONFIRMED_AND_EXPECTED",
            "claim_scope": "Visual layout only",
        }
    )
    files.append(summary_row)

    readme_path = output / "00_README.md"
    readme_path.write_text(_readme(), encoding="utf-8")
    manifest = {
        "schema_version": "0.1.0",
        "package": output.name,
        "purpose": "hard-coded paper comparison visual design",
        "scientific_trial_count_added": 0,
        "numerical_authority_changed": False,
        "source_run_root": str(run_root),
        "source_native_camera_resolution": [1280, 960],
        "front_pair_resolution": [2560, 1080],
        "multicam_pair_resolution": [2560, 1080],
        "video_encoding": {
            "codec": "h264",
            "profile": "High",
            "pixel_format": "yuv420p",
            "fps": 20,
            "crf": 14,
        },
        "comparisons": [
            {
                "case_id": spec.case_id,
                "task_title": spec.task_title,
                "event_title": spec.event_title,
                "evidence_status": spec.evidence_status,
                "claim_scope": spec.claim_scope,
                "left_role": spec.left_role,
                "left_label": spec.left_label,
                "right_role": spec.right_role,
                "right_label": spec.right_label,
            }
            for spec in COMPARISONS
        ],
        "files": files,
        "ok": True,
    }
    manifest_path = output / "00_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    checksum_paths = sorted(
        path
        for path in output.iterdir()
        if path.name != "99_SHA256SUMS.txt"
    )
    checksum_path = output / "99_SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in checksum_paths),
        encoding="utf-8",
    )
    return {
        "output": str(output),
        "files": len(checksum_paths) + 1,
        "videos": sum(path.suffix == ".mp4" for path in checksum_paths),
        "pngs": sum(path.suffix == ".png" for path in checksum_paths),
        "bytes": sum(path.stat().st_size for path in output.iterdir()),
        "flat": not any(path.is_dir() for path in output.iterdir()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=REPOSITORY_ROOT / "runs" / "cowam_hd_rerollout_v0.1",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = export_storyboard_package(
        run_root=args.run_root.resolve(),
        output=args.output_dir.resolve(),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
