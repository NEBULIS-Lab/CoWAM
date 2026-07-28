#!/usr/bin/env python3
"""Build one flat review folder from all QA-passing CoWAM HD rerollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(
    source: Path,
    output: Path,
    *,
    case: dict[str, Any],
    role: str,
    kind: str,
) -> dict[str, Any]:
    prefix = (
        f"hdv01__{case['evidence_status'].lower()}__{case['case_id']}"
        f"__{role}__"
    )
    target = output / f"{prefix}{source.name}"
    if target.exists():
        raise FileExistsError(f"Duplicate curated filename: {target.name}")
    shutil.copy2(source, target)
    return {
        "file": target.name,
        "sha256": _sha256(target),
        "bytes": target.stat().st_size,
        "case_id": case["case_id"],
        "claim_group": case["claim_group"],
        "evidence_status": case["evidence_status"],
        "task": case["task"],
        "seed": case["seed"],
        "role": role,
        "kind": kind,
        "source": str(source),
    }


def _copy_path(
    raw_path: str,
    output: Path,
    *,
    case: dict[str, Any],
    role: str,
    kind: str,
) -> dict[str, Any]:
    source = Path(raw_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return _copy(source, output, case=case, role=role, kind=kind)


def _font(size: int) -> ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _display_label(value: str) -> str:
    labels = {
        "positive_stress": "Stress candidate",
        "positive_event_cowam": "Event CoWAM",
        "positive_rgb_depth": "RGB-D CoWAM",
        "positive_future_consensus": "Future-Consensus",
        "positive_policy_top1": "Policy Top-1",
        "positive_event_contract_only": "Contract-only",
        "negative_event_cowam": "Event CoWAM",
        "negative_future_consensus": "Future-Consensus",
        "negative_baseline": "Policy Top-1",
        "stages_1_to_3": "Stages 1-3",
        "stages_4_to_6": "Stages 4-6",
    }
    return labels.get(value, value.replace("_", " "))


def _annotate_grid(
    source: Path,
    *,
    row_labels: tuple[str, ...],
    column_labels: tuple[str, ...],
) -> Path:
    image = Image.open(source).convert("RGB")
    columns = len(column_labels)
    rows = len(row_labels)
    if image.width % columns or image.height % rows:
        raise ValueError(f"Grid dimensions are inconsistent: {source}")
    cell_width = image.width // columns
    cell_height = image.height // rows
    font_size = max(40, int(round(cell_width * 0.0875)))
    label_font = _font(font_size)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1), "white"))
    left_margin = (
        max(
            measure.textbbox(
                (0, 0),
                _display_label(row_label),
                font=label_font,
            )[2]
            for row_label in row_labels
        )
        + 24
        if rows > 1
        else 0
    )
    header_height = int(round(font_size * 1.6))
    canvas = Image.new(
        "RGB",
        (
            left_margin + image.width,
            rows * (header_height + cell_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for row, row_label in enumerate(row_labels):
        source_top = row * cell_height
        target_top = row * (header_height + cell_height)
        canvas.paste(
            image.crop((0, source_top, image.width, source_top + cell_height)),
            (left_margin, target_top + header_height),
        )
        if left_margin:
            draw.text(
                (
                    12,
                    target_top + header_height + cell_height // 2 - font_size // 2,
                ),
                _display_label(row_label),
                fill="black",
                font=label_font,
            )
        for column, column_label in enumerate(column_labels):
            text_x = left_margin + column * cell_width + 12
            draw.text(
                (text_x, target_top + 7),
                column_label,
                fill="black",
                font=label_font,
            )
    target = source.with_name(f"{source.stem}__annotated.png")
    canvas.save(target, compress_level=3)
    return target


def _generated_row(
    path: Path,
    *,
    source: Path,
    case: dict[str, Any],
    role: str,
    kind: str,
) -> dict[str, Any]:
    return {
        "file": path.name,
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "case_id": case["case_id"],
        "claim_group": case["claim_group"],
        "evidence_status": case["evidence_status"],
        "task": case["task"],
        "seed": case["seed"],
        "role": role,
        "kind": kind,
        "source": str(source),
    }


def _readme(
    *,
    case_count: int,
    rows: list[dict[str, Any]],
    status_counts: Counter[str],
) -> str:
    kind_counts = Counter(str(row["kind"]) for row in rows)
    return "\n".join(
        [
            "# CoWAM Native-HD Flat Review Package",
            "",
            f"This flat folder contains {len(rows)} audited files from "
            f"{case_count} rerollout cases.",
            "",
            "All simulator videos are native 1280x960 per camera; composites are "
            "native 2560x1920 2x2 grids. Encoding is H.264 High, yuv420p, 20 FPS, "
            "CRF 14. No post-hoc upscaling is used.",
            "",
            "Review confirmed RGB-D/selectivity files first. Files marked "
            "`e14_pending_aggregate` are broader coordination choices but must not "
            "receive confirmed-result captions until the numerical E14 aggregate "
            "passes independently.",
            "",
            "Recommended visual order: `comparison_8x2`, `process_3x2`, "
            "`composite_video`, `front_camera_video`, then synchronized head and "
            "wrist views. Wrist views are true robot-mounted cameras and can become "
            "background-dominant at some poses; the global/front view records the "
            "complete task.",
            "",
            "Paper figure contract: use `process_3x2` for a single-column task "
            "progression and `comparison_8x2` for a double-column candidate "
            "comparison. These image plates establish synchronized task context, "
            "decision diversity, and qualitative behavior only; numerical claims "
            "must cite the frozen aggregate tables. Both clean and annotated "
            "versions are retained so publication typography can be adjusted "
            "without rerendering the simulator.",
            "",
            "## Inventory",
            "",
            *[
                f"- `{key}`: {value}"
                for key, value in sorted(kind_counts.items())
            ],
            "",
            "## Evidence Labels",
            "",
            *[
                f"- `{key}`: {value} files"
                for key, value in sorted(status_counts.items())
            ],
            "",
            "The HD rerollout is qualitative only. Frozen source reports remain "
            "the numerical authorities.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    aggregate = _read_json(args.aggregate)
    if not aggregate.get("ok", False):
        raise ValueError("Refusing to curate an incomplete or failed aggregate")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing output directory: {output}")
    output.mkdir(parents=True)

    rows: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for case in aggregate["cases"]:
        report = _read_json(Path(case["report"]))
        for role, branch in sorted(report["branches"].items()):
            if not branch.get("eligible_for_paper_selection", False):
                continue
            manifest = branch["media_manifest"]
            for camera, raw_path in sorted(manifest["videos"].items()):
                rows.append(
                    _copy_path(
                        raw_path,
                        output,
                        case=case,
                        role=role,
                        kind=f"{camera}_video",
                    )
                )
            for raw_path in manifest["screenshots"]:
                camera = Path(raw_path).stem.rsplit("__", 1)[-1]
                rows.append(
                    _copy_path(
                        raw_path,
                        output,
                        case=case,
                        role=role,
                        kind=f"event_{camera}_png",
                    )
                )
            sources = branch["paper_sources"]
            for raw_path in sources["raw_paths"]:
                rows.append(
                    _copy_path(
                        raw_path,
                        output,
                        case=case,
                        role=role,
                        kind="paper_source_front_camera_png",
                    )
                )
            process_row = _copy_path(
                sources["process_grid_path"],
                output,
                case=case,
                role=role,
                kind="process_3x2",
            )
            rows.append(process_row)
            process_path = output / process_row["file"]
            annotated_process = _annotate_grid(
                process_path,
                row_labels=("stages_1_to_3", "stages_4_to_6"),
                column_labels=("early", "middle", "late"),
            )
            rows.append(
                _generated_row(
                    annotated_process,
                    source=process_path,
                    case=case,
                    role=role,
                    kind="process_3x2_annotated",
                )
            )
            qa_path = Path(branch["hd_media_qa_path"])
            rows.append(
                _copy(
                    qa_path,
                    output,
                    case=case,
                    role=role,
                    kind="hd_media_qa_json",
                )
            )
            manifest_path = Path(manifest["manifest_path"])
            rows.append(
                _copy(
                    manifest_path,
                    output,
                    case=case,
                    role=role,
                    kind="media_manifest_json",
                )
            )
        for comparison in report["comparisons"]:
            comparison_role = (
                f"{comparison['left_role']}-vs-{comparison['right_role']}"
            )
            comparison_row = _copy_path(
                comparison["path"],
                output,
                case=case,
                role=comparison_role,
                kind="comparison_8x2",
            )
            rows.append(comparison_row)
            comparison_path = output / comparison_row["file"]
            annotated_comparison = _annotate_grid(
                comparison_path,
                row_labels=(
                    comparison["left_role"],
                    comparison["right_role"],
                ),
                column_labels=tuple(f"t{index}" for index in range(1, 9)),
            )
            rows.append(
                _generated_row(
                    annotated_comparison,
                    source=comparison_path,
                    case=case,
                    role=comparison_role,
                    kind="comparison_8x2_annotated",
                )
            )
        rows.append(
            _copy(
                Path(case["report"]),
                output,
                case=case,
                role="all-branches",
                kind="hd_report_json",
            )
        )
        status_counts[str(case["evidence_status"]).lower()] += sum(
            row["case_id"] == case["case_id"] for row in rows
        )

    readme_path = output / "00_README_REVIEW_SCOPE.md"
    readme_path.write_text(
        _readme(
            case_count=len(aggregate["cases"]),
            rows=rows,
            status_counts=status_counts,
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "0.1.0",
        "experiment_id": "CoWAM-paper-HD-flat-review-v0.1",
        "aggregate": str(args.aggregate.resolve()),
        "aggregate_sha256": _sha256(args.aggregate),
        "flat_directory": str(output),
        "native_source_resolution": [1280, 960],
        "native_composite_resolution": [2560, 1920],
        "posthoc_upscale": False,
        "file_count_excluding_control_files": len(rows),
        "kind_counts": dict(Counter(row["kind"] for row in rows)),
        "evidence_status_counts": dict(
            Counter(row["evidence_status"] for row in rows)
        ),
        "files": rows,
        "ok": bool(rows),
    }
    manifest_path = output / "00_HD_MEDIA_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    checksum_paths = sorted(
        path for path in output.iterdir() if path.name != "99_SHA256SUMS.txt"
    )
    checksum_path = output / "99_SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in checksum_paths),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "files": len(checksum_paths) + 1,
                "videos": sum(path.suffix == ".mp4" for path in checksum_paths),
                "pngs": sum(path.suffix == ".png" for path in checksum_paths),
                "bytes": sum(path.stat().st_size for path in output.iterdir()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
