#!/usr/bin/env python3
"""Export a labeled contact sheet from persisted baseline/learned videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _sample_indices(frame_count: int, sample_count: int) -> list[int]:
    if frame_count <= 0:
        raise ValueError("Cannot sample an empty video")
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    return sorted(
        set(int(round(value)) for value in np.linspace(0, frame_count - 1, sample_count))
    )


def _load_video(path: Path, sample_count: int) -> tuple[list[np.ndarray], list[int], int]:
    reader = imageio.get_reader(path)
    try:
        frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
    finally:
        reader.close()
    indices = _sample_indices(len(frames), sample_count)
    return [frames[index] for index in indices], indices, len(frames)


def compose_filmstrip(
    rows: list[tuple[str, list[np.ndarray], list[int]]],
    *,
    frame_width: int = 320,
    label_width: int = 150,
    header_height: int = 28,
) -> Image.Image:
    if not rows or any(not frames for _, frames, _ in rows):
        raise ValueError("Filmstrip rows must contain at least one frame")
    column_count = max(len(frames) for _, frames, _ in rows)
    first = np.asarray(rows[0][1][0])
    if first.ndim != 3 or first.shape[2] < 3:
        raise ValueError("Video frames must be RGB-like arrays")
    frame_height = max(1, round(first.shape[0] / first.shape[1] * frame_width))
    canvas = Image.new(
        "RGB",
        (label_width + column_count * frame_width, len(rows) * (header_height + frame_height)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for row_index, (label, frames, indices) in enumerate(rows):
        row_y = row_index * (header_height + frame_height)
        draw.rectangle(
            (0, row_y, canvas.width, row_y + header_height),
            fill="#f5f5f4",
        )
        draw.text((10, row_y + 8), label, fill="#171717", font=font)
        for column_index, (frame, frame_index) in enumerate(
            zip(frames, indices, strict=True)
        ):
            image = Image.fromarray(np.asarray(frame)[..., :3].astype(np.uint8), mode="RGB")
            image = image.resize((frame_width, frame_height), resample=Image.Resampling.BILINEAR)
            x = label_width + column_index * frame_width
            canvas.paste(image, (x, row_y + header_height))
            draw.text(
                (x + 8, row_y + 8),
                f"frame {frame_index}",
                fill="#404040",
                font=font,
            )
        draw.line(
            (
                0,
                row_y + header_height + frame_height - 1,
                canvas.width,
                row_y + header_height + frame_height - 1,
            ),
            fill="#a3a3a3",
        )
    return canvas


def export_filmstrip(
    videos: list[Path],
    labels: list[str],
    *,
    sample_count: int,
    frame_width: int,
    output: Path,
) -> dict[str, Any]:
    if len(videos) != len(labels):
        raise ValueError("videos and labels must have equal length")
    rows = []
    sources = []
    for video, label in zip(videos, labels, strict=True):
        resolved = video.expanduser().resolve()
        frames, indices, frame_count = _load_video(resolved, sample_count)
        rows.append((label, frames, indices))
        sources.append(
            {
                "label": label,
                "video": str(resolved),
                "total_frame_count": frame_count,
                "sampled_frame_indices": indices,
            }
        )
    image = compose_filmstrip(rows, frame_width=frame_width)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    return {
        "schema_version": "1.0.0",
        "output": str(output.resolve()),
        "width": image.width,
        "height": image.height,
        "sources": sources,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--sample-count", type=int, default=6)
    parser.add_argument("--frame-width", type=int, default=320)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    labels = args.labels or [path.stem for path in args.videos]
    report = export_filmstrip(
        args.videos,
        labels,
        sample_count=args.sample_count,
        frame_width=args.frame_width,
        output=args.output.expanduser().resolve(),
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
