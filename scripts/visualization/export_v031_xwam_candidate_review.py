#!/usr/bin/env python3
"""Export selected X-WAM candidates as flat three-view review media."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

VIEW_ORDER = ("head_camera", "left_camera", "right_camera")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _three_view(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 5 or frames.shape[1] != len(VIEW_ORDER) or frames.shape[-1] != 3:
        raise ValueError(f"Expected [time,3,height,width,3], got {frames.shape}")
    return np.ascontiguousarray(
        np.concatenate(tuple(frames[:, index] for index in range(3)), axis=2)
    )


def _write_video(path: Path, frames: np.ndarray, *, fps: int, crf: int) -> None:
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", str(crf)],
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def export_candidate_review(
    *,
    pool_path: Path,
    output_dir: Path,
    prefix: str,
    candidate_indices: tuple[int, int],
    fps: int = 5,
    crf: int = 18,
) -> dict[str, Any]:
    pool_path = pool_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob(f"{prefix}__*"))
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing review media: {existing}")
    with np.load(pool_path, allow_pickle=False) as payload:
        candidate_ids = tuple(str(value) for value in payload["candidate_ids"])
        generation_seeds = np.asarray(payload["generation_seeds"], dtype=np.uint32)
        rgb = np.asarray(payload["rgb_futures"], dtype=np.uint8)
        depth = np.asarray(payload["depth_futures"], dtype=np.uint8)
    if rgb.shape != depth.shape or rgb.ndim != 6:
        raise ValueError("Paired X-WAM RGB/depth arrays violate the review contract")
    if len(set(candidate_indices)) != 2 or any(
        not 0 <= index < len(candidate_ids) for index in candidate_indices
    ):
        raise ValueError("Exactly two distinct valid candidate indices are required")

    selected = []
    composites = {}
    for slot, candidate_index in enumerate(candidate_indices):
        rgb_composite = _three_view(rgb[candidate_index])
        depth_composite = _three_view(depth[candidate_index])
        rgb_path = output_dir / f"{prefix}__candidate-{slot}-rgb-three-view.mp4"
        _write_video(rgb_path, rgb_composite, fps=fps, crf=crf)
        files = {"rgb_video": str(rgb_path)}
        if slot == 0:
            depth_path = output_dir / f"{prefix}__candidate-{slot}-depth-three-view.mp4"
            _write_video(depth_path, depth_composite, fps=fps, crf=crf)
            files["depth_video"] = str(depth_path)
        composites[slot] = rgb_composite
        selected.append(
            {
                "slot": slot,
                "candidate_index": candidate_index,
                "candidate_id": candidate_ids[candidate_index],
                "generation_seed": int(generation_seeds[candidate_index]),
                "files": files,
            }
        )

    frame_count = composites[0].shape[0]
    if composites[1].shape != composites[0].shape:
        raise ValueError("Selected candidates have inconsistent future dimensions")
    comparison_paths = {}
    for frame_name, frame_index in (
        ("middle", frame_count // 2),
        ("last", frame_count - 1),
    ):
        comparison = np.ascontiguousarray(
            np.concatenate((composites[0][frame_index], composites[1][frame_index]), axis=0)
        )
        path = output_dir / f"{prefix}__{frame_name}-frame-candidate-comparison.png"
        imageio.imwrite(path, comparison)
        comparison_paths[frame_name] = str(path)

    files = [Path(path) for row in selected for path in row["files"].values()] + [
        Path(path) for path in comparison_paths.values()
    ]
    manifest = {
        "schema_version": "0.1.0",
        "source_pool": str(pool_path),
        "source_pool_sha256": _sha256(pool_path),
        "view_order": list(VIEW_ORDER),
        "global_view": "head_camera",
        "wrist_views": ["left_camera", "right_camera"],
        "view_resolution": [int(rgb.shape[4]), int(rgb.shape[3])],
        "three_view_resolution": [int(3 * rgb.shape[4]), int(rgb.shape[3])],
        "comparison_resolution": [int(3 * rgb.shape[4]), int(2 * rgb.shape[3])],
        "frame_count": frame_count,
        "fps": fps,
        "codec": "libx264",
        "pixel_format": "yuv420p",
        "crf": crf,
        "selected_candidates": selected,
        "comparison_images": comparison_paths,
        "file_sha256": {path.name: _sha256(path) for path in files},
        "ok": True,
    }
    manifest_path = output_dir / f"{prefix}__media-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "manifest": str(manifest_path), "manifest_sha256": _sha256(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--candidate-indices", type=int, nargs=2, required=True)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args()
    if args.fps <= 0 or not 0 <= args.crf <= 51:
        parser.error("fps must be positive and CRF must be in [0,51]")
    payload = export_candidate_review(
        pool_path=args.pool,
        output_dir=args.output_dir,
        prefix=args.prefix,
        candidate_indices=tuple(args.candidate_indices),
        fps=args.fps,
        crf=args.crf,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
