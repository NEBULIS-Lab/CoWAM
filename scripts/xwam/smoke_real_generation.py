#!/usr/bin/env python3
"""Request two real X-WAM futures and persist paired numerical and visual evidence."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.baselines import RoboTwinXWAMGeometryConverter  # noqa: E402
from cowam.camera_setup import apply_static_camera_pose_overrides  # noqa: E402
from cowam.environments import load_robotwin_task  # noqa: E402
from cowam.proposers.xwam import (  # noqa: E402
    XWAM_VIEW_ORDER,
    extract_xwam_observation,
)
from cowam.protocol import load_protocol, protocol_digest  # noqa: E402
from cowam.xwam_runtime import XWAMRPCClient, save_candidate_pool  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_video(path: Path, frames: np.ndarray, *, fps: int = 5) -> None:
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] == 0:
        raise ValueError(f"Expected non-empty [time,height,width,3], got {frames.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "18"],
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def _three_view_composite(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 5 or frames.shape[1] != len(XWAM_VIEW_ORDER):
        raise ValueError(f"Expected [time,3,height,width,3], got {frames.shape}")
    views = tuple(frames[:, index] for index in range(3))
    return np.ascontiguousarray(np.concatenate(views, axis=2))


def _export_future_media(output_dir: Path, pool: Any) -> dict[str, Any]:
    rows = []
    for sample in pool.samples:
        prefix = f"xwam_seed-{sample.generation_seed}"
        modality_payloads = {
            "rgb": np.asarray(sample.rgb_futures, dtype=np.uint8),
            "depth": np.asarray(sample.depth_futures, dtype=np.uint8),
        }
        files: dict[str, str] = {}
        for modality, frames in modality_payloads.items():
            composite = _three_view_composite(frames)
            composite_video = output_dir / f"{prefix}__{modality}__three-view.mp4"
            _write_video(composite_video, composite)
            files[f"{modality}_composite_video"] = str(composite_video)
            for view_index, view_name in enumerate(XWAM_VIEW_ORDER):
                video_path = output_dir / f"{prefix}__{modality}__{view_name}.mp4"
                _write_video(video_path, frames[:, view_index])
                files[f"{modality}_{view_name}_video"] = str(video_path)
            for frame_name, frame_index in (
                ("first", 0),
                ("middle", len(composite) // 2),
                ("last", len(composite) - 1),
            ):
                image_path = output_dir / (
                    f"{prefix}__{modality}__{frame_name}-frame-{frame_index:02d}"
                    "__three-view.png"
                )
                imageio.imwrite(image_path, composite[frame_index])
                files[f"{modality}_{frame_name}_image"] = str(image_path)
        rows.append(
            {
                "generation_seed": sample.generation_seed,
                "frame_count": int(sample.rgb_futures.shape[0]),
                "view_order": list(XWAM_VIEW_ORDER),
                "view_resolution": [
                    int(sample.rgb_futures.shape[3]),
                    int(sample.rgb_futures.shape[2]),
                ],
                "three_view_resolution": [
                    int(3 * sample.rgb_futures.shape[3]),
                    int(sample.rgb_futures.shape[2]),
                ],
                "files": files,
            }
        )
    manifest = {
        "schema_version": "0.1.0",
        "codec": "libx264",
        "pixel_format": "yuv420p",
        "crf": 18,
        "fps": 5,
        "samples": rows,
    }
    path = output_dir / "xwam_real_generation_media_manifest.json"
    _write_json(path, manifest)
    manifest["manifest_path"] = str(path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:10091")
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", default="pick_dual_bottles")
    parser.add_argument("--seed", type=int, default=121200)
    parser.add_argument("--generation-seeds", type=int, nargs=2, default=(20260723, 20260724))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in ("protocol_config", "robotwin_root", "output_dir", "report"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if len(set(args.generation_seeds)) != 2 or min(args.generation_seeds) < 0:
        raise ValueError("Exactly two unique non-negative generation seeds are required")

    protocol = load_protocol(args.protocol_config)
    task = load_robotwin_task(
        args.robotwin_root,
        args.task,
        task_config="demo_clean",
        seed=args.seed,
        planner="mplib_RRT",
        instruction=protocol["instructions"][args.task],
        camera_type="Large_D435",
    )
    try:
        camera_overrides = apply_static_camera_pose_overrides(
            task,
            protocol["runtime"]["media"].get("global_camera_pose_overrides", {}),
        )
        observation = extract_xwam_observation(
            task.get_obs(), protocol["instructions"][args.task]
        )
        client = XWAMRPCClient(args.endpoint)
        health = client.health()
        started = time.perf_counter()
        pool = client.generate(observation, seeds=tuple(args.generation_seeds))
        generation_seconds = time.perf_counter() - started
        paired_manifest = save_candidate_pool(args.output_dir, pool)
        media_manifest = _export_future_media(args.output_dir, pool)
        geometry = [
            RoboTwinXWAMGeometryConverter(task).convert(source).to_dict()
            for source in pool.sources
        ]
        checks = {
            "server_ready": bool(health.get("ok") and health.get("state") == "ready"),
            "two_seeded_samples": len(pool.samples) == 2,
            "seed_order_preserved": [sample.generation_seed for sample in pool.samples]
            == list(args.generation_seeds),
            "relative_action_shape": all(
                sample.relative_actions.ndim == 2
                and sample.relative_actions.shape[1] == 14
                for sample in pool.samples
            ),
            "proprio_future_shape": all(
                sample.predicted_proprios.ndim == 2
                and sample.predicted_proprios.shape[1] == 16
                for sample in pool.samples
            ),
            "three_rgbd_views": all(
                sample.rgb_futures.shape[1] == 3
                and sample.depth_futures.shape == sample.rgb_futures.shape
                for sample in pool.samples
            ),
            "finite_numerical_outputs": all(
                np.isfinite(sample.relative_actions).all()
                and np.isfinite(sample.predicted_proprios).all()
                for sample in pool.samples
            ),
            "paired_manifest": paired_manifest["candidate_count"] == 2,
            "geometry_proxy_valid": all(item["valid"] for item in geometry),
            "visual_media_complete": len(media_manifest["samples"]) == 2,
        }
        report = {
            "schema_version": "0.1.0",
            "experiment_id": "X-WAM-real-generation-smoke",
            "protocol_sha256": protocol_digest(args.protocol_config),
            "task": args.task,
            "seed": args.seed,
            "generation_seeds": list(args.generation_seeds),
            "endpoint": args.endpoint,
            "health": health,
            "camera_pose_overrides": camera_overrides,
            "input_video_shape": list(observation.video.shape),
            "input_proprio_shape": list(observation.proprio.shape),
            "generation_seconds": generation_seconds,
            "paired_manifest": paired_manifest,
            "media_manifest": media_manifest,
            "geometry": geometry,
            "checks": checks,
            "ok": all(checks.values()),
        }
        _write_json(args.report, report)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["ok"] else 1
    finally:
        task.close_env(clear_cache=True)


if __name__ == "__main__":
    raise SystemExit(main())
