#!/usr/bin/env python3
"""Persist the fixed development input used by X-WAM parity diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.camera_setup import apply_static_camera_pose_overrides  # noqa: E402
from cowam.environments import load_robotwin_task  # noqa: E402
from cowam.proposers.xwam import extract_xwam_observation  # noqa: E402
from cowam.protocol import load_protocol, protocol_digest  # noqa: E402


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", default="pick_dual_bottles")
    parser.add_argument("--seed", type=int, default=121200)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    for name in ("protocol", "robotwin_root", "arrays", "manifest"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.arrays.exists() or args.manifest.exists():
        raise FileExistsError("Refusing to overwrite a development request artifact")

    protocol = load_protocol(args.protocol)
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
            task.get_obs(),
            protocol["instructions"][args.task],
        )
    finally:
        close = getattr(task, "close", None)
        if callable(close):
            close()

    args.arrays.parent.mkdir(parents=True, exist_ok=True)
    with args.arrays.open("wb") as stream:
        np.savez_compressed(
            stream,
            video=np.ascontiguousarray(observation.video, dtype=np.float32),
            proprio=np.ascontiguousarray(observation.proprio, dtype=np.float64),
        )
    manifest = {
        "schema_version": "cowam_xwam_development_request_v0.1",
        "scope": "development_parity_input_no_generation_no_heldout",
        "protocol": str(args.protocol),
        "protocol_sha256": protocol_digest(args.protocol),
        "task": args.task,
        "seed": args.seed,
        "prompt": observation.prompt,
        "camera_pose_overrides": camera_overrides,
        "arrays": str(args.arrays),
        "arrays_file_sha256": hashlib.sha256(args.arrays.read_bytes()).hexdigest(),
        "video_shape": list(observation.video.shape),
        "video_dtype": str(observation.video.dtype),
        "video_sha256": _array_sha256(observation.video),
        "proprio_shape": list(observation.proprio.shape),
        "proprio_dtype": str(observation.proprio.dtype),
        "proprio_sha256": _array_sha256(observation.proprio),
        "heldout_accessed": False,
        "generation_executed": False,
    }
    _write_json(args.manifest, manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
