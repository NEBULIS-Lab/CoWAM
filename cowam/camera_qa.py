"""Geometry-based global-camera coverage checks for formal CoWAM media."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def audit_camera_coverage(
    camera_config: Mapping[str, Any],
    named_world_points: Mapping[str, Any],
    *,
    width: int,
    height: int,
    edge_margin_px: int = 0,
) -> dict[str, Any]:
    if width <= 0 or height <= 0:
        raise ValueError("Camera dimensions must be positive")
    if edge_margin_px < 0 or 2 * edge_margin_px >= min(width, height):
        raise ValueError("edge_margin_px is incompatible with camera dimensions")
    if not named_world_points:
        raise ValueError("At least one workspace point is required")
    intrinsic = np.asarray(camera_config["intrinsic_cv"], dtype=np.float64)
    extrinsic = np.asarray(camera_config["extrinsic_cv"], dtype=np.float64)
    if intrinsic.shape != (3, 3) or extrinsic.shape not in {(3, 4), (4, 4)}:
        raise ValueError(
            "Expected 3x3 intrinsic_cv and 3x4 or 4x4 extrinsic_cv matrices; "
            f"got {intrinsic.shape} and {extrinsic.shape}"
        )

    checks: dict[str, Any] = {}
    for name, raw_point in named_world_points.items():
        point = np.asarray(raw_point, dtype=np.float64).reshape(-1)
        if point.size < 3 or not np.all(np.isfinite(point[:3])):
            raise ValueError(f"Workspace point {name!r} is not a finite 3-D point")
        camera_homogeneous = extrinsic @ np.array(
            [*point[:3], 1.0], dtype=np.float64
        )
        camera_point = camera_homogeneous[:3]
        depth = float(camera_point[2])
        if depth > 0.0:
            homogeneous_pixel = intrinsic @ camera_point[:3]
            pixel = homogeneous_pixel[:2] / homogeneous_pixel[2]
            u, v = (float(pixel[0]), float(pixel[1]))
        else:
            u, v = (float("nan"), float("nan"))
        in_frame = bool(
            depth > 0.0
            and edge_margin_px <= u < width - edge_margin_px
            and edge_margin_px <= v < height - edge_margin_px
        )
        checks[str(name)] = {
            "world_xyz": [float(value) for value in point[:3]],
            "camera_xyz": [float(value) for value in camera_point[:3]],
            "pixel_uv": [u, v],
            "positive_depth": depth > 0.0,
            "in_frame": in_frame,
        }
    return {
        "width": int(width),
        "height": int(height),
        "edge_margin_px": int(edge_margin_px),
        "point_count": len(checks),
        "in_frame_count": sum(item["in_frame"] for item in checks.values()),
        "points": checks,
        "passed": all(item["in_frame"] for item in checks.values()),
    }
