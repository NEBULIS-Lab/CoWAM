from __future__ import annotations

import numpy as np
import pytest

from cowam.camera_qa import audit_camera_coverage


def _config():
    return {
        "intrinsic_cv": np.array(
            [
                [100.0, 0.0, 320.0],
                [0.0, 100.0, 240.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        "extrinsic_cv": np.eye(4),
    }


def test_camera_coverage_projects_named_points() -> None:
    report = audit_camera_coverage(
        _config(),
        {"object": (0.0, 0.0, 1.0), "left_tcp": (-0.2, 0.1, 1.0)},
        width=640,
        height=480,
        edge_margin_px=8,
    )
    assert report["passed"]
    assert report["points"]["object"]["pixel_uv"] == pytest.approx([320.0, 240.0])


def test_camera_coverage_accepts_sapien_3x4_extrinsic() -> None:
    config = _config()
    config["extrinsic_cv"] = config["extrinsic_cv"][:3]
    report = audit_camera_coverage(
        config,
        {"object": (0.0, 0.0, 1.0)},
        width=640,
        height=480,
    )
    assert report["passed"]


def test_camera_coverage_rejects_behind_and_outside_points() -> None:
    report = audit_camera_coverage(
        _config(),
        {"behind": (0.0, 0.0, -1.0), "outside": (4.0, 0.0, 1.0)},
        width=640,
        height=480,
    )
    assert not report["passed"]
    assert report["in_frame_count"] == 0


def test_camera_coverage_requires_points() -> None:
    with pytest.raises(ValueError, match="At least one"):
        audit_camera_coverage(_config(), {}, width=640, height=480)
