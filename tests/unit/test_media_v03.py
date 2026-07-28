from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest

from cowam.media import (
    MediaSpec,
    MultiCameraRecorder,
    capture_rgb_views,
    compose_camera_grid,
    validate_hd_media_manifest,
    validate_media_manifest,
)

CAMERAS = (
    "head_camera",
    "front_camera",
    "left_camera",
    "right_camera",
)


@dataclass
class _Observation:
    step: int
    sensors: dict


def _spec() -> MediaSpec:
    return MediaSpec(
        camera_names=CAMERAS,
        width=640,
        height=480,
        composite_width=1280,
        composite_height=960,
        fps=10,
        codec="libx264",
        pixel_format="yuv420p",
        crf=18,
    )


def _observation(step: int) -> _Observation:
    sensors = {}
    for index, name in enumerate(CAMERAS):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[..., index % 3] = 40 + index * 40
        frame[step : step + 20, 10:30] = 255
        sensors[name] = {"rgb": frame}
    return _Observation(step=step, sensors=sensors)


def test_capture_and_compose_preserve_native_quadrants() -> None:
    views = capture_rgb_views(_observation(0), _spec())
    composite = compose_camera_grid(views, CAMERAS)
    assert composite.shape == (960, 1280, 3)
    assert np.array_equal(composite[:480, :640], views["head_camera"])
    assert np.array_equal(composite[:480, 640:], views["front_camera"])
    assert np.array_equal(composite[480:, :640], views["left_camera"])
    assert np.array_equal(composite[480:, 640:], views["right_camera"])


def test_capture_rejects_upscaled_or_missing_source() -> None:
    observation = _observation(0)
    observation.sensors["front_camera"]["rgb"] = np.zeros(
        (240, 320, 3),
        dtype=np.uint8,
    )
    with pytest.raises(ValueError, match="native"):
        capture_rgb_views(observation, _spec())
    del observation.sensors["front_camera"]
    with pytest.raises(ValueError, match="missing"):
        capture_rgb_views(observation, _spec())


def test_recorder_exports_flat_four_camera_composite_and_event_pngs(
    tmp_path: Path,
) -> None:
    recorder = MultiCameraRecorder(_spec())
    recorder.append(_observation(0), events=("episode_start", "replan_000"))
    recorder.append(_observation(1), events=("task_success",))
    manifest = recorder.export(tmp_path, prefix="cowam_v03_test")
    assert len(list(tmp_path.glob("*.mp4"))) == 5
    assert len(list(tmp_path.glob("*.png"))) == 15
    assert not any(path.is_dir() for path in tmp_path.iterdir())
    assert Path(manifest["manifest_path"]).is_file()
    for name, path in manifest["videos"].items():
        first = imageio.get_reader(path).get_data(0)
        expected = (960, 1280) if name == "composite" else (480, 640)
        assert first.shape[:2] == expected
    qa = validate_media_manifest(manifest)
    assert qa["passed"]


def test_hd_validation_uses_bundled_ffmpeg_and_checks_profile(tmp_path: Path) -> None:
    recorder = MultiCameraRecorder(_spec())
    recorder.append(_observation(0), events=("boundary",))
    recorder.append(_observation(1), events=("terminal",))
    manifest = recorder.export(
        tmp_path,
        prefix="cowam_v03_hd_probe",
        metadata={"capture_mode": "native_simulator", "posthoc_upscale": False},
    )
    qa = validate_hd_media_manifest(
        manifest,
        minimum_source_width=640,
        minimum_source_height=480,
        minimum_variance=0.0,
        minimum_edge_energy=0.0,
    )
    assert qa["passed"]
    assert all(
        item["probe"]["profile"] == "High" for item in qa["checks"].values()
    )
