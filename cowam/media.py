"""Native-resolution multi-camera evidence recording for CoWAM v0.3."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np


@dataclass(frozen=True, slots=True)
class MediaSpec:
    camera_names: tuple[str, ...]
    width: int
    height: int
    composite_width: int
    composite_height: int
    fps: int
    codec: str
    pixel_format: str
    crf: int
    save_event_pngs: bool = True
    profile: str = "high"
    preset: str = "medium"
    movflags: str = "+faststart"

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> MediaSpec:
        return cls(
            camera_names=tuple(str(name) for name in payload["camera_names"]),
            width=int(payload["width"]),
            height=int(payload["height"]),
            composite_width=int(payload["composite_width"]),
            composite_height=int(payload["composite_height"]),
            fps=int(payload["fps"]),
            codec=str(payload["codec"]),
            pixel_format=str(payload["pixel_format"]),
            crf=int(payload["crf"]),
            save_event_pngs=bool(payload.get("save_event_pngs", True)),
            profile=str(payload.get("profile", "high")),
            preset=str(payload.get("preset", "medium")),
            movflags=str(payload.get("movflags", "+faststart")),
        )

    def __post_init__(self) -> None:
        if len(self.camera_names) != 4 or len(set(self.camera_names)) != 4:
            raise ValueError("MediaSpec requires four unique camera names")
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError("Media dimensions and fps must be positive")
        if (self.composite_width, self.composite_height) != (
            2 * self.width,
            2 * self.height,
        ):
            raise ValueError("Composite dimensions must form a 2x2 native grid")
        if not 0 <= self.crf <= 51:
            raise ValueError("H.264 CRF must be in [0, 51]")
        if not self.profile.strip() or not self.preset.strip():
            raise ValueError("H.264 profile and preset must not be empty")


def capture_rgb_views(observation: Any, spec: MediaSpec) -> dict[str, np.ndarray]:
    views = {}
    for camera_name in spec.camera_names:
        payload = observation.sensors.get(camera_name)
        if not isinstance(payload, Mapping) or "rgb" not in payload:
            raise ValueError(f"Observation is missing {camera_name}.rgb")
        frame = np.asarray(payload["rgb"])
        expected_shape = (spec.height, spec.width, 3)
        if frame.shape != expected_shape:
            raise ValueError(
                f"{camera_name}.rgb has shape {frame.shape}; expected native {expected_shape}"
            )
        if frame.dtype != np.uint8:
            if not np.all(np.isfinite(frame)):
                raise ValueError(f"{camera_name}.rgb contains non-finite values")
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        views[camera_name] = np.ascontiguousarray(frame)
    return views


def compose_camera_grid(
    views: Mapping[str, np.ndarray],
    camera_names: Sequence[str],
) -> np.ndarray:
    if len(camera_names) != 4:
        raise ValueError("A 2x2 composite requires exactly four cameras")
    frames = [np.asarray(views[name]) for name in camera_names]
    if len({frame.shape for frame in frames}) != 1:
        raise ValueError("All camera frames must have the same shape")
    top = np.concatenate((frames[0], frames[1]), axis=1)
    bottom = np.concatenate((frames[2], frames[3]), axis=1)
    return np.ascontiguousarray(np.concatenate((top, bottom), axis=0))


def write_h264_video(path: Path, frames: Sequence[np.ndarray], spec: MediaSpec) -> None:
    if not frames:
        raise ValueError("Cannot write an empty video")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        path,
        fps=spec.fps,
        codec=spec.codec,
        pixelformat=spec.pixel_format,
        macro_block_size=1,
        ffmpeg_params=[
            "-profile:v",
            spec.profile,
            "-preset",
            spec.preset,
            "-crf",
            str(spec.crf),
            "-movflags",
            spec.movflags,
        ],
    )
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "event"


class MultiCameraRecorder:
    """Collect synchronized views and export one flat, auditable media bundle."""

    def __init__(self, spec: MediaSpec) -> None:
        self.spec = spec
        self.frames: dict[str, list[np.ndarray]] = {
            name: [] for name in (*spec.camera_names, "composite")
        }
        self.events: list[dict[str, Any]] = []

    def append(self, observation: Any, *, events: Sequence[str] = ()) -> int:
        views = capture_rgb_views(observation, self.spec)
        frame_index = len(self.frames["composite"])
        for name, frame in views.items():
            self.frames[name].append(frame.copy())
        composite = compose_camera_grid(views, self.spec.camera_names)
        if composite.shape != (
            self.spec.composite_height,
            self.spec.composite_width,
            3,
        ):
            raise ValueError("Composite frame dimensions violate MediaSpec")
        self.frames["composite"].append(composite)
        for event in events:
            self.events.append(
                {
                    "event": str(event),
                    "frame_index": frame_index,
                    "policy_step": int(getattr(observation, "step", frame_index)),
                }
            )
        return frame_index

    def mark_event(self, event: str, *, frame_index: int | None = None) -> None:
        if not self.frames["composite"]:
            raise ValueError("Cannot mark an event before the first frame")
        selected_index = (
            len(self.frames["composite"]) - 1 if frame_index is None else frame_index
        )
        if not 0 <= selected_index < len(self.frames["composite"]):
            raise ValueError(f"Invalid event frame index: {selected_index}")
        self.events.append(
            {
                "event": str(event),
                "frame_index": selected_index,
                "policy_step": None,
            }
        )

    def export(
        self,
        output_dir: Path,
        *,
        prefix: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not self.frames["composite"]:
            raise ValueError("Cannot export an empty recorder")
        video_paths = {}
        for name, frames in self.frames.items():
            video_path = output_dir / f"{prefix}__{name}.mp4"
            write_h264_video(video_path, frames, self.spec)
            video_paths[name] = str(video_path)

        screenshot_paths = []
        if self.spec.save_event_pngs:
            for event_index, event in enumerate(self.events):
                frame_index = int(event["frame_index"])
                event_slug = _slug(str(event["event"]))
                for name, frames in self.frames.items():
                    path = output_dir / (
                        f"{prefix}__event-{event_index:03d}-{event_slug}"
                        f"__frame-{frame_index:04d}__{name}.png"
                    )
                    imageio.imwrite(path, frames[frame_index])
                    screenshot_paths.append(str(path))

        manifest = {
            "schema_version": "0.1.0",
            "prefix": prefix,
            "camera_names": list(self.spec.camera_names),
            "source_resolution": [self.spec.width, self.spec.height],
            "composite_resolution": [
                self.spec.composite_width,
                self.spec.composite_height,
            ],
            "fps": self.spec.fps,
            "codec": self.spec.codec,
            "pixel_format": self.spec.pixel_format,
            "crf": self.spec.crf,
            "profile": self.spec.profile,
            "preset": self.spec.preset,
            "movflags": self.spec.movflags,
            "frame_count": len(self.frames["composite"]),
            "events": self.events,
            "videos": video_paths,
            "screenshots": screenshot_paths,
            "metadata": dict(metadata or {}),
        }
        manifest_path = output_dir / f"{prefix}__media_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest["manifest_path"] = str(manifest_path)
        return manifest


def validate_media_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    expected_frames = int(manifest["frame_count"])
    source_resolution = tuple(int(value) for value in manifest["source_resolution"])
    composite_resolution = tuple(
        int(value) for value in manifest["composite_resolution"]
    )
    checks = {}
    for name, raw_path in manifest["videos"].items():
        path = Path(raw_path)
        reader = None
        try:
            reader = imageio.get_reader(path)
            frames = reader.iter_data()
            first = np.asarray(next(frames))
            frame_count = 1 + sum(1 for _ in frames)
            expected_resolution = (
                composite_resolution if name == "composite" else source_resolution
            )
            checks[name] = {
                "exists": path.is_file(),
                "decodable": True,
                "frame_count": frame_count,
                "frame_count_ok": frame_count == expected_frames,
                "resolution": [int(first.shape[1]), int(first.shape[0])],
                "resolution_ok": (first.shape[1], first.shape[0])
                == expected_resolution,
                "nonblank": bool(float(np.var(first)) > 0.0),
            }
        except (IndexError, OSError, RuntimeError, ValueError) as error:
            checks[name] = {
                "exists": path.is_file(),
                "decodable": False,
                "error": f"{type(error).__name__}: {error}",
            }
        finally:
            if reader is not None:
                reader.close()
    return {
        "checks": checks,
        "passed": bool(
            checks
            and all(
                item.get("exists")
                and item.get("decodable")
                and item.get("frame_count_ok")
                and item.get("resolution_ok")
                and item.get("nonblank")
                for item in checks.values()
            )
        ),
    }


def _frame_quality(frame: np.ndarray) -> dict[str, float]:
    array = np.asarray(frame, dtype=np.float32)
    luminance = (
        0.2126 * array[..., 0] + 0.7152 * array[..., 1] + 0.0722 * array[..., 2]
    )
    horizontal = np.abs(np.diff(luminance, axis=1))
    vertical = np.abs(np.diff(luminance, axis=0))
    gradients = np.concatenate((horizontal.ravel(), vertical.ravel()))
    return {
        "variance": float(np.var(luminance)),
        "edge_energy": float(np.percentile(gradients, 95)),
        "mean_edge_energy": float(np.mean(gradients)),
    }


def _probe_video(path: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        frame_count = reader.count_frames()
    finally:
        reader.close()
    ffmpeg_executable = imageio_ffmpeg.get_ffmpeg_exe()
    completed = subprocess.run(
        [
            ffmpeg_executable,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    input_metadata = completed.stderr.split("Stream mapping:", 1)[0]
    video_line = next(
        (line for line in input_metadata.splitlines() if "Video:" in line),
        None,
    )
    if video_line is None:
        raise ValueError(f"Unable to parse video stream metadata for {path}")
    codec_match = re.search(r"Video:\s*([^,\s]+)", video_line)
    profile_match = re.search(r"\((High(?:\s+\d+)?)\)", video_line, re.IGNORECASE)
    if codec_match is None:
        raise ValueError(f"Unable to parse video codec metadata for {path}")
    width, height = (int(value) for value in metadata["source_size"])
    pixel_format = str(metadata["pix_fmt"]).split("(", 1)[0]
    profile = str(profile_match.group(1) if profile_match is not None else "")
    return {
        "codec_name": str(metadata.get("codec", codec_match.group(1))),
        "profile": profile,
        "pix_fmt": pixel_format,
        "width": width,
        "height": height,
        "avg_frame_rate": str(metadata["fps"]),
        "nb_frames": int(frame_count),
    }


def validate_hd_media_manifest(
    manifest: Mapping[str, Any],
    *,
    minimum_source_width: int = 1280,
    minimum_source_height: int = 960,
    minimum_variance: float = 25.0,
    minimum_edge_energy: float = 1.0,
    statistic_numeric_tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Validate native HD dimensions, encoding and sampled visual detail."""
    basic = validate_media_manifest(manifest)
    expected_frames = int(manifest["frame_count"])
    source_resolution = tuple(int(value) for value in manifest["source_resolution"])
    metadata = manifest.get("metadata", {})
    checks: dict[str, Any] = {}
    for name, raw_path in manifest["videos"].items():
        path = Path(raw_path)
        try:
            probe = _probe_video(path)
            reader = imageio.get_reader(path)
            try:
                indices = sorted({0, expected_frames // 2, expected_frames - 1})
                sampled = [_frame_quality(reader.get_data(index)) for index in indices]
            finally:
                reader.close()
            minimum_sample_variance = min(item["variance"] for item in sampled)
            minimum_sample_edge_energy = min(item["edge_energy"] for item in sampled)
            expected_resolution = (
                (
                    int(manifest["composite_resolution"][0]),
                    int(manifest["composite_resolution"][1]),
                )
                if name == "composite"
                else source_resolution
            )
            checks[name] = {
                "probe": probe,
                "resolution_ok": (
                    int(probe["width"]),
                    int(probe["height"]),
                )
                == expected_resolution,
                "codec_ok": probe.get("codec_name") == "h264",
                "profile_ok": str(probe.get("profile", "")).lower() == "high",
                "pixel_format_ok": probe.get("pix_fmt") == manifest["pixel_format"],
                "frame_count_ok": int(probe.get("nb_frames", expected_frames))
                == expected_frames,
                "minimum_sample_variance": minimum_sample_variance,
                "minimum_sample_edge_energy": minimum_sample_edge_energy,
                "visual_detail_ok": (
                    minimum_sample_variance + statistic_numeric_tolerance
                    >= minimum_variance
                    and minimum_sample_edge_energy + statistic_numeric_tolerance
                    >= minimum_edge_energy
                ),
            }
            checks[name]["passed"] = all(
                checks[name][key]
                for key in (
                    "resolution_ok",
                    "codec_ok",
                    "profile_ok",
                    "pixel_format_ok",
                    "frame_count_ok",
                    "visual_detail_ok",
                )
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            checks[name] = {
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
    native_hd = (
        source_resolution[0] >= minimum_source_width
        and source_resolution[1] >= minimum_source_height
        and metadata.get("capture_mode") == "native_simulator"
        and metadata.get("posthoc_upscale") is False
    )
    return {
        "schema_version": "0.1.0",
        "basic_media_qa": basic,
        "native_hd": native_hd,
        "statistic_numeric_tolerance": statistic_numeric_tolerance,
        "checks": checks,
        "passed": bool(
            basic["passed"]
            and native_hd
            and checks
            and all(item["passed"] for item in checks.values())
        ),
    }
