"""Dependency-light exporters for persisted CoWAM observations and trajectories."""

from __future__ import annotations

import html
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np

VISUAL_EXPORT_VERSION = "1.1.0"
_SERIES_COLORS = ("#0f766e", "#b45309", "#2563eb", "#dc2626", "#525252")


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    body = chunk_type + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))


def write_rgb_png(path: Path | str, image: np.ndarray) -> None:
    """Write one uint8 RGB/RGBA array as PNG without optional imaging packages."""
    destination = Path(path)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in {3, 4}:
        raise ValueError(f"PNG image must have shape [H,W,3|4], got {array.shape}")
    if array.dtype != np.uint8:
        if not np.isfinite(array).all():
            raise ValueError("PNG image contains non-finite values")
        array = np.clip(array, 0, 255).astype(np.uint8)
    height, width, channels = array.shape
    color_type = 2 if channels == 3 else 6
    raw = b"".join(b"\x00" + np.ascontiguousarray(row).tobytes() for row in array)
    payload = b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(
                b"IHDR",
                struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0),
            ),
            _png_chunk(b"IDAT", zlib.compress(raw, level=6)),
            _png_chunk(b"IEND", b""),
        )
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot_output_path(output_dir: Path, run_dir: Path, source: Path, key: str) -> Path:
    relative = source.relative_to(run_dir).with_suffix("")
    return output_dir / "snapshots" / relative / f"{key}.png"


def _export_snapshots(run_dir: Path, output_dir: Path) -> list[dict[str, Any]]:
    exports: list[dict[str, Any]] = []
    for source in sorted(run_dir.rglob("*.npz")):
        try:
            archive = np.load(source, allow_pickle=False)
        except (OSError, ValueError):
            continue
        with archive:
            for key in archive.files:
                if not key.lower().endswith("_rgb"):
                    continue
                array = np.asarray(archive[key])
                destination = _snapshot_output_path(output_dir, run_dir, source, key)
                write_rgb_png(destination, array)
                exports.append(
                    {
                        "source": str(source.relative_to(run_dir)),
                        "array": key,
                        "output": str(destination.relative_to(output_dir)),
                        "shape": list(array.shape),
                        "dtype": str(array.dtype),
                    }
                )
    return exports


def _execution_group(relative_path: Path) -> str:
    for branch in ("baseline", "oracle", "learned", "stress_prior"):
        if branch in relative_path.parts:
            return branch
    return "execution"


def _load_progress_series(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    grouped: dict[str, dict[int, float]] = defaultdict(dict)
    for path in sorted(run_dir.rglob("execution.json")):
        payload = _load_json(path)
        if not isinstance(payload, list):
            continue
        group = _execution_group(path.relative_to(run_dir))
        for record in payload:
            if not isinstance(record, dict):
                continue
            step = record.get("policy_step")
            progress = record.get("progress")
            if isinstance(step, int) and isinstance(progress, (int, float)):
                grouped[group][step] = float(progress)
    return {
        name: sorted(values.items())
        for name, values in sorted(grouped.items())
        if values
    }


def _write_progress_svg(path: Path, series: dict[str, list[tuple[int, float]]]) -> None:
    width, height = 960, 520
    left, right, top, bottom = 90, 30, 45, 70
    all_points = [point for values in series.values() for point in values]
    min_step = min(point[0] for point in all_points)
    max_step = max(point[0] for point in all_points)
    min_progress = min(point[1] for point in all_points)
    max_progress = max(point[1] for point in all_points)
    if min_step == max_step:
        max_step += 1
    if min_progress == max_progress:
        max_progress += 1.0

    plot_width = width - left - right
    plot_height = height - top - bottom

    def position(point: tuple[int, float]) -> tuple[float, float]:
        x = left + (point[0] - min_step) / (max_step - min_step) * plot_width
        y = top + (max_progress - point[1]) / (max_progress - min_progress) * plot_height
        return x, y

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="90" y="28" font-family="sans-serif" font-size="19" fill="#171717">'
        "Task progress by executed policy step</text>",
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" '
        f'y2="{top + plot_height}" stroke="#525252"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" '
        'stroke="#525252"/>',
    ]
    for tick in range(6):
        fraction = tick / 5
        value = min_progress + fraction * (max_progress - min_progress)
        y = top + (1 - fraction) * plot_height
        elements.extend(
            (
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" '
                'stroke="#e5e5e5"/>',
                f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="12" fill="#404040">{value:.2f}</text>',
            )
        )
    legend_x = left
    for index, (name, values) in enumerate(series.items()):
        color = _SERIES_COLORS[index % len(_SERIES_COLORS)]
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in map(position, values))
        elements.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            'stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        elements.append(
            f'<rect x="{legend_x}" y="{height - 34}" width="18" height="4" fill="{color}"/>'
        )
        elements.append(
            f'<text x="{legend_x + 25}" y="{height - 27}" font-family="sans-serif" '
            f'font-size="13" fill="#262626">{xml_escape(name)}</text>'
        )
        legend_x += 130
    elements.extend(
        (
            f'<text x="{left + plot_width / 2:.2f}" y="{height - 48}" text-anchor="middle" '
            'font-family="sans-serif" font-size="14" fill="#262626">Policy step</text>',
            f'<text x="18" y="{top + plot_height / 2:.2f}" text-anchor="middle" '
            'font-family="sans-serif" font-size="14" fill="#262626" '
            f'transform="rotate(-90 18 {top + plot_height / 2:.2f})">Progress</text>',
            "</svg>",
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _write_event_timeline(path: Path, labels: list[dict[str, Any]]) -> bool:
    rows = [
        label
        for label in labels
        if isinstance(label, dict) and isinstance(label.get("event_timestamps"), dict)
    ]
    event_values = [
        float(value)
        for label in rows
        for value in label["event_timestamps"].values()
        if isinstance(value, (int, float))
    ]
    if not rows or not event_values:
        return False
    width = 1100
    row_height = 42
    height = 90 + row_height * len(rows)
    left, right = 310, 35
    max_step = max(1.0, max(event_values))
    plot_width = width - left - right
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Coordination event timeline</text>",
    ]
    for index, label in enumerate(rows):
        y = 65 + index * row_height
        candidate_id = str(label.get("candidate_id", f"candidate-{index}"))
        validity = bool(label.get("coordination_valid", False))
        line_color = "#0f766e" if validity else "#dc2626"
        elements.extend(
            (
                f'<text x="24" y="{y + 5}" font-family="monospace" font-size="12" '
                f'fill="#262626">{xml_escape(candidate_id[:42])}</text>',
                f'<line x1="{left}" y1="{y}" x2="{left + plot_width}" y2="{y}" '
                f'stroke="{line_color}" stroke-width="2"/>',
            )
        )
        events = sorted(
            (
                (name, float(value))
                for name, value in label["event_timestamps"].items()
                if isinstance(value, (int, float))
            ),
            key=lambda item: (item[1], item[0]),
        )
        for event_index, (name, value) in enumerate(events):
            x = left + value / max_step * plot_width
            color = _SERIES_COLORS[event_index % len(_SERIES_COLORS)]
            elements.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')
            elements.append(
                f'<text x="{x + 7:.2f}" y="{y - 8}" font-family="sans-serif" '
                f'font-size="10" fill="#404040">{xml_escape(name)}:{value:g}</text>'
            )
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return True


def _export_event_timelines(run_dir: Path, output_dir: Path) -> list[dict[str, str]]:
    exports: list[dict[str, str]] = []
    label_paths = sorted(
        {
            *run_dir.rglob("labels.json"),
            *run_dir.rglob("oracle_labels.json"),
            *run_dir.rglob("screening_labels.json"),
        }
    )
    for source in label_paths:
        payload = _load_json(source)
        if not isinstance(payload, list):
            continue
        relative = source.relative_to(run_dir).with_suffix(".svg")
        destination = output_dir / "timelines" / relative
        if _write_event_timeline(destination, payload):
            exports.append(
                {
                    "source": str(source.relative_to(run_dir)),
                    "output": str(destination.relative_to(output_dir)),
                }
            )
    return exports


def _write_candidate_scores(path: Path, payload: dict[str, Any]) -> bool:
    scores = payload.get("scores")
    if not isinstance(scores, dict) or not scores:
        return False
    candidate_ids = list(scores)
    selected_id = payload.get("selected_candidate_id")
    metrics = (
        ("coordination risk", "#dc2626"),
        ("expected progress", "#0f766e"),
        ("uncertainty", "#b45309"),
        ("task success", "#2563eb"),
    )
    width = 1180
    left = 250
    metric_width = 190
    row_height = 58
    height = 105 + row_height * len(candidate_ids)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Learned candidate score decomposition</text>",
    ]
    for metric_index, (name, _) in enumerate(metrics):
        x = left + metric_index * metric_width
        elements.append(
            f'<text x="{x}" y="62" font-family="sans-serif" font-size="12" '
            f'fill="#404040">{xml_escape(name)}</text>'
        )
    for row_index, candidate_id in enumerate(candidate_ids):
        score = scores[candidate_id]
        probabilities = score.get("event_probabilities", [])
        if len(probabilities) < 1:
            continue
        values = (
            float(probabilities[0]),
            float(score["expected_progress"]),
            float(score["uncertainty"]),
            float(score["task_success_probability"]),
        )
        y = 85 + row_index * row_height
        selected = candidate_id == selected_id
        elements.append(
            f'<rect x="12" y="{y - 18}" width="1150" height="44" '
            f'fill="{"#ecfdf5" if selected else "#fafafa"}"/>'
        )
        label = f"{candidate_id}{'  SELECTED' if selected else ''}"
        elements.append(
            f'<text x="24" y="{y + 8}" font-family="monospace" font-size="12" '
            f'fill="#262626">{xml_escape(label[:40])}</text>'
        )
        for metric_index, ((_, color), value) in enumerate(zip(metrics, values, strict=True)):
            x = left + metric_index * metric_width
            bar_width = max(0.0, min(1.0, value)) * 130
            elements.extend(
                (
                    f'<rect x="{x}" y="{y - 7}" width="130" height="14" fill="#e5e5e5"/>',
                    f'<rect x="{x}" y="{y - 7}" width="{bar_width:.2f}" height="14" '
                    f'fill="{color}"/>',
                    f'<text x="{x + 138}" y="{y + 5}" font-family="monospace" '
                    f'font-size="11" fill="#262626">{value:.3f}</text>',
                )
            )
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return True


def _export_candidate_scores(run_dir: Path, output_dir: Path) -> list[dict[str, str]]:
    exports: list[dict[str, str]] = []
    score_paths = sorted(
        {
            *run_dir.rglob("learned_scores.json"),
            *run_dir.rglob("learned_selection.json"),
        }
    )
    for source in score_paths:
        payload = _load_json(source)
        if not isinstance(payload, dict):
            continue
        relative = source.relative_to(run_dir).with_suffix(".svg")
        destination = output_dir / "scores" / relative
        if _write_candidate_scores(destination, payload):
            exports.append(
                {
                    "source": str(source.relative_to(run_dir)),
                    "output": str(destination.relative_to(output_dir)),
                }
            )
    return exports


def _future_paths(future: dict[str, Any]) -> dict[str, list[tuple[float, float, float]]]:
    paths: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    frames = future.get("frames")
    if not isinstance(frames, list):
        return paths
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        agent_states = frame.get("agent_states", {})
        for agent in ("left", "right"):
            state = agent_states.get(agent, {}) if isinstance(agent_states, dict) else {}
            pose = state.get("tcp_pose") if isinstance(state, dict) else None
            if isinstance(pose, list) and len(pose) >= 3:
                paths[f"{agent} TCP"].append(tuple(float(value) for value in pose[:3]))
        object_states = frame.get("object_states", {})
        if not isinstance(object_states, dict):
            continue
        for name, state in object_states.items():
            if str(name).startswith("scene/") or not isinstance(state, dict):
                continue
            position = state.get("position")
            if isinstance(position, list) and len(position) >= 3:
                paths[str(name)].append(tuple(float(value) for value in position[:3]))
    return dict(paths)


def _project_xyz(point: tuple[float, float, float]) -> tuple[float, float]:
    x, y, z = point
    return x - 0.55 * y, z + 0.28 * y


def _write_trajectory_overlay(path: Path, futures: list[dict[str, Any]]) -> bool:
    candidate_paths = [
        (str(future.get("candidate_id", f"candidate-{index}")), _future_paths(future))
        for index, future in enumerate(futures)
        if isinstance(future, dict)
    ]
    candidate_paths = [(name, paths) for name, paths in candidate_paths if paths]
    if not candidate_paths:
        return False
    projected = [
        _project_xyz(point)
        for _, paths in candidate_paths
        for points in paths.values()
        for point in points
    ]
    min_x = min(point[0] for point in projected)
    max_x = max(point[0] for point in projected)
    min_y = min(point[1] for point in projected)
    max_y = max(point[1] for point in projected)
    if min_x == max_x:
        max_x += 1.0
    if min_y == max_y:
        max_y += 1.0
    columns = 2
    panel_width, panel_height = 540, 350
    rows = (len(candidate_paths) + columns - 1) // columns
    width, height = columns * panel_width, 65 + rows * panel_height
    path_colors = ("#0f766e", "#dc2626", "#2563eb", "#b45309", "#7c3aed")
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Oracle rollout trajectories (isometric XYZ projection)</text>",
    ]
    for candidate_index, (candidate_id, paths) in enumerate(candidate_paths):
        panel_x = (candidate_index % columns) * panel_width
        panel_y = 55 + (candidate_index // columns) * panel_height
        plot_left, plot_top = panel_x + 50, panel_y + 42
        plot_width, plot_height = panel_width - 85, panel_height - 90
        elements.extend(
            (
                f'<rect x="{panel_x + 12}" y="{panel_y + 4}" width="{panel_width - 24}" '
                f'height="{panel_height - 18}" fill="#fafafa" stroke="#d4d4d4"/>',
                f'<text x="{panel_x + 24}" y="{panel_y + 28}" font-family="monospace" '
                f'font-size="12" fill="#262626">{xml_escape(candidate_id[:48])}</text>',
            )
        )
        legend_x = panel_x + 24
        for path_index, (name, points) in enumerate(paths.items()):
            color = path_colors[path_index % len(path_colors)]
            screen_points = []
            for point in points:
                projected_x, projected_y = _project_xyz(point)
                screen_x = plot_left + (projected_x - min_x) / (max_x - min_x) * plot_width
                screen_y = plot_top + (max_y - projected_y) / (max_y - min_y) * plot_height
                screen_points.append((screen_x, screen_y))
            if not screen_points:
                continue
            point_string = " ".join(
                f"{screen_x:.2f},{screen_y:.2f}" for screen_x, screen_y in screen_points
            )
            elements.extend(
                (
                    f'<polyline points="{point_string}" fill="none" stroke="{color}" '
                    'stroke-width="2.5" stroke-linejoin="round"/>',
                    f'<circle cx="{screen_points[-1][0]:.2f}" cy="{screen_points[-1][1]:.2f}" '
                    f'r="4" fill="{color}"/>',
                    f'<rect x="{legend_x}" y="{panel_y + panel_height - 39}" width="14" '
                    f'height="4" fill="{color}"/>',
                    f'<text x="{legend_x + 20}" y="{panel_y + panel_height - 33}" '
                    f'font-family="sans-serif" font-size="10" fill="#404040">'
                    f'{xml_escape(name[:18])}</text>',
                )
            )
            legend_x += 100
    elements.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return True


def _export_trajectory_overlays(
    run_dir: Path,
    output_dir: Path,
) -> list[dict[str, str]]:
    exports: list[dict[str, str]] = []
    for source in sorted(run_dir.rglob("oracle_futures.json")):
        payload = _load_json(source)
        if not isinstance(payload, list):
            continue
        relative = source.relative_to(run_dir).with_suffix(".svg")
        destination = output_dir / "trajectories" / relative
        if _write_trajectory_overlay(destination, payload):
            exports.append(
                {
                    "source": str(source.relative_to(run_dir)),
                    "output": str(destination.relative_to(output_dir)),
                }
            )
    return exports


def _chart_sections(title: str, items: list[dict[str, str]], alt: str) -> str:
    if not items:
        return ""
    charts = "".join(
        f'<figure><img class="chart" src="{html.escape(item["output"])}" '
        f'alt="{html.escape(alt)}"><figcaption>{html.escape(item["source"])}</figcaption>'
        "</figure>"
        for item in items
    )
    return f'<section><h2>{html.escape(title)}</h2><div class="chart-grid">{charts}</div></section>'


def _write_index(
    path: Path,
    run_dir: Path,
    snapshots: list[dict[str, Any]],
    progress_output: str | None,
    timelines: list[dict[str, str]],
    scores: list[dict[str, str]],
    trajectories: list[dict[str, str]],
) -> None:
    cards = "\n".join(
        f'<figure><img loading="lazy" src="{html.escape(item["output"])}" '
        f'alt="{html.escape(item["array"])}"><figcaption>'
        f'{html.escape(item["source"])} :: {html.escape(item["array"])}</figcaption></figure>'
        for item in snapshots
    )
    progress = (
        f'<section><h2>Execution progress</h2><img class="chart" src="{progress_output}" '
        'alt="Execution progress chart"></section>'
        if progress_output
        else ""
    )
    timeline_html = "".join(
        f'<section><h2>{html.escape(item["source"])}</h2>'
        f'<img class="chart" src="{html.escape(item["output"])}" '
        'alt="Coordination event timeline"></section>'
        for item in timelines
    )
    score_html = _chart_sections(
        "Candidate score decomposition",
        scores,
        "Learned candidate score decomposition",
    )
    trajectory_html = _chart_sections(
        "Oracle future trajectory overlays",
        trajectories,
        "Oracle rollout trajectory overlay",
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CoWAM run visuals</title>
<style>
body {{ margin: 0; font: 14px/1.45 system-ui, sans-serif; color: #171717; background: #f5f5f4; }}
header, section {{ padding: 20px 24px; }}
h1, h2 {{ margin: 0 0 12px; letter-spacing: 0; }}
.grid {{
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 12px;
  padding: 0 24px 24px;
}}
.chart-grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
figure {{ margin: 0; border: 1px solid #d6d3d1; background: white; }}
figure img, .chart {{ display: block; width: 100%; height: auto; }}
figcaption {{ padding: 8px 10px; overflow-wrap: anywhere; }}
section {{ background: white; border-top: 1px solid #d6d3d1; }}
</style>
</head>
<body>
<header><h1>CoWAM run visuals</h1><div>{html.escape(run_dir.name)}</div></header>
{progress}
{timeline_html}
{score_html}
{trajectory_html}
<section><h2>Persisted RGB decision states</h2></section>
<div class="grid">{cards}</div>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def export_run_visuals(run_dir: Path | str, output_dir: Path | str) -> dict[str, Any]:
    """Export persisted RGB arrays and structured timelines into viewable files."""
    root = Path(run_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    destination.mkdir(parents=True, exist_ok=True)
    snapshots = _export_snapshots(root, destination)
    progress_series = _load_progress_series(root)
    progress_output = None
    if progress_series:
        progress_path = destination / "progress.svg"
        _write_progress_svg(progress_path, progress_series)
        progress_output = str(progress_path.relative_to(destination))
    timelines = _export_event_timelines(root, destination)
    scores = _export_candidate_scores(root, destination)
    trajectories = _export_trajectory_overlays(root, destination)
    _write_index(
        destination / "index.html",
        root,
        snapshots,
        progress_output,
        timelines,
        scores,
        trajectories,
    )
    manifest = {
        "schema_version": VISUAL_EXPORT_VERSION,
        "source_run": str(root),
        "snapshot_count": len(snapshots),
        "snapshots": snapshots,
        "progress": {
            "output": progress_output,
            "series": {name: len(values) for name, values in progress_series.items()},
        },
        "timeline_count": len(timelines),
        "timelines": timelines,
        "score_decomposition_count": len(scores),
        "score_decompositions": scores,
        "trajectory_overlay_count": len(trajectories),
        "trajectory_overlays": trajectories,
        "limitations": [
            (
                "Persisted futures contain structured state, object, contact, and progress "
                "data but no per-frame RGB."
            ),
            "Exported PNGs are decision-state observations, not rendered future videos.",
            (
                "Trajectory overlays visualize simulator Oracle rollouts in an isometric "
                "XYZ projection; the learned latent future is not decoded to metric XYZ."
            ),
        ],
    }
    (destination / "visual_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
