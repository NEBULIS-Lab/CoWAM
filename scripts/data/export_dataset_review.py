#!/usr/bin/env python3
"""Export a stratified human-review packet for a CoWAM dataset."""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAMERA_NAMES = ("front", "head", "left wrist", "right wrist")
COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#E69F00",
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _line_plot(
    draw: ImageDraw.ImageDraw,
    values: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    color: str,
) -> None:
    left, top, right, bottom = box
    if len(values) < 2:
        return
    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))
    scale = max(maximum - minimum, 1e-6)
    points = [
        (
            left + int(index * (right - left) / (len(values) - 1)),
            bottom - int((float(value) - minimum) * (bottom - top) / scale),
        )
        for index, value in enumerate(values)
    ]
    draw.line(points, fill=color, width=2)


def _render_group(
    group: dict[str, Any],
    samples: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    output_path: Path,
) -> dict[str, Any]:
    canvas = Image.new("RGB", (1280, 900), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title = (
        f"{group['group_id']} | {group['task']} | seed {group['seed']} | "
        f"{group['primary_split']} | K={group['candidate_count']}"
    )
    draw.text((20, 15), title, fill="black", font=font)
    camera_width, camera_height = 300, 225
    for index, (name, image) in enumerate(zip(CAMERA_NAMES, arrays["images"], strict=True)):
        x = 20 + index * 315
        resized = Image.fromarray(image).resize((camera_width, camera_height))
        canvas.paste(resized, (x, 45))
        draw.text((x, 275), name, fill="black", font=font)

    draw.text((20, 310), "Left gripper action", fill="black", font=font)
    draw.text((20, 535), "Right gripper action", fill="black", font=font)
    for candidate_index, action in enumerate(arrays["actions"]):
        color = COLORS[candidate_index % len(COLORS)]
        _line_plot(draw, action[:, 6], (20, 335, 610, 505), color=color)
        _line_plot(draw, action[:, 13], (20, 560, 610, 730), color=color)

    draw.rectangle((650, 310, 1260, 840), outline="#777777", width=1)
    y = 325
    invalid_count = 0
    ivji_count = 0
    for sample in samples:
        label = sample["labels"]
        invalid = not label["coordination_valid"]
        invalid_count += int(invalid)
        ivji_count += int(sample["ivji"])
        color = COLORS[sample["candidate_index"] % len(COLORS)]
        draw.rectangle((665, y + 2, 675, y + 12), fill=color)
        text = (
            f"{sample['candidate_index']:02d} {sample['origin']:<10} "
            f"valid={label['coordination_valid']} success={label['task_success']} "
            f"IVJI={sample['ivji']} failures={','.join(label['failure_modes']) or '-'}"
        )
        draw.text((682, y), text, fill="black", font=font)
        y += 24
        if y > 810:
            break
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return {
        "group_id": group["group_id"],
        "task": group["task"],
        "seed": group["seed"],
        "split": group["primary_split"],
        "candidate_count": group["candidate_count"],
        "invalid_count": invalid_count,
        "ivji_count": ivji_count,
        "image": output_path.name,
        "finite_actions": bool(np.isfinite(arrays["actions"]).all()),
        "finite_futures": bool(np.isfinite(arrays["future"]).all()),
        "candidate_alignment": len(samples) == arrays["actions"].shape[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups-per-split", type=int, default=4)
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite review packet: {output_dir}")
    output_dir.mkdir(parents=True)
    groups = _jsonl(dataset_dir / "groups.jsonl")
    samples = _jsonl(dataset_dir / "samples.jsonl")
    samples_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        samples_by_group[sample["group_id"]].append(sample)
    selected = []
    for split in ("train", "validation", "test"):
        candidates = [group for group in groups if group["primary_split"] == split]
        candidates.sort(
            key=lambda group: (
                not any(
                    not sample["labels"]["coordination_valid"]
                    for sample in samples_by_group[group["group_id"]]
                ),
                group["task"],
                group["group_id"],
            )
        )
        selected.extend(candidates[: args.groups_per_split])

    review_rows = []
    for group in selected:
        with np.load(dataset_dir / group["array_path"], allow_pickle=False) as payload:
            arrays = {key: np.asarray(payload[key]) for key in payload.files}
        review_rows.append(
            _render_group(
                group,
                samples_by_group[group["group_id"]],
                arrays,
                output_dir / f"{group['group_id']}.png",
            )
        )
    report = {
        "schema_version": "0.1.0",
        "dataset": str(dataset_dir),
        "review_group_count": len(review_rows),
        "all_checks_pass": all(
            row["finite_actions"]
            and row["finite_futures"]
            and row["candidate_alignment"]
            for row in review_rows
        ),
        "groups": review_rows,
    }
    (output_dir / "review.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(row['split'])}</td>"
        f"<td>{html.escape(row['task'])}</td>"
        f"<td>{row['seed']}</td><td>{row['invalid_count']}</td><td>{row['ivji_count']}</td>"
        f"<td><a href='{html.escape(row['image'])}'>"
        f"<img src='{html.escape(row['image'])}'></a></td>"
        "</tr>"
        for row in review_rows
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CoWAM dataset review</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse}}
td,th{{border:1px solid #bbb;padding:6px;vertical-align:top}}img{{width:640px;height:auto}}</style>
</head><body><h1>CoWAM counterfactual dataset review</h1>
<p>Dataset: {html.escape(str(dataset_dir))}</p>
<table><thead><tr><th>Split</th><th>Task</th><th>Seed</th><th>Invalid</th><th>IVJI</th>
<th>Observation and candidate audit</th></tr></thead><tbody>{rows}</tbody></table></body></html>
"""
    (output_dir / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
