#!/usr/bin/env python3
"""Create a flat review package from the strongest OC-CoWAM matched runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BRANCH_ORDER = (
    "xwam_top1",
    "xwam_static_collision",
    "xwam_current_action",
    "xwam_future_consensus",
    "xwam_cowam",
    "xwam_oc_cowam",
    "xwam_oracle",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(source: Path, target: Path) -> dict[str, str]:
    shutil.copy2(source, target)
    return {"file": target.name, "sha256": _sha256(target)}


def _export_endpoint_pngs(
    source: Path,
    output: Path,
    *,
    stem: str,
) -> tuple[list[dict[str, str]], dict[str, Image.Image]]:
    arrays = np.load(source)
    files = []
    images = {}
    for endpoint in ("first", "last"):
        image = Image.fromarray(arrays[f"{endpoint}_rgb"])
        target = output / f"{stem}_{endpoint}.png"
        image.save(target, optimize=True)
        files.append({"file": target.name, "sha256": _sha256(target)})
        images[endpoint] = image
    return files, images


def _export_grid(
    output: Path,
    *,
    rank: int,
    task: str,
    seed: int,
    endpoint_images: dict[str, dict[str, Image.Image]],
) -> Path | None:
    if not all(branch in endpoint_images for branch in BRANCH_ORDER):
        return None
    panel_width = 320
    panel_height = 240
    label_height = 30
    row_label_width = 54
    canvas = Image.new(
        "RGB",
        (
            row_label_width + panel_width * len(BRANCH_ORDER),
            label_height + panel_height * 2,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for column, branch in enumerate(BRANCH_ORDER):
        x = row_label_width + column * panel_width
        label = branch.removeprefix("xwam_").replace("_", " ")
        draw.text((x + 6, 7), label, fill="black", font=font)
        for row, endpoint in enumerate(("first", "last")):
            image = endpoint_images[branch][endpoint].resize(
                (panel_width, panel_height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(image, (x, label_height + row * panel_height))
    draw.text((8, label_height + 8), "Start", fill="black", font=font)
    draw.text(
        (8, label_height + panel_height + 8),
        "End",
        fill="black",
        font=font,
    )
    target = output / (
        f"{rank:02d}_{task}_seed-{seed}_paper_grid_7x2.png"
    )
    canvas.save(target, optimize=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-branches", type=int, default=2)
    args = parser.parse_args()

    aggregate_path = args.aggregate.expanduser().resolve()
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Refusing existing review directory: {output}")
    output.mkdir(parents=True)
    positive = {
        (str(row["task"]), int(row["seed"]))
        for row in aggregate["positive_assignments"]
    }
    matched = [
        row
        for row in aggregate["runs"]
        if len(row["branches"]) >= args.minimum_branches and row["ok"]
    ]
    ranked = sorted(
        matched,
        key=lambda row: (
            (row["task"], row["seed"]) not in positive,
            row["task"],
            row["seed"],
        ),
    )[:3]
    files = []
    for rank, run in enumerate(ranked, start=1):
        endpoint_images: dict[str, dict[str, Image.Image]] = {}
        for branch, result in sorted(run["branches"].items()):
            stem = f"{rank:02d}_{run['task']}_seed-{run['seed']}_{branch}"
            common = {
                "task": run["task"],
                "seed": run["seed"],
                "branch": branch,
                "positive_opportunity": (run["task"], run["seed"]) in positive,
            }
            media_manifest = result.get("media_manifest") or {}
            videos = dict(media_manifest.get("videos") or {})
            if not videos and result.get("video"):
                videos["composite"] = result["video"]
            for camera, source_value in sorted(videos.items()):
                video = Path(source_value)
                if video.is_file():
                    copied = _copy(
                        video,
                        output / f"{stem}_{camera}_video{video.suffix}",
                    )
                    files.append(
                        {
                            **copied,
                            **common,
                            "kind": f"{camera}_video",
                        }
                    )
            events = list(media_manifest.get("events") or [])
            selected_event_indices = {0, len(events) - 1} if events else set()
            for source_value in media_manifest.get("screenshots") or []:
                screenshot = Path(source_value)
                if not screenshot.is_file():
                    continue
                selected_event = next(
                    (
                        index
                        for index in selected_event_indices
                        if f"__event-{index:03d}-" in screenshot.name
                    ),
                    None,
                )
                if selected_event is None:
                    continue
                endpoint_name = (
                    "initial" if selected_event == 0 else "terminal"
                )
                camera = screenshot.stem.rsplit("__", maxsplit=1)[-1]
                copied = _copy(
                    screenshot,
                    output
                    / f"{stem}_{endpoint_name}_{camera}{screenshot.suffix}",
                )
                files.append(
                    {
                        **copied,
                        **common,
                        "kind": f"{endpoint_name}_{camera}_png",
                    }
                )
            endpoint = (
                Path(result["endpoint_frames"])
                if result.get("endpoint_frames")
                else None
            )
            if endpoint is not None and endpoint.is_file():
                exported, images = _export_endpoint_pngs(
                    endpoint,
                    output,
                    stem=stem,
                )
                endpoint_images[branch] = images
                for copied in exported:
                    kind = "first_png" if copied["file"].endswith("_first.png") else "last_png"
                    files.append({**copied, **common, "kind": kind})
        grid = _export_grid(
            output,
            rank=rank,
            task=run["task"],
            seed=run["seed"],
            endpoint_images=endpoint_images,
        )
        if grid is not None:
            files.append(
                {
                    "file": grid.name,
                    "sha256": _sha256(grid),
                    "task": run["task"],
                    "seed": run["seed"],
                    "branch": "seven_branch_comparison",
                    "kind": "paper_grid_7x2",
                    "positive_opportunity": (
                        run["task"],
                        run["seed"],
                    )
                    in positive,
                }
            )
    checksum_path = output / "99_SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(f"{row['sha256']}  {row['file']}\n" for row in files),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "0.1.0",
        "aggregate": str(aggregate_path),
        "aggregate_sha256": _sha256(aggregate_path),
        "flat_directory": str(output),
        "file_count": len(files),
        "files": files,
        "checksum_file": checksum_path.name,
        "checksum_file_sha256": _sha256(checksum_path),
        "ok": bool(files),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
