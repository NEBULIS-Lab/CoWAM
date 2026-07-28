#!/usr/bin/env python3
"""Export E11 formal evidence as a flat reviewer and paper-figure package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TASK_ORDER = ("lift_pot", "pick_dual_bottles", "place_can_basket")
TASK_LABELS = {
    "lift_pot": "Lift pot",
    "pick_dual_bottles": "Pick bottles",
    "place_can_basket": "Place can",
}
ROLE_LABELS = {
    "controlled_stress": "Controlled mismatch",
    "oc_positive": "OC-CoWAM rescue",
}
ROLE_COLORS = {
    "controlled_stress": (166, 54, 63),
    "oc_positive": (24, 116, 91),
}
RGBD_ROLE_LABELS = {
    "controlled_stress": "Controlled mismatch",
    "rgbd_rescue": "RGB-D rescue",
}
RGBD_ROLE_COLORS = {
    "controlled_stress": (166, 54, 63),
    "rgbd_rescue": (31, 119, 180),
}
METHOD_LABELS = {
    "policy_top1": "Policy Top-1",
    "static_collision": "Static collision",
    "current_action": "Current+Action",
    "future_consensus": "Future-Consensus",
    "cowam": "CoWAM",
    "oc_cowam": "OC-CoWAM",
    "no_utility_floor": "No utility floor",
    "no_intervention_margin": "No margin",
    "no_risk_ucb": "No risk UCB",
}
METHOD_COLORS = {
    "policy_top1": "#4C78A8",
    "static_collision": "#8A817C",
    "current_action": "#E45756",
    "future_consensus": "#B279A2",
    "cowam": "#72B7B2",
    "oc_cowam": "#18745B",
    "no_utility_floor": "#F2CF5B",
    "no_intervention_margin": "#FF9D4D",
    "no_risk_ucb": "#9D755D",
}
METHOD_MARKERS = {
    "policy_top1": "o",
    "static_collision": "^",
    "current_action": "X",
    "future_consensus": "D",
    "cowam": "P",
    "oc_cowam": "*",
    "no_utility_floor": "s",
    "no_intervention_margin": "v",
    "no_risk_ucb": "<",
}
MAIN_METHODS = (
    "policy_top1",
    "static_collision",
    "current_action",
    "future_consensus",
    "cowam",
    "oc_cowam",
)
ABLATION_METHODS = (
    "no_utility_floor",
    "no_intervention_margin",
    "no_risk_ucb",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def _sample_video(path: Path, count: int) -> tuple[list[np.ndarray], list[int]]:
    reader = imageio.get_reader(path)
    try:
        frame_count = int(reader.count_frames())
        if frame_count <= 0:
            raise ValueError(f"Empty video: {path}")
        indices = np.rint(np.linspace(0, frame_count - 1, count)).astype(int).tolist()
        frames = [np.asarray(reader.get_data(index), dtype=np.uint8) for index in indices]
    finally:
        reader.close()
    return frames, indices


def _row(case: dict[str, Any], method: str, stratum: str) -> dict[str, Any]:
    matches = [
        row
        for row in case["rows"]
        if row["method"] == method and row["stratum"] == stratum
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {method}/{stratum} row for "
            f"{case['task']} seed {case['seed']}, found {len(matches)}"
        )
    return matches[0]


def _representative_score(case: dict[str, Any]) -> float:
    row = _row(case, "oc_cowam", "opportunity_positive")
    return float(row["selected"]["progress_delta"]) - float(
        row["baseline"]["progress_delta"]
    )


def _select_representatives(
    aggregate: dict[str, Any],
    *,
    allow_partial: bool,
) -> dict[str, dict[str, Any]]:
    representatives = {}
    for task in TASK_ORDER:
        eligible = []
        for case in aggregate["cases"]:
            if case["task"] != task or not case["engineering_valid"]:
                continue
            positive = _row(case, "oc_cowam", "opportunity_positive")
            negative = _row(case, "oc_cowam", "opportunity_negative")
            if (
                case["positive_opportunity"]
                and case["negative_baseline_valid"]
                and positive["rescue"]
                and not positive["harmful_intervention"]
                and not negative["false_intervention"]
                and not negative["harmful_intervention"]
            ):
                eligible.append(case)
        if eligible:
            representatives[task] = max(
                eligible,
                key=lambda case: (
                    _representative_score(case),
                    -int(case["seed"]),
                ),
            )
    missing = [task for task in TASK_ORDER if task not in representatives]
    if missing and not allow_partial:
        raise ValueError(
            "Cannot build the frozen 3x2 task figure; no eligible representative "
            f"for: {', '.join(missing)}"
        )
    return representatives


def _media_role_for_candidate(
    report: dict[str, Any],
    candidate_id: str,
) -> str | None:
    for role, media in report["full_evaluation"]["media"].items():
        if media.get("candidate_id") == candidate_id:
            return role
    return None


def _select_rgbd_representatives(
    aggregate: dict[str, Any],
    confirmation: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    aggregate_cases = {
        (case["task"], int(case["seed"])): case
        for case in aggregate["cases"]
        if case["engineering_valid"]
    }
    eligible: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for confirmation_case in confirmation["cases"]:
        positive = confirmation_case["rows"]["rgb_depth"]["opportunity_positive"]
        negative = confirmation_case["rows"]["rgb_depth"]["opportunity_negative"]
        if not (
            confirmation_case["positive_opportunity"]
            and confirmation_case["negative_baseline_valid"]
            and positive["rescue"]
            and not positive["harmful_intervention"]
            and not negative["false_intervention"]
            and not negative["harmful_intervention"]
        ):
            continue
        key = (confirmation_case["task"], int(confirmation_case["seed"]))
        aggregate_case = aggregate_cases.get(key)
        if aggregate_case is None:
            continue
        report = _load_report(aggregate_case)
        media_role = _media_role_for_candidate(
            report,
            positive["selected_candidate_id"],
        )
        if media_role is None:
            continue
        eligible[confirmation_case["task"]].append(
            {
                "case": aggregate_case,
                "confirmation_case": confirmation_case,
                "media_role": media_role,
                "progress_gain": (
                    float(positive["selected"]["progress_delta"])
                    - float(positive["baseline"]["progress_delta"])
                ),
            }
        )
    return {
        task: max(
            cases,
            key=lambda item: (
                item["progress_gain"],
                -int(item["case"]["seed"]),
            ),
        )
        for task, cases in eligible.items()
    }


def _load_report(case: dict[str, Any]) -> dict[str, Any]:
    path = Path(case["path"]).expanduser().resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["full_evaluation"]["checks"]["all_media_qa_pass"]:
        raise ValueError(f"Media QA failed for {path}")
    return report


def _make_8x2(
    rows: list[tuple[str, tuple[int, int, int], list[np.ndarray]]],
    output: Path,
) -> None:
    tile_width, tile_height = 384, 288
    column_header, row_header = 40, 48
    canvas = Image.new(
        "RGB",
        (8 * tile_width, column_header + 2 * (row_header + tile_height)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    header_font = _font(23, bold=True)
    row_font = _font(27, bold=True)
    for index in range(8):
        label = f"{round(100 * index / 7):d}%"
        box = draw.textbbox((0, 0), label, font=header_font)
        x = index * tile_width + (tile_width - (box[2] - box[0])) // 2
        draw.text((x, 6), label, fill=(35, 35, 35), font=header_font)
    for row_index, (label, color, frames) in enumerate(rows):
        y = column_header + row_index * (row_header + tile_height)
        draw.rectangle((0, y, canvas.width, y + row_header), fill=color)
        draw.text((16, y + 7), label, fill="white", font=row_font)
        for column_index, frame in enumerate(frames):
            tile = Image.fromarray(frame[..., :3]).resize(
                (tile_width, tile_height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(tile, (column_index * tile_width, y + row_header))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def _make_task_grid(
    representatives: dict[str, dict[str, Any]],
    reports: dict[str, dict[str, Any]],
    output: Path,
) -> list[dict[str, Any]]:
    tasks = [task for task in TASK_ORDER if task in representatives]
    tile_width, tile_height = 480, 360
    column_header, row_header = 52, 46
    canvas = Image.new(
        "RGB",
        (
            len(tasks) * tile_width,
            column_header + 2 * (row_header + tile_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    column_font = _font(28, bold=True)
    row_font = _font(25, bold=True)
    sources = []
    for column, task in enumerate(tasks):
        label = TASK_LABELS[task]
        box = draw.textbbox((0, 0), label, font=column_font)
        x = column * tile_width + (tile_width - (box[2] - box[0])) // 2
        draw.text((x, 8), label, fill=(35, 35, 35), font=column_font)
        for row_index, role in enumerate(ROLE_LABELS):
            media = reports[task]["full_evaluation"]["media"][role]["manifest"]
            video = Path(media["videos"]["front_camera"])
            frames, indices = _sample_video(video, 17)
            frame = frames[-1]
            y = column_header + row_index * (row_header + tile_height)
            draw.rectangle(
                (column * tile_width, y, (column + 1) * tile_width, y + row_header),
                fill=ROLE_COLORS[role],
            )
            draw.text(
                (column * tile_width + 12, y + 7),
                ROLE_LABELS[role],
                fill="white",
                font=row_font,
            )
            tile = Image.fromarray(frame[..., :3]).resize(
                (tile_width, tile_height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(tile, (column * tile_width, y + row_header))
            sources.append(
                {
                    "task": task,
                    "seed": int(representatives[task]["seed"]),
                    "role": role,
                    "video": str(video),
                    "source_frame_index": indices[-1],
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)
    return sources


def _make_rgbd_task_grid(
    representatives: dict[str, dict[str, Any]],
    reports: dict[str, dict[str, Any]],
    output: Path,
) -> list[dict[str, Any]]:
    tasks = [task for task in TASK_ORDER if task in representatives]
    tile_width, tile_height = 480, 360
    column_header, row_header = 52, 46
    canvas = Image.new(
        "RGB",
        (
            len(tasks) * tile_width,
            column_header + 2 * (row_header + tile_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    column_font = _font(28, bold=True)
    row_font = _font(25, bold=True)
    sources = []
    for column, task in enumerate(tasks):
        label = TASK_LABELS[task]
        box = draw.textbbox((0, 0), label, font=column_font)
        x = column * tile_width + (tile_width - (box[2] - box[0])) // 2
        draw.text((x, 8), label, fill=(35, 35, 35), font=column_font)
        source_roles = (
            ("controlled_stress", "controlled_stress"),
            ("rgbd_rescue", representatives[task]["media_role"]),
        )
        for row_index, (display_role, source_role) in enumerate(source_roles):
            media = reports[task]["full_evaluation"]["media"][source_role]["manifest"]
            video = Path(media["videos"]["front_camera"])
            frames, indices = _sample_video(video, 17)
            frame = frames[-1]
            y = column_header + row_index * (row_header + tile_height)
            draw.rectangle(
                (column * tile_width, y, (column + 1) * tile_width, y + row_header),
                fill=RGBD_ROLE_COLORS[display_role],
            )
            draw.text(
                (column * tile_width + 12, y + 7),
                RGBD_ROLE_LABELS[display_role],
                fill="white",
                font=row_font,
            )
            tile = Image.fromarray(frame[..., :3]).resize(
                (tile_width, tile_height),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(tile, (column * tile_width, y + row_header))
            sources.append(
                {
                    "task": task,
                    "seed": int(representatives[task]["case"]["seed"]),
                    "role": display_role,
                    "source_media_role": source_role,
                    "video": str(video),
                    "source_frame_index": indices[-1],
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)
    return sources


def _plot_rgbd_confirmation(
    confirmation: dict[str, Any],
    *,
    output_prefix: Path,
) -> list[dict[str, Any]]:
    metrics = (
        ("Rescues", "rescue_count"),
        ("False interventions", "false_intervention_count"),
        ("Harmful interventions", "harmful_intervention_count"),
    )
    methods = (
        ("rgb_depth", "RGB-D", "#1F77B4"),
        ("future_consensus", "Future-Consensus", "#B279A2"),
    )
    rows = []
    for method, label, _ in methods:
        summary = confirmation["method_summary"][method]
        rows.append(
            {
                "method": method,
                "label": label,
                **{key: int(summary[key]) for _, key in metrics},
            }
        )
    figure, axis = plt.subplots(figsize=(3.25, 2.35))
    x = np.arange(len(metrics))
    width = 0.34
    for method_index, (method, label, color) in enumerate(methods):
        summary = confirmation["method_summary"][method]
        values = [int(summary[key]) for _, key in metrics]
        offset = (method_index - 0.5) * width
        bars = axis.bar(
            x + offset,
            values,
            width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.7,
        )
        axis.bar_label(bars, padding=2, fontsize=7)
    axis.set_xticks(x, [label for label, _ in metrics], rotation=12, ha="right")
    axis.set_ylabel("Confirmation assignments")
    axis.set_title("Prospective RGB-D confirmation", fontsize=9)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=7)
    axis.tick_params(labelsize=7)
    figure.tight_layout(pad=0.4)
    for suffix in (".png", ".pdf", ".svg"):
        figure.savefig(output_prefix.with_suffix(suffix), dpi=300)
    plt.close(figure)
    return rows


def _risk_coverage_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        for row in case["rows"]:
            if row["method"] in METHOD_LABELS:
                groups[row["method"]].append(row)
    output = []
    for method in (*MAIN_METHODS, *ABLATION_METHODS):
        rows = groups[method]
        interventions = sum(bool(row["intervention"]) for row in rows)
        beneficial = sum(bool(row["beneficial_intervention"]) for row in rows)
        unsupported = interventions - beneficial
        output.append(
            {
                "method": method,
                "label": METHOD_LABELS[method],
                "decision_count": len(rows),
                "intervention_count": interventions,
                "beneficial_intervention_count": beneficial,
                "unsupported_intervention_count": unsupported,
                "coverage": interventions / len(rows) if rows else 0.0,
                "risk": unsupported / interventions if interventions else 0.0,
            }
        )
    return output


def _plot_risk_coverage(
    rows: list[dict[str, Any]],
    *,
    output_prefix: Path,
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axis = plt.subplots(figsize=(3.35, 3.25), constrained_layout=True)
    for row in rows:
        mainline = row["method"] in MAIN_METHODS
        is_oc = row["method"] == "oc_cowam"
        axis.scatter(
            row["coverage"],
            row["risk"],
            s=72 if is_oc else 34,
            marker=METHOD_MARKERS[row["method"]],
            facecolor=(
                METHOD_COLORS[row["method"]]
                if mainline
                else "#FFFFFF"
            ),
            edgecolor=METHOD_COLORS[row["method"]],
            linewidth=1.0,
            label=row["label"],
            zorder=3,
        )
    axis.set_xlim(-0.025, 1.025)
    axis.set_ylim(-0.04, 1.04)
    axis.set_xlabel("Intervention coverage")
    axis.set_ylabel("Unsupported intervention risk")
    axis.set_title(
        "Intervention risk versus coverage",
        loc="left",
        fontweight="bold",
    )
    axis.grid(color="#E2E6EA", linewidth=0.6, zorder=0)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=5.4,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".svg", ".pdf"):
        fig.savefig(output_prefix.with_suffix(suffix), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _copy_case_media(
    *,
    task: str,
    case: dict[str, Any],
    report: dict[str, Any],
    review_root: Path,
) -> list[dict[str, Any]]:
    copied = []
    seed = int(case["seed"])
    for role in ROLE_LABELS:
        manifest = report["full_evaluation"]["media"][role]["manifest"]
        for view, source_value in sorted(manifest["videos"].items()):
            source = Path(source_value)
            target = review_root / f"video_{task}_seed-{seed}_{role}_{view}.mp4"
            shutil.copy2(source, target)
            copied.append(
                {
                    "file": target.name,
                    "kind": "executed_branch_video",
                    "task": task,
                    "seed": seed,
                    "role": role,
                    "view": view,
                }
            )
        for source_value in manifest["screenshots"]:
            source = Path(source_value)
            target = review_root / f"frame_{task}_seed-{seed}_{role}_{source.name}"
            shutil.copy2(source, target)
            copied.append(
                {
                    "file": target.name,
                    "kind": "executed_branch_event_frame",
                    "task": task,
                    "seed": seed,
                    "role": role,
                }
            )
    return copied


def _copy_rgbd_case_media(
    *,
    task: str,
    representative: dict[str, Any],
    report: dict[str, Any],
    review_root: Path,
) -> list[dict[str, Any]]:
    seed = int(representative["case"]["seed"])
    copied = []
    source_roles = (
        ("rgbd_controlled_stress", "controlled_stress"),
        ("rgbd_rescue", representative["media_role"]),
    )
    for display_role, source_role in source_roles:
        media = report["full_evaluation"]["media"][source_role]["manifest"]
        for view, source_value in media["videos"].items():
            source = Path(source_value)
            target = review_root / f"video_{task}_seed-{seed}_{display_role}_{view}.mp4"
            shutil.copy2(source, target)
            copied.append(
                {
                    "file": target.name,
                    "kind": "executed_branch_video",
                    "task": task,
                    "seed": seed,
                    "role": display_role,
                    "source_media_role": source_role,
                    "view": view,
                }
            )
        for source_value in media["screenshots"]:
            source = Path(source_value)
            target = review_root / (
                f"frame_{task}_seed-{seed}_{display_role}_{source.name}"
            )
            shutil.copy2(source, target)
            copied.append(
                {
                    "file": target.name,
                    "kind": "executed_branch_event_frame",
                    "task": task,
                    "seed": seed,
                    "role": display_role,
                    "source_media_role": source_role,
                }
            )
    return copied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--paper-figures-root", type=Path)
    parser.add_argument("--rgbd-confirmation", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    aggregate_path = args.aggregate.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    matrix_path = args.matrix.expanduser().resolve()
    review_root = args.review_root.expanduser().resolve()
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    if not aggregate["engineering_complete"] and not args.allow_partial:
        raise ValueError("E11 aggregate is not complete on the exact frozen matrix")
    if review_root.exists() and any(review_root.iterdir()):
        raise FileExistsError(f"Refusing non-empty review folder: {review_root}")
    review_root.mkdir(parents=True, exist_ok=True)

    representatives = _select_representatives(
        aggregate,
        allow_partial=args.allow_partial,
    )
    if not representatives and not args.allow_partial:
        raise ValueError("No eligible E11 OC-CoWAM rescue case is available")
    reports = {
        task: _load_report(case) for task, case in representatives.items()
    }
    strongest_task = None
    sampled_sources = []
    task_grid_sources = []
    paper_figure_sources = []
    if representatives:
        strongest_task = max(
            representatives,
            key=lambda task: (
                _representative_score(representatives[task]),
                -TASK_ORDER.index(task),
            ),
        )
        strongest_case = representatives[strongest_task]
        strongest_report = reports[strongest_task]
        sampled_rows = []
        for role in ROLE_LABELS:
            video = Path(
                strongest_report["full_evaluation"]["media"][role]["manifest"][
                    "videos"
                ]["front_camera"]
            )
            frames, indices = _sample_video(video, 8)
            sampled_rows.append((ROLE_LABELS[role], ROLE_COLORS[role], frames))
            for sample_index, (frame, source_index) in enumerate(
                zip(frames, indices, strict=True)
            ):
                target = review_root / (
                    f"figure_source_8x2_{strongest_task}_"
                    f"seed-{strongest_case['seed']}_{role}_"
                    f"sample-{sample_index:02d}_source-{source_index:04d}.png"
                )
                imageio.imwrite(target, frame)
            sampled_sources.append(
                {
                    "task": strongest_task,
                    "seed": int(strongest_case["seed"]),
                    "role": role,
                    "video": str(video),
                    "sampled_frame_indices": indices,
                }
            )
        figure_8x2 = review_root / "figure_e11_controlled_rescue_8x2.png"
        _make_8x2(sampled_rows, figure_8x2)
        task_grid_name = (
            "figure_e11_task_process_3x2.png"
            if len(representatives) == len(TASK_ORDER)
            else f"figure_e11_task_process_{len(representatives)}x2_partial.png"
        )
        figure_3x2 = review_root / task_grid_name
        task_grid_sources = _make_task_grid(
            representatives,
            reports,
            figure_3x2,
        )
        paper_figure_sources.extend([figure_8x2, figure_3x2])
    risk_rows = _risk_coverage_rows(aggregate["cases"])
    risk_prefix = review_root / "figure_e11_risk_coverage"
    _plot_risk_coverage(risk_rows, output_prefix=risk_prefix)
    risk_csv = review_root / "source_data_e11_risk_coverage.csv"
    with risk_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(risk_rows[0]))
        writer.writeheader()
        writer.writerows(risk_rows)

    files = []
    paper_figure_sources.extend(
        [
            risk_prefix.with_suffix(".png"),
            risk_prefix.with_suffix(".pdf"),
            risk_prefix.with_suffix(".svg"),
        ]
    )
    for task, case in representatives.items():
        files.extend(
            _copy_case_media(
                task=task,
                case=case,
                report=reports[task],
                review_root=review_root,
            )
        )

    rgbd_confirmation = None
    rgbd_representatives: dict[str, dict[str, Any]] = {}
    rgbd_task_grid_sources: list[dict[str, Any]] = []
    rgbd_sampled_sources: list[dict[str, Any]] = []
    rgbd_figure_names: list[str] = []
    if args.rgbd_confirmation:
        rgbd_confirmation_path = args.rgbd_confirmation.expanduser().resolve()
        rgbd_confirmation = json.loads(
            rgbd_confirmation_path.read_text(encoding="utf-8")
        )
        rgbd_representatives = _select_rgbd_representatives(
            aggregate,
            rgbd_confirmation,
        )
        rgbd_reports = {
            task: _load_report(item["case"])
            for task, item in rgbd_representatives.items()
        }
        rgbd_outcome_prefix = review_root / "figure_e11_rgbd_confirmation_outcomes"
        rgbd_rows = _plot_rgbd_confirmation(
            rgbd_confirmation,
            output_prefix=rgbd_outcome_prefix,
        )
        rgbd_csv = review_root / "source_data_e11_rgbd_confirmation_outcomes.csv"
        with rgbd_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(rgbd_rows[0]))
            writer.writeheader()
            writer.writerows(rgbd_rows)
        rgbd_figure_names.extend(
            [
                rgbd_outcome_prefix.with_suffix(suffix).name
                for suffix in (".png", ".pdf", ".svg")
            ]
        )
        paper_figure_sources.extend(
            [
                rgbd_outcome_prefix.with_suffix(suffix)
                for suffix in (".png", ".pdf", ".svg")
            ]
        )
        if rgbd_representatives:
            strongest_rgbd_task = max(
                rgbd_representatives,
                key=lambda task: (
                    rgbd_representatives[task]["progress_gain"],
                    -TASK_ORDER.index(task),
                ),
            )
            strongest_rgbd = rgbd_representatives[strongest_rgbd_task]
            strongest_rgbd_report = rgbd_reports[strongest_rgbd_task]
            rgbd_sampled_rows = []
            rgbd_source_roles = (
                ("controlled_stress", "controlled_stress"),
                ("rgbd_rescue", strongest_rgbd["media_role"]),
            )
            for display_role, source_role in rgbd_source_roles:
                video = Path(
                    strongest_rgbd_report["full_evaluation"]["media"][source_role][
                        "manifest"
                    ]["videos"]["front_camera"]
                )
                frames, indices = _sample_video(video, 8)
                rgbd_sampled_rows.append(
                    (
                        RGBD_ROLE_LABELS[display_role],
                        RGBD_ROLE_COLORS[display_role],
                        frames,
                    )
                )
                for sample_index, (frame, source_index) in enumerate(
                    zip(frames, indices, strict=True)
                ):
                    target = review_root / (
                        f"figure_source_rgbd_8x2_{strongest_rgbd_task}_"
                        f"seed-{strongest_rgbd['case']['seed']}_{display_role}_"
                        f"sample-{sample_index:02d}_source-{source_index:04d}.png"
                    )
                    imageio.imwrite(target, frame)
                rgbd_sampled_sources.append(
                    {
                        "task": strongest_rgbd_task,
                        "seed": int(strongest_rgbd["case"]["seed"]),
                        "role": display_role,
                        "source_media_role": source_role,
                        "video": str(video),
                        "sampled_frame_indices": indices,
                    }
                )
            rgbd_figure_8x2 = (
                review_root / "figure_e11_rgbd_controlled_rescue_8x2.png"
            )
            _make_8x2(rgbd_sampled_rows, rgbd_figure_8x2)
            rgbd_grid_name = (
                "figure_e11_rgbd_task_process_3x2.png"
                if len(rgbd_representatives) == len(TASK_ORDER)
                else (
                    "figure_e11_rgbd_task_process_"
                    f"{len(rgbd_representatives)}x2_partial.png"
                )
            )
            rgbd_figure_grid = review_root / rgbd_grid_name
            rgbd_task_grid_sources = _make_rgbd_task_grid(
                rgbd_representatives,
                rgbd_reports,
                rgbd_figure_grid,
            )
            rgbd_figure_names.extend(
                [rgbd_figure_8x2.name, rgbd_figure_grid.name]
            )
            paper_figure_sources.extend([rgbd_figure_8x2, rgbd_figure_grid])
            for task, representative in rgbd_representatives.items():
                files.extend(
                    _copy_rgbd_case_media(
                        task=task,
                        representative=representative,
                        report=rgbd_reports[task],
                        review_root=review_root,
                    )
                )
        shutil.copy2(
            rgbd_confirmation_path,
            review_root / "e11_rgbd_confirmation.json",
        )
        rgbd_markdown = rgbd_confirmation_path.with_suffix(".md")
        if rgbd_markdown.exists():
            shutil.copy2(
                rgbd_markdown,
                review_root / "e11_rgbd_confirmation.md",
            )
    for source, name in (
        (aggregate_path, "e11_aggregate.json"),
        (protocol_path, "e11_protocol.json"),
        (matrix_path, "e11_formal_matrix.json"),
    ):
        shutil.copy2(source, review_root / name)
    aggregate_markdown = aggregate_path.with_suffix(".md")
    if aggregate_markdown.exists():
        shutil.copy2(aggregate_markdown, review_root / "e11_aggregate.md")

    figure_contract = {
        "schema_version": "0.1.0",
        "backend": "python_pil_matplotlib",
        "core_conclusion": (
            "The full OC-CoWAM primary is reported from the exact frozen "
            "controlled-opportunity matrix; any RGB-D visual is a separately "
            "frozen prospective secondary confirmation."
        ),
        "evidence_logic": {
            "figure_e11_controlled_rescue_8x2": (
                "Eight synchronized global-camera frames compare the controlled "
                "mismatch against the selected OC-CoWAM rescue."
            ),
            "figure_e11_task_process_3x2": (
                "Three task columns and two matched branch rows test whether the "
                "qualitative effect spans the frozen task set."
            ),
            "figure_e11_risk_coverage": (
                "Each point reports observed intervention coverage and the "
                "fraction of interventions not labeled beneficial by the shared "
                "Oracle; squares denote OC-CoWAM ablations."
            ),
        },
        "review_risks": [
            "The positive stratum is a predeclared controlled stress test, not a "
            "natural-policy task-success evaluation.",
            "The risk-coverage plot compares frozen methods and ablations; it is "
            "not a post-hoc threshold sweep.",
            "Representative cases are selected mechanically from eligible formal "
            "cases by maximum progress gain, then lowest seed.",
        ],
        "layout": {
            "controlled_rescue": (
                "cross_double_column_8x2"
                if representatives
                else "unavailable_no_eligible_primary_rescue"
            ),
            "task_process": (
                "single_column_3x2"
                if len(representatives) == len(TASK_ORDER)
                else (
                    f"partial_{len(representatives)}x2"
                    if representatives
                    else "unavailable_no_eligible_primary_rescue"
                )
            ),
            "risk_coverage": "single_column",
        },
        "exports": {
            "raster": ["png"],
            "vector": ["pdf", "svg"],
            "source_data": ["csv", "json"],
        },
        "representatives": {
            task: {
                "seed": int(case["seed"]),
                "progress_gain": _representative_score(case),
                "source_report": case["path"],
                "source_report_sha256": _sha256(Path(case["path"])),
            }
            for task, case in representatives.items()
        },
        "strongest_8x2_task": strongest_task,
        "sampled_8x2_sources": sampled_sources,
        "task_grid_sources": task_grid_sources,
        "rgbd_secondary": (
            {
                "release_decision": rgbd_confirmation["release_decision"],
                "adaptive_split": (
                    "Eight-case adaptive screen followed by a separately frozen "
                    "22-assignment prospective confirmation cohort."
                ),
                "figure_names": rgbd_figure_names,
                "representatives": {
                    task: {
                        "seed": int(item["case"]["seed"]),
                        "progress_gain": item["progress_gain"],
                        "source_media_role": item["media_role"],
                        "source_report": item["case"]["path"],
                        "source_report_sha256": _sha256(
                            Path(item["case"]["path"])
                        ),
                    }
                    for task, item in rgbd_representatives.items()
                },
                "sampled_8x2_sources": rgbd_sampled_sources,
                "task_grid_sources": rgbd_task_grid_sources,
                "claim_boundary": rgbd_confirmation["claim_boundary"],
            }
            if rgbd_confirmation is not None
            else None
        ),
    }
    (review_root / "figure_contract.json").write_text(
        json.dumps(figure_contract, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "0.1.0",
        "experiment_id": aggregate["experiment_id"],
        "release_decision": aggregate["release_decision"],
        "engineering_complete": aggregate["engineering_complete"],
        "aggregate": str(aggregate_path),
        "aggregate_sha256": _sha256(aggregate_path),
        "protocol": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "formal_matrix": str(matrix_path),
        "formal_matrix_sha256": _sha256(matrix_path),
        "selection_rule": (
            "Per task: OC positive rescue, valid negative baseline, zero OC harm "
            "or negative false intervention; maximize Oracle progress gain and "
            "break ties by lowest seed."
        ),
        "flat_directory": True,
        "media_files": files,
        "rgbd_secondary_release_decision": (
            rgbd_confirmation["release_decision"]
            if rgbd_confirmation is not None
            else None
        ),
    }
    (review_root / "00_README.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.paper_figures_root:
        paper_root = args.paper_figures_root.expanduser().resolve()
        paper_root.mkdir(parents=True, exist_ok=True)
        for source in paper_figure_sources:
            shutil.copy2(source, paper_root / source.name)

    checksum_path = review_root / "99_SHA256SUMS.txt"
    review_files = sorted(
        path for path in review_root.iterdir() if path.is_file() and path != checksum_path
    )
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in review_files),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "review_root": str(review_root),
                "file_count": len(review_files) + 1,
                "representatives": {
                    task: int(case["seed"])
                    for task, case in representatives.items()
                },
                "strongest_8x2_task": strongest_task,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
