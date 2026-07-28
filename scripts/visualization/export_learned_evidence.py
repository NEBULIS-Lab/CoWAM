#!/usr/bin/env python3
"""Export auditable SVG evidence summaries for Learned-CoWAM."""

from __future__ import annotations

import argparse
import csv
import html
import json
import statistics
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np

MODELS = ("learned_future", "current_only", "action_only", "future_shuffled")
COLORS = {
    "learned_future": "#0f766e",
    "current_only": "#2563eb",
    "action_only": "#b45309",
    "future_shuffled": "#dc2626",
}


def _signature(report: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (str(record["group_id"]), str(record["candidate_id"]))
        for record in report["prediction_records"]
    ]


def pool_predictions(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not reports:
        raise ValueError("At least one evaluation report is required")
    signature = _signature(reports[0])
    if any(_signature(report) != signature for report in reports[1:]):
        raise ValueError("Evaluation reports must contain the same ordered candidate set")
    pooled = []
    for index, (group_id, candidate_id) in enumerate(signature):
        reference = reports[0]["prediction_records"][index]
        target = float(reference["targets"]["coordination_failure"])
        if any(
            float(report["prediction_records"][index]["targets"]["coordination_failure"])
            != target
            for report in reports[1:]
        ):
            raise ValueError("Evaluation reports disagree on candidate targets")
        probabilities = {
            model: statistics.fmean(
                float(
                    report["prediction_records"][index]["probabilities"][model][
                        "coordination_failure"
                    ]
                )
                for report in reports
            )
            for model in MODELS
        }
        pooled.append(
            {
                "group_id": group_id,
                "candidate_id": candidate_id,
                "target": target,
                "probabilities": probabilities,
            }
        )
    return pooled


def reliability_bins(
    records: list[dict[str, Any]],
    model: str,
    *,
    bin_count: int = 5,
) -> list[dict[str, float | int]]:
    if bin_count <= 0:
        raise ValueError("bin_count must be positive")
    ordered = sorted(
        records,
        key=lambda record: float(record["probabilities"][model]),
    )
    bins = []
    for indices in np.array_split(np.arange(len(ordered)), min(bin_count, len(ordered))):
        rows = [ordered[int(index)] for index in indices]
        if not rows:
            continue
        bins.append(
            {
                "count": len(rows),
                "mean_predicted_risk": statistics.fmean(
                    float(row["probabilities"][model]) for row in rows
                ),
                "empirical_failure_rate": statistics.fmean(
                    float(row["target"]) for row in rows
                ),
            }
        )
    return bins


def _write_calibration_svg(
    path: Path,
    curves: dict[str, list[dict[str, float | int]]],
) -> None:
    width, height = 760, 650
    left, top, size = 95, 60, 500
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="30" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Held-out coordination-risk calibration</text>",
    ]
    for tick in range(6):
        value = tick / 5
        x = left + value * size
        y = top + (1 - value) * size
        elements.extend(
            (
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + size}" '
                'stroke="#e5e5e5"/>',
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + size}" y2="{y:.2f}" '
                'stroke="#e5e5e5"/>',
                f'<text x="{x:.2f}" y="{top + size + 24}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="11" fill="#404040">{value:.1f}</text>',
                f'<text x="{left - 14}" y="{y + 4:.2f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="11" fill="#404040">{value:.1f}</text>',
            )
        )
    elements.append(
        f'<line x1="{left}" y1="{top + size}" x2="{left + size}" y2="{top}" '
        'stroke="#737373" stroke-dasharray="6 5"/>'
    )
    legend_y = 90
    for model, rows in curves.items():
        color = COLORS[model]
        points = []
        for row in rows:
            x = left + float(row["mean_predicted_risk"]) * size
            y = top + (1 - float(row["empirical_failure_rate"])) * size
            points.append((x, y))
        point_string = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        elements.append(
            f'<polyline points="{point_string}" fill="none" stroke="{color}" '
            'stroke-width="3"/>'
        )
        for x, y in points:
            elements.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}"/>'
            )
        elements.extend(
            (
                f'<rect x="{left + size + 35}" y="{legend_y - 10}" width="20" '
                f'height="4" fill="{color}"/>',
                f'<text x="{left + size + 64}" y="{legend_y - 4}" '
                f'font-family="sans-serif" font-size="12" fill="#262626">'
                f'{xml_escape(model)}</text>',
            )
        )
        legend_y += 28
    elements.extend(
        (
            f'<text x="{left + size / 2}" y="{height - 35}" text-anchor="middle" '
            'font-family="sans-serif" font-size="14">Mean predicted risk</text>',
            f'<text x="24" y="{top + size / 2}" text-anchor="middle" '
            'font-family="sans-serif" font-size="14" '
            f'transform="rotate(-90 24 {top + size / 2})">Empirical failure rate</text>',
            '<text x="30" y="625" font-family="sans-serif" font-size="11" fill="#525252">'
            "Equal-frequency bins; probabilities averaged across training seeds per candidate."
            "</text>",
            "</svg>",
        )
    )
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _offline_metrics(reports: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    result = {}
    for model in MODELS:
        coordination = [
            report["candidate_metrics"][model]["events"]["coordination_failure"]
            for report in reports
        ]
        result[model] = {
            "auprc": statistics.fmean(float(row["auprc"]) for row in coordination),
            "brier": statistics.fmean(float(row["brier"]) for row in coordination),
        }
    return result


def _write_offline_comparison_svg(
    path: Path,
    metrics: dict[str, dict[str, float]],
) -> None:
    width, height = 1000, 520
    panel_width = 470
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Held-out future-necessity baselines</text>",
    ]
    for panel_index, (metric, title) in enumerate(
        (
            ("auprc", "Coordination AUPRC (higher is better)"),
            ("brier", "Brier score (lower is better)"),
        )
    ):
        panel_x = 25 + panel_index * panel_width
        elements.append(
            f'<text x="{panel_x}" y="70" font-family="sans-serif" font-size="13" '
            f'fill="#262626">{title}</text>'
        )
        for row_index, model in enumerate(MODELS):
            value = metrics[model][metric]
            y = 105 + row_index * 88
            bar_width = value * 300
            elements.extend(
                (
                    f'<text x="{panel_x}" y="{y + 15}" font-family="sans-serif" '
                    f'font-size="12" fill="#262626">{xml_escape(model)}</text>',
                    f'<rect x="{panel_x + 130}" y="{y}" width="300" height="22" '
                    'fill="#e5e5e5"/>',
                    f'<rect x="{panel_x + 130}" y="{y}" width="{bar_width:.2f}" '
                    f'height="22" fill="{COLORS[model]}"/>',
                    f'<text x="{panel_x + 438}" y="{y + 16}" text-anchor="end" '
                    f'font-family="monospace" font-size="11">{value:.4f}</text>',
                )
            )
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _write_closed_loop_svg(path: Path, report: dict[str, Any]) -> None:
    natural = report["natural"]
    controlled = report["controlled_structured_stress"]
    values = (
        ("Natural baseline success", natural["baseline_success"]["rate"], "#525252"),
        ("Natural Learned success", natural["learned_success"]["rate"], "#0f766e"),
        ("Controlled stress rescue", controlled["learned_rescue"]["rate"], "#2563eb"),
    )
    width, height = 820, 360
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Closed-loop outcome summary</text>",
    ]
    for index, (label, value, color) in enumerate(values):
        numeric = float(value or 0.0)
        y = 80 + index * 80
        elements.extend(
            (
                f'<text x="24" y="{y + 18}" font-family="sans-serif" font-size="13">'
                f'{xml_escape(label)}</text>',
                f'<rect x="250" y="{y}" width="480" height="28" fill="#e5e5e5"/>',
                f'<rect x="250" y="{y}" width="{numeric * 480:.2f}" height="28" '
                f'fill="{color}"/>',
                f'<text x="750" y="{y + 20}" font-family="monospace" font-size="12">'
                f'{numeric:.3f}</text>',
            )
        )
    elements.extend(
        (
            '<text x="24" y="330" font-family="sans-serif" font-size="11" fill="#525252">'
            "Controlled stress is shown separately and is not natural-gain evidence.</text>",
            "</svg>",
        )
    )
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _write_failure_taxonomy_svg(path: Path, report: dict[str, Any]) -> None:
    natural = report["natural"]
    values = (
        ("Oracle-audited rescues", natural["rescue_count"], "#0f766e"),
        ("Harms", natural["harm_count"], "#dc2626"),
        ("Selected invalid", natural["selected_invalid_count"], "#b45309"),
        ("Safe fallbacks", natural["fallback"]["successes"], "#2563eb"),
    )
    max_value = max(1, *(int(value) for _, value, _ in values))
    width, height = 820, 430
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="19" fill="#171717">'
        "Natural closed-loop selection outcomes</text>",
    ]
    for index, (label, value, color) in enumerate(values):
        numeric = int(value)
        y = 80 + index * 75
        elements.extend(
            (
                f'<text x="24" y="{y + 17}" font-family="sans-serif" font-size="13">'
                f'{xml_escape(label)}</text>',
                f'<rect x="210" y="{y}" width="500" height="26" fill="#e5e5e5"/>',
                f'<rect x="210" y="{y}" width="{numeric / max_value * 500:.2f}" '
                f'height="26" fill="{color}"/>',
                f'<text x="730" y="{y + 18}" font-family="monospace" font-size="12">'
                f'{numeric}</text>',
            )
        )
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def export_evidence(
    evaluation_reports: list[dict[str, Any]],
    output_dir: Path,
    *,
    closed_loop_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = pool_predictions(evaluation_reports)
    curves = {
        model: reliability_bins(records, model)
        for model in ("learned_future", "current_only")
    }
    calibration_path = output_dir / "calibration.svg"
    comparison_path = output_dir / "offline_baselines.svg"
    _write_calibration_svg(calibration_path, curves)
    metrics = _offline_metrics(evaluation_reports)
    _write_offline_comparison_svg(comparison_path, metrics)
    csv_path = output_dir / "calibration_data.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "model",
                "bin",
                "count",
                "mean_predicted_risk",
                "empirical_failure_rate",
            ),
        )
        writer.writeheader()
        for model, rows in curves.items():
            for index, row in enumerate(rows):
                writer.writerow({"model": model, "bin": index, **row})
    outputs = [calibration_path, comparison_path, csv_path]
    if closed_loop_report is not None:
        closed_path = output_dir / "closed_loop_outcomes.svg"
        taxonomy_path = output_dir / "failure_taxonomy.svg"
        _write_closed_loop_svg(closed_path, closed_loop_report)
        _write_failure_taxonomy_svg(taxonomy_path, closed_loop_report)
        outputs.extend((closed_path, taxonomy_path))
    cards = "".join(
        f'<figure><img src="{html.escape(path.name)}" alt="{html.escape(path.stem)}">'
        f'<figcaption>{html.escape(path.name)}</figcaption></figure>'
        for path in outputs
        if path.suffix == ".svg"
    )
    (output_dir / "index.html").write_text(
        "<!doctype html><meta charset=\"utf-8\"><title>Learned-CoWAM evidence</title>"
        "<style>body{font:14px system-ui;margin:24px;color:#171717}"
        "figure{margin:0 0 24px;border:1px solid #d4d4d4}"
        "img{display:block;width:100%;height:auto}figcaption{padding:8px}</style>"
        f"<h1>Learned-CoWAM evidence</h1>{cards}",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "1.0.0",
        "candidate_count": len(records),
        "training_seed_report_count": len(evaluation_reports),
        "probability_pooling": "mean_across_training_seeds_per_candidate",
        "reliability_binning": "equal_frequency",
        "calibration_curves": curves,
        "offline_metrics": metrics,
        "closed_loop_included": closed_loop_report is not None,
        "outputs": [str(path.relative_to(output_dir)) for path in outputs],
    }
    (output_dir / "evidence_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--closed-loop-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    evaluation_reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.evaluation_reports
    ]
    closed_loop_report = (
        json.loads(args.closed_loop_report.read_text(encoding="utf-8"))
        if args.closed_loop_report is not None
        else None
    )
    manifest = export_evidence(
        evaluation_reports,
        args.output_dir.expanduser().resolve(),
        closed_loop_report=closed_loop_report,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
