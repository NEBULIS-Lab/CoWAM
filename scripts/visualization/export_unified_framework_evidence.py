#!/usr/bin/env python3
"""Export dependency-light visual evidence for unified Learned-CoWAM runs."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

COLORS = {
    "fastwam_top1": "#525252",
    "current_only": "#2563eb",
    "learned_future": "#0f766e",
    "oracle": "#b45309",
    "harm": "#dc2626",
}


def _number(value: float | None) -> float:
    return 0.0 if value is None else float(value)


def _write_branch_svg(path: Path, report: dict[str, Any]) -> None:
    branches = report["branches"]
    width, height = 980, 440
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="36" font-family="sans-serif" font-size="20" fill="#171717">'
        "Unified branch outcomes</text>",
        '<text x="28" y="60" font-family="sans-serif" font-size="12" fill="#525252">'
        f'{xml_escape(report["split_role"])} split; success rate and selection audit counts</text>',
    ]
    max_count = max(
        1,
        *(
            int(branches[branch][metric]["count"])
            for branch in branches
            for metric in ("intervention", "rescue", "harm", "fallback")
        ),
    )
    metrics = ("intervention", "rescue", "harm", "fallback")
    for row, (branch, summary) in enumerate(branches.items()):
        y = 105 + row * 78
        color = COLORS.get(branch, "#525252")
        success = _number(summary["task_success"]["rate"])
        elements.extend(
            (
                f'<text x="28" y="{y + 19}" font-family="sans-serif" font-size="13" '
                f'fill="#171717">{xml_escape(branch)}</text>',
                f'<rect x="170" y="{y}" width="240" height="24" fill="#e5e5e5"/>',
                f'<rect x="170" y="{y}" width="{240 * success:.2f}" height="24" '
                f'fill="{color}"/>',
                f'<text x="420" y="{y + 18}" font-family="monospace" font-size="12" '
                f'fill="#171717">success {success:.3f}</text>',
            )
        )
        for column, metric in enumerate(metrics):
            count = int(summary[metric]["count"])
            x = 555 + column * 92
            bar_height = 34 * count / max_count
            metric_color = COLORS["harm"] if metric == "harm" else color
            elements.extend(
                (
                    f'<rect x="{x}" y="{y + 30 - bar_height:.2f}" width="42" '
                    f'height="{bar_height:.2f}" fill="{metric_color}"/>',
                    f'<text x="{x + 21}" y="{y + 48}" text-anchor="middle" '
                    f'font-family="monospace" font-size="11">{count}</text>',
                )
            )
    for column, metric in enumerate(metrics):
        x = 576 + column * 92
        elements.append(
            f'<text x="{x}" y="420" text-anchor="middle" font-family="sans-serif" '
            f'font-size="11" fill="#525252">{xml_escape(metric)}</text>'
        )
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _write_gate_svg(path: Path, report: dict[str, Any]) -> None:
    audit = report["deployment_opportunity_audit"]
    gate = report["scale_gate"]
    thresholds = gate["thresholds"]
    rows = (
        (
            "Event support",
            _number(audit["event_support"]["rate"]),
            float(thresholds["target_event_support_rate"]),
            "#2563eb",
            "minimum",
        ),
        (
            "Oracle opportunity",
            _number(audit["oracle_opportunity"]["rate"]),
            float(thresholds["minimum_oracle_opportunity_rate"]),
            "#0f766e",
            "minimum",
        ),
        (
            "Learned harm",
            _number(audit["harm"]["rate"]),
            float(thresholds["maximum_harm_rate"]),
            "#dc2626",
            "maximum",
        ),
    )
    width, height = 900, 380
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="36" font-family="sans-serif" font-size="20" fill="#171717">'
        "Natural opportunity Gate</text>",
        f'<text x="28" y="61" font-family="sans-serif" font-size="12" fill="#525252">'
        f'status: {xml_escape(gate["status"])}; learned_future replans only</text>',
    ]
    for index, (label, value, threshold, color, direction) in enumerate(rows):
        y = 105 + index * 82
        elements.extend(
            (
                f'<text x="28" y="{y + 19}" font-family="sans-serif" font-size="13">'
                f'{xml_escape(label)}</text>',
                f'<rect x="210" y="{y}" width="570" height="28" fill="#e5e5e5"/>',
                f'<rect x="210" y="{y}" width="{570 * min(value, 1.0):.2f}" '
                f'height="28" fill="{color}"/>',
                f'<line x1="{210 + 570 * min(threshold, 1.0):.2f}" y1="{y - 7}" '
                f'x2="{210 + 570 * min(threshold, 1.0):.2f}" y2="{y + 35}" '
                'stroke="#171717" stroke-width="2"/>',
                f'<text x="795" y="{y + 19}" font-family="monospace" font-size="12">'
                f'{value:.3f}</text>',
                f'<text x="210" y="{y + 48}" font-family="sans-serif" font-size="11" '
                f'fill="#525252">{direction} threshold {threshold:.3f}</text>',
            )
        )
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def _write_matrix_svg(path: Path, report: dict[str, Any]) -> None:
    matrix = report["matrix"]
    expected = int(matrix["expected_count"])
    observed = int(matrix["observed_count"])
    tasks = report["by_task"]
    width, height = 880, 180 + 54 * len(tasks)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="36" font-family="sans-serif" font-size="20" fill="#171717">'
        "Task and seed matrix coverage</text>",
        f'<text x="28" y="62" font-family="sans-serif" font-size="12" fill="#525252">'
        f'observed {observed} of {expected}; missing {len(matrix["missing"])}</text>',
    ]
    max_count = max(1, *(int(row["episode_count"]) for row in tasks.values()))
    for index, (task, row) in enumerate(tasks.items()):
        y = 100 + index * 54
        count = int(row["episode_count"])
        elements.extend(
            (
                f'<text x="28" y="{y + 18}" font-family="sans-serif" font-size="13">'
                f'{xml_escape(task)}</text>',
                f'<rect x="220" y="{y}" width="520" height="24" fill="#e5e5e5"/>',
                f'<rect x="220" y="{y}" width="{520 * count / max_count:.2f}" '
                'height="24" fill="#0f766e"/>',
                f'<text x="758" y="{y + 18}" font-family="monospace" font-size="12">'
                f'{count}</text>',
            )
        )
    status = "PASS" if report["framework_acceptance"]["passed"] else "INCOMPLETE"
    elements.append(
        f'<text x="28" y="{height - 24}" font-family="sans-serif" font-size="13" '
        f'fill="#171717">framework acceptance: {status}</text>'
    )
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def export_unified_evidence(
    report: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    branch_path = output_dir / "branch_outcomes.svg"
    gate_path = output_dir / "natural_opportunity_gate.svg"
    matrix_path = output_dir / "task_seed_matrix.svg"
    _write_branch_svg(branch_path, report)
    _write_gate_svg(gate_path, report)
    _write_matrix_svg(matrix_path, report)

    csv_path = output_dir / "branch_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("branch", "success_rate", "replans", "interventions", "rescues", "harms", "fallbacks")
        )
        for branch, summary in report["branches"].items():
            writer.writerow(
                (
                    branch,
                    summary["task_success"]["rate"],
                    summary["replan_count"],
                    summary["intervention"]["count"],
                    summary["rescue"]["count"],
                    summary["harm"]["count"],
                    summary["fallback"]["count"],
                )
            )

    figures = (branch_path, gate_path, matrix_path)
    cards = "".join(
        f'<figure><img src="{html.escape(path.name)}" alt="{html.escape(path.stem)}">'
        f'<figcaption>{html.escape(path.name)}</figcaption></figure>'
        for path in figures
    )
    index_path = output_dir / "index.html"
    index_path.write_text(
        '<!doctype html><meta charset="utf-8"><title>Unified Learned-CoWAM evidence</title>'
        "<style>body{font:14px system-ui;margin:24px;color:#171717;max-width:1040px}"
        "figure{margin:0 0 24px;border:1px solid #d4d4d4}"
        "img{display:block;width:100%;height:auto}figcaption{padding:8px}</style>"
        f"<h1>Unified Learned-CoWAM evidence</h1>{cards}",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "0.2.0",
        "framework_id": report["framework_id"],
        "split_role": report["split_role"],
        "framework_acceptance": report["framework_acceptance"]["passed"],
        "scale_gate_status": report["scale_gate"]["status"],
        "outputs": [
            path.name for path in (*figures, csv_path, index_path)
        ],
    }
    (output_dir / "visual_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    aggregate = json.loads(args.aggregate.read_text(encoding="utf-8"))
    manifest = export_unified_evidence(aggregate, args.output_dir.expanduser().resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
