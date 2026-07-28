#!/usr/bin/env python3
"""Render the paper-ready E9 intervention-efficiency figure."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

METHOD_LABELS = {
    "xwam_future_consensus": "Future-Consensus",
    "xwam_oc_cowam": "OC-CoWAM",
    "xwam_current_action": "Current+Action",
    "xwam_static_collision": "Static collision",
    "xwam_cowam": "CoWAM",
}
COLORS = {
    "xwam_future_consensus": "#B23A48",
    "xwam_oc_cowam": "#147D64",
    "xwam_current_action": "#4C78A8",
    "xwam_static_collision": "#8A817C",
    "xwam_cowam": "#7A5195",
    "no_effect": "#A9B3BC",
    "harmful": "#B23A48",
    "beneficial": "#147D64",
}


def _save_figure(fig: Any, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(
        prefix.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def _trajectory_counts(runs_root: Path) -> list[dict[str, Any]]:
    rows = []
    for report_path in sorted(runs_root.glob("*__seed-*/phase_map.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        counts = {branch: 0 for branch in METHOD_LABELS}
        for replan in report["replans"]:
            for row in replan["rows"]:
                if row["branch"] in counts and row["intervention"]:
                    counts[row["branch"]] += 1
        rows.append(
            {
                "task": report["task"],
                "seed": int(report["seed"]),
                **counts,
            }
        )
    return rows


def render(
    aggregate: dict[str, Any],
    trajectory_rows: list[dict[str, Any]],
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
            "legend.fontsize": 6.3,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(3.35, 6.05), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=(1.0, 1.1, 1.45))
    ax_stage = fig.add_subplot(grid[0])
    ax_effect = fig.add_subplot(grid[1])
    ax_pair = fig.add_subplot(grid[2])

    stages = np.arange(4)
    width = 0.34
    for offset, branch in ((-width / 2, "xwam_future_consensus"), (width / 2, "xwam_oc_cowam")):
        rates = [
            float(
                aggregate["by_stage"][str(stage)][branch]["intervention"][
                    "rate"
                ]
            )
            for stage in stages
        ]
        ax_stage.bar(
            stages + offset,
            rates,
            width=width,
            color=COLORS[branch],
            label=METHOD_LABELS[branch],
            zorder=3,
        )
    ax_stage.set_ylim(0.0, 1.02)
    ax_stage.set_xticks(stages, [f"Stage {stage}" for stage in stages])
    ax_stage.set_ylabel("Intervention rate")
    ax_stage.grid(axis="y", color="#E5E7EB", linewidth=0.6, zorder=0)
    ax_stage.text(
        0.98,
        0.96,
        "Future-Consensus",
        transform=ax_stage.transAxes,
        ha="right",
        va="top",
        color=COLORS["xwam_future_consensus"],
        fontsize=6.3,
    )
    ax_stage.text(
        0.98,
        0.87,
        "OC-CoWAM = 0",
        transform=ax_stage.transAxes,
        ha="right",
        va="top",
        color=COLORS["xwam_oc_cowam"],
        fontsize=6.3,
    )
    ax_stage.set_title(
        "Selectivity persists across sequential task phases",
        loc="left",
        fontweight="bold",
    )

    effect_branches = (
        "xwam_future_consensus",
        "xwam_static_collision",
        "xwam_current_action",
        "xwam_cowam",
        "xwam_oc_cowam",
    )
    y = np.arange(len(effect_branches))
    cumulative = np.zeros(len(effect_branches), dtype=np.float64)
    for effect, key in (
        ("Beneficial", "beneficial_intervention"),
        ("No effect", "no_effect_intervention"),
        ("Harmful", "harmful_intervention"),
    ):
        values = np.asarray(
            [
                aggregate["branches"][branch][key]["count"]
                for branch in effect_branches
            ],
            dtype=np.float64,
        )
        ax_effect.barh(
            y,
            values,
            left=cumulative,
            color=COLORS[effect.lower().replace(" ", "_")],
            label=effect,
            height=0.62,
            zorder=3,
        )
        cumulative += values
    ax_effect.set_yticks(
        y, [METHOD_LABELS[branch] for branch in effect_branches]
    )
    ax_effect.invert_yaxis()
    ax_effect.set_xlabel("Interventions across 120 decisions")
    ax_effect.grid(axis="x", color="#E5E7EB", linewidth=0.6, zorder=0)
    ax_effect.legend(loc="lower right")
    ax_effect.set_title(
        "Almost every competing intervention has no benefit",
        loc="left",
        fontweight="bold",
    )
    ax_effect.text(
        0.99,
        0.58,
        "Future-Consensus:\n104 no effect, 1 harmful",
        transform=ax_effect.transAxes,
        ha="right",
        va="center",
        color="#4B5563",
        fontsize=6.2,
    )

    ordered = sorted(
        trajectory_rows,
        key=lambda row: (
            row["xwam_future_consensus"] - row["xwam_oc_cowam"],
            row["task"],
            row["seed"],
        ),
    )
    indices = np.arange(len(ordered))
    fc = np.asarray(
        [row["xwam_future_consensus"] for row in ordered], dtype=np.float64
    )
    oc = np.asarray(
        [row["xwam_oc_cowam"] for row in ordered], dtype=np.float64
    )
    for index, left, right in zip(indices, oc, fc, strict=True):
        ax_pair.plot(
            (left, right),
            (index, index),
            color="#CBD1D8",
            linewidth=0.7,
            zorder=1,
        )
    ax_pair.scatter(
        oc,
        indices,
        s=12,
        color=COLORS["xwam_oc_cowam"],
        label=METHOD_LABELS["xwam_oc_cowam"],
        zorder=3,
    )
    ax_pair.scatter(
        fc,
        indices,
        s=12,
        color=COLORS["xwam_future_consensus"],
        label=METHOD_LABELS["xwam_future_consensus"],
        zorder=3,
    )
    ax_pair.set_xlim(-0.15, 4.15)
    ax_pair.set_xticks(range(5))
    ax_pair.set_ylim(-1, len(ordered))
    ax_pair.set_yticks((0, 9, 19, 29), ("1", "10", "20", "30"))
    ax_pair.set_xlabel("Interventions per four-stage trajectory")
    ax_pair.set_ylabel("Trajectory (sorted)")
    ax_pair.grid(axis="x", color="#E5E7EB", linewidth=0.6, zorder=0)
    ax_pair.text(
        0.02,
        0.04,
        "OC-CoWAM",
        transform=ax_pair.transAxes,
        color=COLORS["xwam_oc_cowam"],
        fontsize=6.3,
        ha="left",
    )
    ax_pair.text(
        0.98,
        0.04,
        "Future-Consensus",
        transform=ax_pair.transAxes,
        color=COLORS["xwam_future_consensus"],
        fontsize=6.2,
        ha="right",
    )
    direction = aggregate["intervention_cluster_direction"]
    ax_pair.set_title(
        "Every trajectory favors fewer OC interventions\n"
        f"{direction['positive']}/30 pairs; exact sign test  "
        f"p={direction['exact_two_sided_p']:.2e}",
        loc="left",
        fontweight="bold",
    )

    for label, axis in zip(("a", "b", "c"), (ax_stage, ax_effect, ax_pair), strict=True):
        axis.text(
            -0.13,
            1.03,
            label,
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
        )
    _save_figure(fig, output_prefix)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    args = parser.parse_args()

    aggregate = json.loads(args.aggregate.read_text(encoding="utf-8"))
    trajectory_rows = _trajectory_counts(args.runs_root)
    if len(trajectory_rows) != 30:
        raise ValueError("The E9 figure requires all 30 trajectories")
    args.source_data.parent.mkdir(parents=True, exist_ok=True)
    with args.source_data.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("task", "seed", *METHOD_LABELS),
        )
        writer.writeheader()
        writer.writerows(trajectory_rows)
    contract = {
        "schema_version": "0.1.0",
        "core_conclusion": (
            "OC-CoWAM consistently avoids unsupported Future-Consensus "
            "reranking across four sequential phases and 30 trajectories."
        ),
        "evidence_chain": {
            "panel_a": "intervention rate by phase",
            "panel_b": "Oracle-audited intervention outcomes",
            "panel_c": "trajectory-level paired intervention counts",
        },
        "archetype": "quantitative grid",
        "backend": "python_matplotlib",
        "layout": "single_column",
        "dimensions_inches": [3.35, 6.05],
        "exports": ["svg", "pdf", "png", "tiff"],
        "claim_boundary": (
            "The figure supports intervention efficiency, not task-success "
            "improvement or rescue efficacy."
        ),
        "sample_size": {
            "trajectories": 30,
            "decisions": 120,
            "tasks": 6,
        },
    }
    args.contract.parent.mkdir(parents=True, exist_ok=True)
    args.contract.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    render(
        aggregate,
        trajectory_rows,
        output_prefix=args.output_prefix,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
