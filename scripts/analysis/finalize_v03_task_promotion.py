#!/usr/bin/env python3
"""Freeze the v0.3.1 task portfolio from preregistered feasibility screens."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _successful_assignment(
    assignments: list[dict[str, Any]], task: str, *, reserve: bool
) -> dict[str, Any]:
    candidates = [item for item in assignments if item.get("task") == task]
    for item in candidates:
        passed = bool(item.get("report", {}).get("ok")) if reserve else item.get("status") == "pass"
        if passed:
            report_path = (
                item["report"]["report_path"] if reserve else item["report_path"]
            )
            return {
                "seed": int(item["seed"]),
                "report_path": str(report_path),
            }
    raise ValueError(f"No successful feasibility assignment found for {task}")


def _registry_metadata(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for item in registry.get("tasks", []):
        metadata[str(item["task"])] = {
            "family": str(item["family"]),
            "instruction": str(item["instruction"]),
            "registry_order": int(item["reserve_order"]),
        }
    return metadata


def finalize_portfolio(
    *,
    primary: dict[str, Any],
    primary_config: dict[str, Any],
    reserve_screens: list[dict[str, Any]],
    reserve_registries: list[dict[str, Any]],
    heldout_tasks: list[str],
    final_task_count: int = 8,
) -> dict[str, Any]:
    if len(reserve_screens) != len(reserve_registries):
        raise ValueError("Reserve screens and registries must be paired")
    if final_task_count <= 0:
        raise ValueError("final_task_count must be positive")

    retained = [
        str(item["task"])
        for item in primary.get("tasks", [])
        if not bool(item.get("replacement_triggered"))
    ]
    replacement_count = final_task_count - len(retained)
    if replacement_count < 0:
        raise ValueError("Primary screen retained more tasks than the final portfolio allows")

    reserve_candidates: list[dict[str, Any]] = []
    for screen_index, (screen, registry) in enumerate(
        zip(reserve_screens, reserve_registries, strict=True), start=1
    ):
        if not bool(screen.get("selection_frozen_before_outcomes")):
            raise ValueError(f"Reserve screen {screen_index} was not frozen before outcomes")
        metadata = _registry_metadata(registry)
        for task in screen.get("prequalified_tasks", []):
            task = str(task)
            if task not in metadata:
                raise ValueError(f"Prequalified task {task} is absent from registry {screen_index}")
            reserve_candidates.append(
                {
                    "task": task,
                    "screen_index": screen_index,
                    **metadata[task],
                    **_successful_assignment(screen["assignments"], task, reserve=True),
                }
            )

    selected_replacements = reserve_candidates[:replacement_count]
    if len(selected_replacements) != replacement_count:
        raise ValueError(
            f"Need {replacement_count} replacements, found {len(selected_replacements)}"
        )

    families = primary_config["task_families"]
    instructions = primary_config["instructions"]
    final_tasks: list[dict[str, Any]] = []
    for primary_order, task in enumerate(retained, start=1):
        final_tasks.append(
            {
                "task": task,
                "family": str(families[task]),
                "instruction": str(instructions[task]),
                "promotion_source": "primary_screen_retained",
                "source_order": primary_order,
                **_successful_assignment(primary["assignments"], task, reserve=False),
            }
        )
    for item in selected_replacements:
        final_tasks.append(
            {
                "task": item["task"],
                "family": item["family"],
                "instruction": item["instruction"],
                "promotion_source": f"reserve_screen_v0.{item['screen_index']}",
                "source_order": item["registry_order"],
                "seed": item["seed"],
                "report_path": item["report_path"],
            }
        )

    final_names = [item["task"] for item in final_tasks]
    if len(final_names) != len(set(final_names)):
        raise ValueError("Final task portfolio contains duplicates")
    if len(heldout_tasks) != 2 or len(set(heldout_tasks)) != 2:
        raise ValueError("Exactly two distinct heldout tasks are required")
    unknown_heldout = sorted(set(heldout_tasks) - set(final_names))
    if unknown_heldout:
        raise ValueError(f"Heldout tasks are absent from final portfolio: {unknown_heldout}")
    for item in final_tasks:
        item["split"] = "verifier_heldout" if item["task"] in heldout_tasks else "development"

    selected_names = {item["task"] for item in selected_replacements}
    backups = [
        {
            "task": item["task"],
            "family": item["family"],
            "promotion_source": f"reserve_screen_v0.{item['screen_index']}",
            "source_order": item["registry_order"],
            "seed": item["seed"],
            "report_path": item["report_path"],
        }
        for item in reserve_candidates
        if item["task"] not in selected_names
    ]
    return {
        "schema_version": "0.1.0",
        "portfolio_id": "cowam-v03-final-task-promotion-20260723",
        "selection_frozen_before_method_outcomes": True,
        "selection_rule": (
            "retain primary tasks that passed preregistered expert feasibility; "
            "fill vacancies with prequalified reserve tasks in registry-file order"
        ),
        "forbidden_selection_signals": [
            "policy_success",
            "cowam_success",
            "oracle_opportunity",
            "desired_effect_size",
        ],
        "final_task_count": len(final_tasks),
        "development_task_count": sum(item["split"] == "development" for item in final_tasks),
        "heldout_task_count": sum(item["split"] == "verifier_heldout" for item in final_tasks),
        "tasks": final_tasks,
        "reserve_backups": backups,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# CoWAM v0.3.1 Final Task Promotion",
        "",
        f"- Final tasks: **{report['final_task_count']}**",
        "- Development / heldout: "
        f"**{report['development_task_count']} / {report['heldout_task_count']}**",
        "- Selection frozen before method outcomes: **yes**",
        "",
        "| Task | Family | Split | Source | Feasibility seed |",
        "|---|---|---|---|---:|",
    ]
    for item in report["tasks"]:
        lines.append(
            f"| `{item['task']}` | `{item['family']}` | `{item['split']}` | "
            f"`{item['promotion_source']}` | {item['seed']} |"
        )
    lines.extend(["", "## Reserve backups", ""])
    if report["reserve_backups"]:
        for item in report["reserve_backups"]:
            lines.append(
                f"- `{item['task']}` ({item['family']}), seed {item['seed']}"
            )
    else:
        lines.append("- None")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-screen", type=Path, required=True)
    parser.add_argument("--primary-config", type=Path, required=True)
    parser.add_argument("--reserve-screen", type=Path, action="append", required=True)
    parser.add_argument("--reserve-registry", type=Path, action="append", required=True)
    parser.add_argument("--heldout", nargs=2, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    source_paths = [
        args.primary_screen,
        args.primary_config,
        *args.reserve_screen,
        *args.reserve_registry,
    ]
    report = finalize_portfolio(
        primary=_load_json(args.primary_screen),
        primary_config=_load_json(args.primary_config),
        reserve_screens=[_load_json(path) for path in args.reserve_screen],
        reserve_registries=[_load_json(path) for path in args.reserve_registry],
        heldout_tasks=[str(task) for task in args.heldout],
    )
    report["sources"] = [
        {"path": str(path.resolve()), "sha256": _sha256(path)} for path in source_paths
    ]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_md.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
