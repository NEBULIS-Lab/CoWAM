#!/usr/bin/env python3
"""Apply the frozen A5 residual-weight selection rule."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SOURCES = ("structured", "xwam")


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _metrics(report: dict[str, Any]) -> dict[str, float | int]:
    calibrated = report["calibrated"]
    candidate = calibrated["candidate_metrics"]
    event = "coordination_failure"
    learned = float(candidate["learned_future"]["events"][event]["auprc"])
    return {
        "learned_auprc": learned,
        "current_auprc": float(candidate["current_only"]["events"][event]["auprc"]),
        "future_shuffle_drop": learned
        - float(candidate["future_shuffled"]["events"][event]["auprc"]),
        "no_future_drop": learned
        - float(candidate["no_future"]["events"][event]["auprc"]),
        "selector_harm_count": int(
            calibrated["selection_metrics"]["learned_future"]["harm_count"]
        ),
    }


def _report_path(model_root: Path, source: str) -> Path:
    return model_root / f"{source}_validation_calibration_smoke.json"


def select_a5_residual_weight(config_path: Path) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    config = _load(config_path)
    authority = Path(str(config["authority"])).expanduser().resolve()
    dataset_config = Path(str(config["dataset_config"])).expanduser().resolve()
    if _sha256(authority) != config["authority_sha256"]:
        raise ValueError("A5 authority plan digest drifted")
    if _sha256(dataset_config) != config["dataset_config_sha256"]:
        raise ValueError("A5 partial dataset config digest drifted")
    if config.get("registry_materialized_before_candidate_reports") is not True:
        raise ValueError("A5 candidate registry was not frozen before reports")
    if config.get("claim_eligible") is not False or config.get("heldout_accessed") is not False:
        raise ValueError("A5 sweep must remain claim-ineligible and heldout-free")

    candidates = config["candidates"]
    weights = [float(row["future_action_residual_weight"]) for row in candidates]
    if weights != [0.25, 0.5, 0.75]:
        raise ValueError("A5 grid must remain exactly [0.25, 0.5, 0.75]")
    tuning_seed = int(config["tuning_seed"])

    reference_values: list[dict[str, float | int]] = []
    reference_root = Path(str(config["a2_reference_model_root"]))
    for seed in config["a2_reference_seeds"]:
        for source in SOURCES:
            report = _load(_report_path(reference_root / f"seed-{int(seed)}", source))
            if int(report.get("training_seed", -1)) != int(seed):
                raise ValueError("A2 reference report seed mismatch")
            if report.get("source") != source or report.get("split") != "validation":
                raise ValueError("A2 reference report source/split mismatch")
            reference_values.append(_metrics(report))
    a2 = {
        "mean_future_shuffle_drop": sum(
            float(row["future_shuffle_drop"]) for row in reference_values
        )
        / len(reference_values),
        "mean_no_future_drop": sum(
            float(row["no_future_drop"]) for row in reference_values
        )
        / len(reference_values),
    }

    rows = []
    for candidate in candidates:
        source_metrics: dict[str, dict[str, float | int]] = {}
        report_paths: dict[str, str] = {}
        model_root = Path(str(candidate["model_root"])).expanduser().resolve()
        for source in SOURCES:
            path = _report_path(model_root, source)
            report = _load(path)
            if int(report.get("training_seed", -1)) != tuning_seed:
                raise ValueError(f"A5 {candidate['tag']} report seed mismatch")
            if report.get("source") != source or report.get("split") != "validation":
                raise ValueError(f"A5 {candidate['tag']} report source/split mismatch")
            source_metrics[source] = _metrics(report)
            report_paths[source] = str(path)
        source_gains = {
            source: float(metrics["learned_auprc"])
            - float(metrics["current_auprc"])
            for source, metrics in source_metrics.items()
        }
        mean_shuffle = sum(
            float(metrics["future_shuffle_drop"])
            for metrics in source_metrics.values()
        ) / len(SOURCES)
        mean_no_future = sum(
            float(metrics["no_future_drop"])
            for metrics in source_metrics.values()
        ) / len(SOURCES)
        checks = {
            "zero_selector_harm_each_source": all(
                int(metrics["selector_harm_count"]) == 0
                for metrics in source_metrics.values()
            ),
            "positive_auprc_gain_each_source": all(
                gain > 0.0 for gain in source_gains.values()
            ),
            "future_shuffle_drop_above_a2": mean_shuffle
            > a2["mean_future_shuffle_drop"],
            "no_future_drop_above_a2": mean_no_future
            > a2["mean_no_future_drop"],
        }
        rows.append(
            {
                "tag": candidate["tag"],
                "future_action_residual_weight": float(
                    candidate["future_action_residual_weight"]
                ),
                "reports": report_paths,
                "source_metrics": source_metrics,
                "source_auprc_gains": source_gains,
                "minimum_source_auprc_gain": min(source_gains.values()),
                "mean_future_shuffle_drop": mean_shuffle,
                "mean_no_future_drop": mean_no_future,
                "checks": checks,
                "eligible": all(checks.values()),
            }
        )
    eligible = [row for row in rows if row["eligible"]]
    selected = (
        sorted(
            eligible,
            key=lambda row: (
                -float(row["minimum_source_auprc_gain"]),
                -float(row["mean_future_shuffle_drop"]),
                float(row["future_action_residual_weight"]),
            ),
        )[0]
        if eligible
        else None
    )
    return {
        "schema_version": "0.1.0",
        "selection_id": "Learned-CoWAM-v0.3.1-A5-residual-selection-v0.1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "claim_eligible": False,
        "heldout_accessed": False,
        "a2_reference": a2,
        "candidates": rows,
        "selected": selected,
        "replication_allowed": selected is not None,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite A5 selection: {output}")
    payload = select_a5_residual_weight(args.config)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["replication_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
