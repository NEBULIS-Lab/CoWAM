#!/usr/bin/env python3
"""Freeze dual-source validation calibration before releasing task-heldout data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cowam.protocol import load_protocol, protocol_digest

FREEZE_SCHEMA_VERSION = "0.3.1"
PER_SOURCE_ABLATIONS = {
    "learned_future",
    "current_only",
    "action_only",
    "future_shuffled",
    "no_future",
    "action_shuffled",
    "no_action",
    "left_only",
    "right_only",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_reports(paths: list[Path], *, source: str) -> dict[int, dict[str, Any]]:
    reports = {}
    for configured in paths:
        path = configured.expanduser().resolve()
        report = json.loads(path.read_text(encoding="utf-8"))
        calibration = report.get("calibration", {})
        required = set(report.get("required_ablations", ()))
        checks = {
            "schema": report.get("schema_version") == "0.3.1",
            "source": report.get("source") == source,
            "split": report.get("split") == "validation",
            "split_protocol": report.get("split_protocol") == "primary",
            "fit_split": calibration.get("fit_split") == "validation",
            "heldout_not_used": calibration.get("heldout_used") is False,
            "ablations": required >= PER_SOURCE_ABLATIONS,
            "ok": report.get("ok") is True,
        }
        if not all(checks.values()):
            failed = sorted(name for name, value in checks.items() if not value)
            raise ValueError(f"Calibration report {path} failed: {failed}")
        seed = int(report["training_seed"])
        if seed in reports:
            raise ValueError(f"Duplicate {source} calibration seed: {seed}")
        checkpoint = Path(str(report["checkpoint"])).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing calibrated checkpoint: {checkpoint}")
        temperatures = calibration.get("temperatures", {})
        for variant in ("learned_future", "current_only"):
            values = np.asarray(temperatures.get(variant), dtype=np.float64)
            if values.shape != (8,) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(f"Invalid {source}/{variant} temperatures in {path}")
        reports[seed] = {
            "path": path,
            "payload": report,
            "checkpoint": checkpoint,
            "temperatures": temperatures,
        }
    return reports


def freeze_v031_calibration(
    *,
    protocol_path: Path,
    structured_reports: list[Path],
    xwam_reports: list[Path],
    output_path: Path,
) -> dict[str, Any]:
    """Validate and freeze the sole held-out release authority."""
    protocol_path = protocol_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite calibration freeze: {output_path}")
    protocol = load_protocol(protocol_path)
    expected_seeds = {int(value) for value in protocol["verifier"]["model_seeds"]}
    structured = _load_reports(structured_reports, source="structured")
    xwam = _load_reports(xwam_reports, source="xwam")
    if set(structured) != expected_seeds or set(xwam) != expected_seeds:
        raise ValueError(
            "Calibration reports must contain exactly the frozen three model seeds"
        )

    rows = []
    for seed in sorted(expected_seeds):
        structured_row = structured[seed]
        xwam_row = xwam[seed]
        if structured_row["checkpoint"] != xwam_row["checkpoint"]:
            raise ValueError(f"Sources disagree on checkpoint for seed {seed}")
        checkpoint_path = structured_row["checkpoint"]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checks = {
            "schema": checkpoint.get("schema_version") == "0.3.1",
            "seed": int(checkpoint.get("training_config", {}).get("seed", -1)) == seed,
            "heldout_not_used": checkpoint.get("data_contract", {}).get("heldout_used")
            is False,
        }
        if not all(checks.values()):
            failed = sorted(name for name, value in checks.items() if not value)
            raise ValueError(f"Checkpoint {checkpoint_path} failed: {failed}")
        rows.append(
            {
                "training_seed": seed,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "structured_report": str(structured_row["path"]),
                "structured_report_sha256": _sha256(structured_row["path"]),
                "xwam_report": str(xwam_row["path"]),
                "xwam_report_sha256": _sha256(xwam_row["path"]),
                "temperatures": {
                    "structured": structured_row["temperatures"],
                    "xwam": xwam_row["temperatures"],
                },
                "checks": checks,
            }
        )
    payload = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "freeze_id": "Learned-CoWAM-v031-validation-calibration-freeze",
        "status": "frozen",
        "protocol_config": str(protocol_path),
        "protocol_sha256": protocol_digest(protocol_path),
        "model_seeds": sorted(expected_seeds),
        "selector_thresholds": protocol["selector"],
        "selector_thresholds_sha256": hashlib.sha256(
            json.dumps(protocol["selector"], sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "rows": rows,
        "calibration_fit_split": "validation",
        "heldout_used_for_fit": False,
        "heldout_used_for_early_stopping": False,
        "heldout_used_for_calibration": False,
        "heldout_used_for_threshold_selection": False,
        "heldout_collection_unlocked": True,
        "offline_ablation_coverage_at_freeze": sorted(PER_SOURCE_ABLATIONS),
        "remaining_post_freeze_ablations": [
            "future_source",
            "one_model_vs_three_model_uncertainty",
            "static_geometry",
            "candidate_source",
        ],
        "ok": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--structured-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--xwam-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = freeze_v031_calibration(
        protocol_path=args.protocol_config,
        structured_reports=args.structured_reports,
        xwam_reports=args.xwam_reports,
        output_path=args.output,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
