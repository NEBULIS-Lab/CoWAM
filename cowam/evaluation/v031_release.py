"""Verify the immutable v0.3.1 calibration authority before held-out access."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from cowam.protocol import load_protocol, protocol_digest

FREEZE_SCHEMA_VERSION = "0.3.1"
FREEZE_ID = "Learned-CoWAM-v031-validation-calibration-freeze"
HELDOUT_EXCLUSION_FIELDS = (
    "heldout_used_for_fit",
    "heldout_used_for_early_stopping",
    "heldout_used_for_calibration",
    "heldout_used_for_threshold_selection",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_v031_heldout_release(
    *, manifest_path: Path, protocol_path: Path, collection_path: Path
) -> dict[str, Any]:
    """Return an audit only when the frozen validation authority is intact."""
    manifest_path = manifest_path.expanduser().resolve()
    protocol_path = protocol_path.expanduser().resolve()
    collection_path = collection_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    collection = json.loads(collection_path.read_text(encoding="utf-8"))
    protocol = load_protocol(protocol_path)
    expected_protocol_sha256 = protocol_digest(protocol_path)

    _require(manifest.get("schema_version") == FREEZE_SCHEMA_VERSION, "bad schema")
    _require(manifest.get("freeze_id") == FREEZE_ID, "bad freeze id")
    _require(manifest.get("status") == "frozen", "calibration is not frozen")
    _require(manifest.get("ok") is True, "calibration freeze did not pass")
    _require(
        manifest.get("heldout_collection_unlocked") is True,
        "held-out collection is not unlocked",
    )
    _require(
        manifest.get("protocol_sha256") == expected_protocol_sha256,
        "freeze/protocol digest mismatch",
    )
    _require(
        collection.get("protocol_sha256_at_freeze") == expected_protocol_sha256,
        "collection/protocol digest mismatch",
    )
    _require(
        manifest.get("calibration_fit_split") == "validation",
        "calibration was not fit on validation",
    )
    for field in HELDOUT_EXCLUSION_FIELDS:
        _require(manifest.get(field) is False, f"freeze violates {field}")
        _require(
            collection.get("fit_contract", {}).get(field) is False,
            f"collection violates {field}",
        )

    expected_seeds = sorted(int(seed) for seed in protocol["verifier"]["model_seeds"])
    _require(manifest.get("model_seeds") == expected_seeds, "model seed mismatch")
    selector = protocol["selector"]
    selector_sha256 = hashlib.sha256(
        json.dumps(selector, sort_keys=True).encode("utf-8")
    ).hexdigest()
    _require(manifest.get("selector_thresholds") == selector, "selector mismatch")
    _require(
        manifest.get("selector_thresholds_sha256") == selector_sha256,
        "selector digest mismatch",
    )

    rows = manifest.get("rows")
    _require(isinstance(rows, list), "missing calibration rows")
    _require(len(rows) == len(expected_seeds), "calibration row count mismatch")
    observed_seeds: list[int] = []
    artifact_count = 0
    for row in rows:
        seed = int(row.get("training_seed", -1))
        observed_seeds.append(seed)
        checks = row.get("checks", {})
        _require(checks and all(checks.values()), f"seed {seed} checkpoint checks failed")
        temperatures = row.get("temperatures", {})
        for source in ("structured", "xwam"):
            source_temperatures = temperatures.get(source, {})
            for variant in ("learned_future", "current_only"):
                values = source_temperatures.get(variant)
                _require(
                    isinstance(values, list)
                    and len(values) == 8
                    and all(
                        isinstance(value, (int, float))
                        and math.isfinite(float(value))
                        and float(value) > 0.0
                        for value in values
                    ),
                    f"invalid {source}/{variant} temperatures for seed {seed}",
                )
        for path_field, hash_field in (
            ("checkpoint", "checkpoint_sha256"),
            ("structured_report", "structured_report_sha256"),
            ("xwam_report", "xwam_report_sha256"),
        ):
            artifact = Path(str(row.get(path_field, ""))).expanduser().resolve()
            _require(artifact.is_file(), f"missing {path_field} for seed {seed}")
            _require(
                _sha256(artifact) == row.get(hash_field),
                f"{path_field} digest mismatch for seed {seed}",
            )
            artifact_count += 1
    _require(sorted(observed_seeds) == expected_seeds, "calibration row seed mismatch")
    _require(len(set(observed_seeds)) == len(observed_seeds), "duplicate seed row")

    return {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "release_gate": "v031-heldout-calibration-freeze",
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "protocol_sha256": expected_protocol_sha256,
        "model_seeds": expected_seeds,
        "verified_artifact_count": artifact_count,
        "heldout_collection_unlocked": True,
        "ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--collection-config", type=Path, required=True)
    args = parser.parse_args()
    try:
        payload = verify_v031_heldout_release(
            manifest_path=args.manifest,
            protocol_path=args.protocol_config,
            collection_path=args.collection_config,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"HELDOUT_RELEASE_REJECTED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
