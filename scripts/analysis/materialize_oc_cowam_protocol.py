#!/usr/bin/env python3
"""Materialize and hash-freeze the native OC-CoWAM development protocol."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.protocol import validate_protocol  # noqa: E402


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify(path: Path, expected: str, *, label: str) -> None:
    if not path.is_file() or _sha256(path) != expected:
        raise ValueError(f"{label} is missing or its digest changed: {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authority", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()

    authority_path = args.authority.expanduser().resolve()
    authority = json.loads(authority_path.read_text(encoding="utf-8"))
    source_path = _resolve(authority["source_protocol"])
    parity_path = _resolve(authority["adoption_parity"])
    reference_path = _resolve(authority["development_reference_report"])
    rows_path = _resolve(authority["development_selection_rows"])
    for path, digest, label in (
        (source_path, authority["source_protocol_sha256"], "source protocol"),
        (parity_path, authority["adoption_parity_sha256"], "adoption parity"),
        (
            reference_path,
            authority["development_reference_report_sha256"],
            "development reference",
        ),
        (
            rows_path,
            authority["development_selection_rows_sha256"],
            "development rows",
        ),
    ):
        _verify(path, digest, label=label)
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    if parity.get("ok") is not True or parity.get("heldout_accessed") is not False:
        raise ValueError("Mainline adoption parity is not eligible")
    if authority.get("heldout_access_allowed") is not False:
        raise ValueError("OC-CoWAM protocol materialization must prohibit heldout access")

    protocol = copy.deepcopy(json.loads(source_path.read_text(encoding="utf-8")))
    method_branch = str(authority["method_branch"])
    if method_branch in protocol["branches"]:
        raise ValueError("OC-CoWAM branch already exists in the source protocol")
    oracle_index = protocol["branches"].index("xwam_oracle")
    protocol["branches"].insert(oracle_index, method_branch)
    xwam_oracle_index = protocol["branch_blocks"]["xwam"].index("xwam_oracle")
    protocol["branch_blocks"]["xwam"].insert(xwam_oracle_index, method_branch)
    protocol["framework_id"] = "Learned-CoWAM-v0.4-OC-v0.3"
    protocol["framework_status"] = "oc-cowam-development-protocol-frozen"
    protocol["opportunity_selector"] = authority["opportunity_selector"]
    protocol["execution"] = authority["execution"]
    protocol["proposers"]["xwam"]["runtime_endpoint"] = authority["xwam_endpoint"]
    for split in ("discovery", "evaluation"):
        protocol["seed_protocol"][split]["count_per_task"] = int(
            authority[split]["count_per_task"]
        )
        protocol["seed_protocol"][split]["seed_start_by_task"] = {
            task: int(seed)
            for task, seed in authority[split]["seed_start_by_task"].items()
        }
        protocol["runtime"]["max_branch_steps_by_split"][split] = int(
            authority[split]["max_branch_steps"]
        )
    protocol["statistics"]["primary_comparisons"].update(
        {
            "xwam_oc_vs_top1": ["xwam_top1", method_branch],
            "xwam_oc_vs_current_cowam": ["xwam_cowam", method_branch],
            "xwam_oc_vs_future_consensus": [
                "xwam_future_consensus",
                method_branch,
            ],
        }
    )
    protocol["method_adoption"] = {
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "adoption_parity": str(parity_path),
        "adoption_parity_sha256": _sha256(parity_path),
        "development_reference_report": str(reference_path),
        "development_reference_report_sha256": _sha256(reference_path),
        "development_selection_rows": str(rows_path),
        "development_selection_rows_sha256": _sha256(rows_path),
        "development_only": True,
        "heldout_accessed": False,
    }
    validate_protocol(protocol)

    output_path = args.output.expanduser().resolve()
    _write_json(output_path, protocol)
    freeze = {
        "schema_version": "0.1.0",
        "experiment_id": authority["experiment_id"],
        "authority": str(authority_path),
        "authority_sha256": _sha256(authority_path),
        "protocol": str(output_path),
        "protocol_sha256": _sha256(output_path),
        "source_protocol": str(source_path),
        "source_protocol_sha256": _sha256(source_path),
        "adoption_parity": str(parity_path),
        "adoption_parity_sha256": _sha256(parity_path),
        "method_branch": method_branch,
        "development_only": True,
        "heldout_accessed": False,
        "ok": True,
    }
    _write_json(args.freeze.expanduser().resolve(), freeze)
    print(json.dumps(freeze, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
