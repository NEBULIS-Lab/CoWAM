#!/usr/bin/env python3
"""Re-run native-HD media QA without repeating the simulator rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cowam.media import validate_hd_media_manifest


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    report = _read_json(args.report)
    config = _read_json(args.config)
    quality = config["quality_gate"]
    for branch in report["branches"].values():
        manifest = branch["media_manifest"]
        manifest_path = Path(manifest["manifest_path"])
        qa = validate_hd_media_manifest(
            manifest,
            minimum_source_width=int(quality["minimum_source_width"]),
            minimum_source_height=int(quality["minimum_source_height"]),
            minimum_variance=float(quality["minimum_variance"]),
            minimum_edge_energy=float(quality["minimum_edge_energy"]),
        )
        qa_path = manifest_path.with_name(
            manifest_path.name.replace("__media_manifest.json", "__hd_media_qa.json")
        )
        qa_path.write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
        branch["hd_media_qa"] = qa
        branch["hd_media_qa_path"] = str(qa_path)
        branch["hd_media_qa_passed"] = bool(qa["passed"])
        branch["eligible_for_paper_selection"] = bool(
            qa["passed"] and branch.get("execution_error") is None
        )

    boundary_state_tolerance = float(
        report.get("boundary_state_tolerance", 1e-5)
    )
    report["boundary_state_tolerance"] = boundary_state_tolerance
    report["ok"] = bool(
        float(report["boundary_state_wrapped_max_abs"])
        <= boundary_state_tolerance
        and report["branches"]
        and all(
            branch["eligible_for_paper_selection"]
            for branch in report["branches"].values()
        )
    )
    report["media_revalidated"] = True
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(args.report),
                "branches": len(report["branches"]),
                "passed": sum(
                    branch["hd_media_qa_passed"]
                    for branch in report["branches"].values()
                ),
                "ok": report["ok"],
            },
            indent=2,
        )
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
