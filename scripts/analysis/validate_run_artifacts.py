#!/usr/bin/env python3
"""Validate one CoWAM run or every run under a runpack root."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cowam.artifacts import validate_formal_run


def _run_directories(path: Path) -> tuple[Path, ...]:
    if (path / "meta.json").is_file():
        return (path,)
    return tuple(sorted(child for child in path.iterdir() if child.is_dir()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--require-payload", action="store_true")
    parser.add_argument("--require-media", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    path = args.path.expanduser().resolve()
    if not path.is_dir():
        parser.error(f"path is not a directory: {path}")
    validations = [
        validate_formal_run(
            run_dir,
            require_payload=args.require_payload,
            require_media=args.require_media,
        )
        for run_dir in _run_directories(path)
    ]
    report = {
        "schema_version": "1.0.0",
        "run_count": len(validations),
        "valid_count": sum(validation.ok for validation in validations),
        "invalid_count": sum(not validation.ok for validation in validations),
        "warning_count": sum(
            issue.severity == "warning"
            for validation in validations
            for issue in validation.issues
        ),
        "runs": [validation.to_dict() for validation in validations],
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["invalid_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
