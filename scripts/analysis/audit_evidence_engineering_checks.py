#!/usr/bin/env python3
"""Audit the final pytest, Ruff, compile, and shell checks for G5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cowam.evaluation.engineering_audit import parse_pytest_log, read_exit_code
from cowam.evaluation.evidence_freeze import artifact_record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-log", type=Path, required=True)
    parser.add_argument("--pytest-exit", type=Path, required=True)
    parser.add_argument("--ruff-log", type=Path, required=True)
    parser.add_argument("--ruff-exit", type=Path, required=True)
    parser.add_argument("--compile-log", type=Path, required=True)
    parser.add_argument("--compile-exit", type=Path, required=True)
    parser.add_argument("--shell-log", type=Path, required=True)
    parser.add_argument("--shell-exit", type=Path, required=True)
    parser.add_argument("--minimum-passed", type=int, default=350)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    if report_path.exists():
        raise FileExistsError("Refusing to overwrite engineering audit")
    paths = {
        "pytest_log": args.pytest_log.expanduser().resolve(),
        "pytest_exit": args.pytest_exit.expanduser().resolve(),
        "ruff_log": args.ruff_log.expanduser().resolve(),
        "ruff_exit": args.ruff_exit.expanduser().resolve(),
        "compile_log": args.compile_log.expanduser().resolve(),
        "compile_exit": args.compile_exit.expanduser().resolve(),
        "shell_log": args.shell_log.expanduser().resolve(),
        "shell_exit": args.shell_exit.expanduser().resolve(),
    }
    pytest_summary = parse_pytest_log(paths["pytest_log"])
    exit_codes = {
        name.removesuffix("_exit"): read_exit_code(path)
        for name, path in paths.items()
        if name.endswith("_exit")
    }
    ruff_text = paths["ruff_log"].read_text(encoding="utf-8")
    checks = {
        "pytest_exit_zero": exit_codes["pytest"] == 0,
        "pytest_minimum_passed": pytest_summary["passed"] >= args.minimum_passed,
        "pytest_zero_failed": pytest_summary["failed"] == 0,
        "pytest_no_failure_marker": not pytest_summary[
            "contains_failure_marker"
        ],
        "ruff_exit_zero": exit_codes["ruff"] == 0,
        "ruff_pass_marker": "All checks passed" in ruff_text,
        "compile_exit_zero": exit_codes["compile"] == 0,
        "shell_exit_zero": exit_codes["shell"] == 0,
    }
    payload = {
        "schema_version": "0.1.0",
        "audit_id": "Learned-CoWAM-evidence-consolidation-G5-engineering",
        "minimum_pytest_passed": args.minimum_passed,
        "pytest": pytest_summary,
        "exit_codes": exit_codes,
        "artifacts": {
            name: artifact_record(path) for name, path in paths.items()
        },
        "checks": checks,
        "ok": all(checks.values()),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
