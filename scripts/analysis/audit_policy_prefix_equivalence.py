#!/usr/bin/env python3
"""Audit exact persisted prefixes between two policy-trajectory runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cowam.evaluation.prefix_audit import compare_policy_prefixes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run", type=Path)
    parser.add_argument("target_run", type=Path)
    parser.add_argument("--replan-count", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    report = compare_policy_prefixes(
        args.source_run,
        args.target_run,
        replan_count=args.replan_count,
    )
    destination = args.report.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
