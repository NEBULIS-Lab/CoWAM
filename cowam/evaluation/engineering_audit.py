"""Parsers for final engineering-check logs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_PYTEST_SUMMARY = re.compile(
    r"(?P<passed>\d+) passed"
    r"(?:, (?P<failed>\d+) failed)?"
    r"(?:, (?P<warnings>\d+) warnings?)?"
)


def read_exit_code(path: Path) -> int:
    value = path.read_text(encoding="utf-8").strip()
    if not value or not value.lstrip("-").isdigit():
        raise ValueError(f"Invalid exit-code file: {path}")
    return int(value)


def parse_pytest_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    matches = list(_PYTEST_SUMMARY.finditer(text))
    if not matches:
        raise ValueError(f"Pytest summary not found: {path}")
    match = matches[-1]
    return {
        "passed": int(match.group("passed")),
        "failed": int(match.group("failed") or 0),
        "warnings": int(match.group("warnings") or 0),
        "contains_failure_marker": bool(
            re.search(r"(?:^|\s)(?:FAILED|ERROR)(?:\s|$)", text)
        ),
    }
