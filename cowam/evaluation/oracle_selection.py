"""Deterministic selection from simulator-derived coordination labels."""

from __future__ import annotations

from collections.abc import Sequence

from ..schemas import CoordinationLabels


def select_oracle_candidate(labels: Sequence[CoordinationLabels]) -> str:
    if not labels:
        raise ValueError("Oracle selection requires at least one labeled candidate")
    seen: set[str] = set()
    ranked = []
    for index, label in enumerate(labels):
        if label.candidate_id in seen:
            raise ValueError(f"Duplicate candidate label: {label.candidate_id}")
        seen.add(label.candidate_id)
        key = (
            label.task_success,
            label.coordination_valid,
            label.recoverable,
            label.progress_made,
            label.progress_delta,
            -len(label.failure_modes),
            -index,
        )
        ranked.append((key, label.candidate_id))
    return max(ranked)[1]
