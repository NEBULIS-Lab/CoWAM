"""Validation and assignment helpers for frozen CoWAM experiment protocols."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROTOCOL_SCHEMA_VERSION = "0.3.0"
SPLIT_ROLES = ("screen", "smoke", "discovery", "evaluation")


class ProtocolError(ValueError):
    """Raised when a protocol cannot define an unambiguous experiment matrix."""


@dataclass(frozen=True, slots=True, order=True)
class Assignment:
    split_role: str
    task: str
    seed: int

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def protocol_digest(path: Path) -> str:
    return hashlib.sha256(path.expanduser().resolve().read_bytes()).hexdigest()


def _unique_strings(values: Any, *, name: str) -> tuple[str, ...]:
    if not isinstance(values, list) or not values:
        raise ProtocolError(f"{name} must be a non-empty list")
    parsed = tuple(str(value) for value in values)
    if len(parsed) != len(set(parsed)):
        raise ProtocolError(f"{name} contains duplicates")
    return parsed


def assignments(protocol: dict[str, Any], split_role: str) -> tuple[Assignment, ...]:
    if split_role not in SPLIT_ROLES:
        raise ProtocolError(f"Unknown split role: {split_role}")
    tasks = tuple(str(task) for task in protocol["tasks"])
    split = protocol["seed_protocol"][split_role]
    if split_role in {"screen", "smoke"}:
        return tuple(
            Assignment(split_role, task, int(seed))
            for task in tasks
            for seed in split["seeds_by_task"][task]
        )
    count = int(split["count_per_task"])
    return tuple(
        Assignment(split_role, task, seed)
        for task in tasks
        for seed in range(
            int(split["seed_start_by_task"][task]),
            int(split["seed_start_by_task"][task]) + count,
        )
    )


def proposer_for_branch(protocol: dict[str, Any], branch: str) -> str:
    owners = [
        proposer
        for proposer, branches in protocol["branch_blocks"].items()
        if branch in branches
    ]
    if len(owners) != 1:
        raise ProtocolError(f"Branch {branch!r} has {len(owners)} proposer owners")
    return str(owners[0])


def validate_assignment(
    protocol: dict[str, Any],
    *,
    split_role: str,
    task: str,
    seed: int,
) -> None:
    target = Assignment(split_role, task, int(seed))
    if target not in assignments(protocol, split_role):
        raise ProtocolError(
            f"Seed {seed} is not assigned to {split_role}/{task} by the protocol"
        )
    memberships = [
        role
        for role in SPLIT_ROLES
        if any(item.task == task and item.seed == seed for item in assignments(protocol, role))
    ]
    if memberships != [split_role]:
        raise ProtocolError(
            f"Seed assignment is not role-disjoint for {task}/{seed}: {memberships}"
        )


def validate_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    if protocol.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ProtocolError(
            f"Expected protocol schema {PROTOCOL_SCHEMA_VERSION}, "
            f"got {protocol.get('schema_version')!r}"
        )
    if not str(protocol.get("framework_id", "")).strip():
        raise ProtocolError("framework_id must not be empty")

    tasks = _unique_strings(protocol.get("tasks"), name="tasks")
    portfolio = protocol.get("task_portfolio", {})
    development = _unique_strings(portfolio.get("development"), name="development tasks")
    raw_heldout = portfolio.get("verifier_heldout")
    evidence_consolidation_without_transfer = bool(
        protocol.get("framework_status")
        == "evidence-consolidation-confirmatory-frozen"
        and portfolio.get("task_transfer_claim_allowed") is False
        and raw_heldout == []
    )
    heldout = (
        ()
        if evidence_consolidation_without_transfer
        else _unique_strings(raw_heldout, name="verifier-held-out tasks")
    )
    if set(development) & set(heldout):
        raise ProtocolError("Development and verifier-held-out tasks overlap")
    if set(development) | set(heldout) != set(tasks):
        raise ProtocolError("Development plus verifier-held-out tasks must equal tasks")

    families = protocol.get("task_families", {})
    instructions = protocol.get("instructions", {})
    if set(families) != set(tasks) or set(instructions) != set(tasks):
        raise ProtocolError("Every task needs exactly one family and instruction")
    if any(not str(instructions[task]).strip() for task in tasks):
        raise ProtocolError("Task instructions must not be empty")

    branches = _unique_strings(protocol.get("branches"), name="branches")
    branch_blocks = protocol.get("branch_blocks", {})
    block_branches = [
        str(branch)
        for proposer_branches in branch_blocks.values()
        for branch in proposer_branches
    ]
    if len(block_branches) != len(set(block_branches)):
        raise ProtocolError("A branch appears in more than one proposer block")
    if set(block_branches) != set(branches):
        raise ProtocolError("Flattened branch blocks must equal branches")
    for branch in branches:
        proposer_for_branch(protocol, branch)

    all_assignments = []
    for role in SPLIT_ROLES:
        role_assignments = assignments(protocol, role)
        if len(role_assignments) != len(set(role_assignments)):
            raise ProtocolError(f"Duplicate assignments within {role}")
        if {item.task for item in role_assignments} != set(tasks):
            raise ProtocolError(f"{role} does not cover every task")
        all_assignments.extend(role_assignments)
    task_seed_pairs = [(item.task, item.seed) for item in all_assignments]
    if len(task_seed_pairs) != len(set(task_seed_pairs)):
        raise ProtocolError("Task/seed pairs overlap across split roles")
    seeds = [item.seed for item in all_assignments]
    if len(seeds) != len(set(seeds)):
        raise ProtocolError("Seed IDs must be globally unique across tasks and roles")

    media = protocol.get("runtime", {}).get("media", {})
    camera_names = _unique_strings(media.get("camera_names"), name="media camera_names")
    required_cameras = {
        "head_camera",
        "front_camera",
        "left_camera",
        "right_camera",
    }
    if set(camera_names) != required_cameras:
        raise ProtocolError("Media contract requires head/front/left/right cameras")
    width = int(media.get("width", 0))
    height = int(media.get("height", 0))
    if (width, height) != (640, 480):
        raise ProtocolError("Media source resolution must be exactly 640x480")
    if (
        int(media.get("composite_width", 0)),
        int(media.get("composite_height", 0)),
    ) != (2 * width, 2 * height):
        raise ProtocolError("Composite resolution must be a 2x2 camera grid")

    statistics = protocol.get("statistics", {})
    for _, comparison in statistics.get("primary_comparisons", {}).items():
        if len(comparison) != 2 or any(branch not in branches for branch in comparison):
            raise ProtocolError("Primary comparisons must name two known branches")
        if proposer_for_branch(protocol, comparison[0]) != proposer_for_branch(
            protocol, comparison[1]
        ):
            raise ProtocolError("Primary comparisons must stay within proposer blocks")

    return protocol


def load_protocol(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    protocol = json.loads(resolved.read_text(encoding="utf-8"))
    return validate_protocol(protocol)
