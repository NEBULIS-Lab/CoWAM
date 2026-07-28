"""Deterministic authority, task, seed, and power records for evidence consolidation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from cowam.evaluation.paired_stats import (
    exact_mcnemar_power,
    minimum_pair_count_for_power,
)
from cowam.protocol import protocol_digest, validate_protocol

EVIDENCE_ID = "Learned-CoWAM-evidence-consolidation-v0.1"
SELECTED_FIXED_TASKS = ("handover_block", "pick_dual_bottles")
THIRD_TASK_CANDIDATES = ("place_can_basket", "put_bottles_dustbin")
CONFIRMATORY_SEEDS_PER_TASK = 10
SEED_LOWER_BOUND = 300_000
SEED_UPPER_BOUND = 900_000
SEED_PATTERN = re.compile(r"(?i)seed(?:s)?(?:[-_ /]|[^0-9]){0,24}([0-9]{1,9})")
PATH_SEED_PATTERN = re.compile(r"(?i)seed[-_]?([0-9]{1,9})")


def sha256_path(path: Path) -> str:
    """Return a streaming SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.expanduser().resolve().open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _relative_or_absolute(path: Path, root: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(root.expanduser().resolve()))
    except ValueError:
        return str(resolved)


def bind_artifact(path: Path, root: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": _relative_or_absolute(resolved, root),
        "sha256": sha256_path(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def write_frozen_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write immutable canonical JSON, allowing only byte-identical reruns."""
    resolved = path.expanduser().resolve()
    encoded = (json.dumps(payload, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
    if resolved.exists():
        if resolved.read_bytes() != encoded:
            raise FileExistsError(f"Refusing to overwrite changed frozen artifact: {resolved}")
        return
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_suffix(resolved.suffix + ".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(resolved)


def finalize_v032_negative(
    *,
    repository_root: Path,
    plan_path: Path,
    parity_path: Path,
    structured_audit_path: Path,
    xwam_audit_path: Path,
    xwam_attempt3_root: Path,
    matrix_manifest_path: Path,
    preflight_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Close v0.3.2 as an expert/environment feasibility failure before method evaluation."""
    root = repository_root.expanduser().resolve()
    parity = _load_json(parity_path)
    structured = _load_json(structured_audit_path)
    xwam = _load_json(xwam_audit_path)
    matrix = _load_json(matrix_manifest_path)
    array_rows = parity.get("array_parity", {})
    status_counts = matrix.get("status_counts", {})
    preflight_result_files = sorted(
        str(path.relative_to(preflight_root))
        for path in preflight_root.expanduser().resolve().rglob("*")
        if path.is_file()
        and (
            path.name in {"metrics.json", "aggregate.json", "finalization.json"}
            or path.name.endswith("_report.json")
        )
    )
    checks = {
        "a19_exact_runtime_authority": parity.get("ok") is True
        and parity.get("exact_output_parity") is True
        and parity.get("heldout_full_runtime_allowed") is True
        and len(array_rows) == 7
        and all(row.get("exact") is True for row in array_rows.values()),
        "structured_attempt_ceiling_reached": structured.get("maximum_attempts") == 3,
        "structured_zero_of_six_accepted": structured.get("assignment_count") == 6
        and structured.get("accepted_assignment_count") == 0,
        "structured_all_blocked_without_retry": len(structured.get("blocked_assignments", ())) == 6
        and not structured.get("retry_assignments"),
        "structured_scientific_evaluation_refused": structured.get("scientific_evaluation_allowed")
        is False,
        "xwam_attempt2_incomplete": xwam.get("assignment_count") == 6
        and xwam.get("accepted_assignment_count") == 1
        and xwam.get("scientific_evaluation_allowed") is False,
        "xwam_attempt3_not_started": not xwam_attempt3_root.expanduser().resolve().exists(),
        "broad_discovery_not_started": status_counts.get("discovery", {}).get("complete") == 0,
        "broad_evaluation_locked": status_counts.get("evaluation", {}).get("complete") == 0
        and status_counts.get("evaluation", {}).get("locked")
        == matrix.get("counts", {}).get("evaluation")
        == 400,
        "preflight_scientific_runs_absent": not preflight_result_files,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"v0.3.2 negative finalization failed checks: {failed}")
    payload = {
        "schema_version": "0.1.0",
        "finalization_id": f"{EVIDENCE_ID}-v032-negative-finalization",
        "authority": {
            "plan": bind_artifact(plan_path, root),
            "a19_exact_parity": bind_artifact(parity_path, root),
            "structured_attempt_3": bind_artifact(structured_audit_path, root),
            "xwam_attempt_2": bind_artifact(xwam_audit_path, root),
            "v032_matrix": bind_artifact(matrix_manifest_path, root),
        },
        "checks": checks,
        "preflight_result_files": preflight_result_files,
        "closure": {
            "stage_reached": "paired_task_ood_collection_feasibility",
            "method_evaluation_reached": False,
            "failure_class": "expert_environment_feasibility_before_method_evaluation",
            "task_ood_claim_allowed": False,
            "v032_preflight_allowed": False,
            "v032_broad_execution_allowed": False,
            "additional_v032_retry_allowed": False,
            "evidence_consolidation_is_separate_scope": True,
        },
        "ok": True,
    }
    write_frozen_json(output_path, payload)
    return payload


def _accepted_collection_count(root: Path, task: str, source: str) -> int:
    accepted: set[int] = set()
    for report_path in root.expanduser().resolve().glob(f"{task}__seed-*/metrics.json"):
        report = _load_json(report_path)
        observed_source = str(report.get("source", "structured"))
        if observed_source != source:
            continue
        if report.get("ok") is True and int(report.get("scanned_state_count", -1)) == 4:
            accepted.add(int(report["seed"]))
    return len(accepted)


def select_third_task(
    *,
    repository_root: Path,
    feasibility_audit_path: Path,
    reserve_screen_path: Path,
    structured_success_root: Path,
    xwam_success_root: Path,
) -> dict[str, Any]:
    """Apply the preregistered model-independent lexicographic task ranking."""
    root = repository_root.expanduser().resolve()
    feasibility = _load_json(feasibility_audit_path)
    reserve = _load_json(reserve_screen_path)
    feasibility_rows = {str(row["task"]): row for row in feasibility.get("tasks", ())}
    reserve_rows = {str(row["task"]): row for row in reserve.get("tasks", ())}
    rows = []
    for task in THIRD_TASK_CANDIDATES:
        feasibility_row = feasibility_rows[task]
        reserve_row = reserve_rows[task]
        structured_count = _accepted_collection_count(structured_success_root, task, "structured")
        xwam_count = _accepted_collection_count(xwam_success_root, task, "xwam")
        camera_qa = bool(reserve_row.get("successful_attempts_have_four_camera_media"))
        row = {
            "task": task,
            "complete_expert_execution_count": int(feasibility_row["feasible_success_count"]),
            "paired_source_collection_completeness": {
                "structured": structured_count,
                "xwam": xwam_count,
                "minimum": min(structured_count, xwam_count),
            },
            "camera_media_qa": camera_qa,
            "ranking_key": [
                -int(feasibility_row["feasible_success_count"]),
                -min(structured_count, xwam_count),
                -int(camera_qa),
                task,
            ],
        }
        rows.append(row)
    rows.sort(key=lambda row: tuple(row["ranking_key"]))
    selected = str(rows[0]["task"])
    payload = {
        "schema_version": "0.1.0",
        "selection_id": f"{EVIDENCE_ID}-third-task-selection",
        "selection_rule": [
            "descending_complete_expert_execution_count",
            "descending_minimum_paired_source_collection_completeness",
            "descending_camera_media_qa",
            "ascending_lexical_task_name",
        ],
        "prohibited_inputs": [
            "cowam_scores",
            "coordination_labels",
            "interventions",
            "method_task_outcomes",
        ],
        "inspected_collection_fields": [
            "task",
            "seed",
            "source",
            "ok",
            "scanned_state_count",
        ],
        "authority": {
            "feasibility_audit": bind_artifact(feasibility_audit_path, root),
            "reserve_screen": bind_artifact(reserve_screen_path, root),
            "structured_success_root": _relative_or_absolute(structured_success_root, root),
            "xwam_success_root": _relative_or_absolute(xwam_success_root, root),
        },
        "candidates": rows,
        "selected_task": selected,
        "selected_tasks": [*SELECTED_FIXED_TASKS, selected],
        "method_outcomes_used": False,
        "ok": selected == "place_can_basket",
    }
    if not payload["ok"]:
        raise ValueError(f"Mechanical third-task selection changed unexpectedly: {selected}")
    return payload


def _seed_values(payload: Any, *, key_hint: str = "") -> set[int]:
    seeds: set[int] = set()
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_text = str(key)
            if "seed" in key_text.lower():
                if isinstance(value, int) and not isinstance(value, bool):
                    seeds.add(value)
                elif isinstance(value, list):
                    seeds.update(
                        int(item)
                        for item in value
                        if isinstance(item, int) and not isinstance(item, bool)
                    )
                elif isinstance(value, Mapping):
                    seeds.update(
                        int(item)
                        for item in value.values()
                        if isinstance(item, int) and not isinstance(item, bool)
                    )
            seeds.update(_seed_values(value, key_hint=key_text))
        protocol = payload.get("seed_protocol")
        if isinstance(protocol, Mapping):
            for role in ("discovery", "evaluation"):
                split = protocol.get(role)
                if not isinstance(split, Mapping):
                    continue
                count = int(split.get("count_per_task", 0))
                starts = split.get("seed_start_by_task", {})
                if isinstance(starts, Mapping):
                    for start in starts.values():
                        if isinstance(start, int) and not isinstance(start, bool):
                            seeds.update(range(start, start + count))
    elif isinstance(payload, list):
        for value in payload:
            seeds.update(_seed_values(value, key_hint=key_hint))
    elif isinstance(payload, str):
        seeds.update(int(match) for match in PATH_SEED_PATTERN.findall(payload))
    elif isinstance(payload, int) and not isinstance(payload, bool) and "seed" in key_hint.lower():
        seeds.add(payload)
    return {seed for seed in seeds if 0 <= seed <= 999_999_999}


def collect_used_seeds(
    repository_root: Path,
    *,
    excluded_roots: Iterable[Path] = (),
) -> dict[str, Any]:
    """Scan prior configs, registries, reports, and run metadata for used seed IDs."""
    root = repository_root.expanduser().resolve()
    excluded = tuple(path.expanduser().resolve() for path in excluded_roots)
    globs = (
        "configs/**/*.json",
        "configs/**/*.yaml",
        "configs/**/*.yml",
        "project/**/*.json",
        "project/**/*.jsonl",
        "project/**/*.md",
        "runs/**/meta.json",
        "runs/**/metrics.json",
        "outputs/**/*.json",
        "outputs/**/*.jsonl",
    )
    paths = sorted(
        {
            path.resolve()
            for pattern in globs
            for path in root.glob(pattern)
            if path.is_file()
            and not any(
                path.resolve() == skipped or skipped in path.resolve().parents
                for skipped in excluded
            )
        }
    )
    seeds: set[int] = set()
    parsed_files = 0
    text_fallback_files = 0
    for path in paths:
        seeds.update(int(match) for match in PATH_SEED_PATTERN.findall(str(path)))
        try:
            if path.suffix == ".json":
                payloads = (json.loads(path.read_text(encoding="utf-8")),)
            elif path.suffix == ".jsonl":
                payloads = tuple(
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            else:
                raise ValueError
            for payload in payloads:
                seeds.update(_seed_values(payload))
            parsed_files += 1
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            text = path.read_text(encoding="utf-8", errors="ignore")
            seeds.update(int(match) for match in SEED_PATTERN.findall(text))
            seeds.update(int(match) for match in PATH_SEED_PATTERN.findall(text))
            text_fallback_files += 1
    ordered = sorted(seed for seed in seeds if 0 <= seed <= 999_999_999)
    return {
        "scan_roots": [
            "configs",
            "project",
            "runs/*/{meta.json,metrics.json}",
            "outputs",
        ],
        "excluded_roots": [_relative_or_absolute(path, root) for path in excluded],
        "file_count": len(paths),
        "parsed_file_count": parsed_files,
        "text_fallback_file_count": text_fallback_files,
        "used_seed_count": len(ordered),
        "used_seeds": ordered,
        "used_seeds_sha256": canonical_sha256(ordered),
    }


def _fresh_contiguous_block(
    authority_sha256: str,
    task: str,
    role: str,
    count: int,
    forbidden: set[int],
) -> list[int]:
    span = SEED_UPPER_BOUND - SEED_LOWER_BOUND - count
    start = SEED_LOWER_BOUND + (
        int(hashlib.sha256(f"{authority_sha256}:{task}:{role}".encode()).hexdigest(), 16) % span
    )
    for offset in range(span):
        candidate = SEED_LOWER_BOUND + ((start - SEED_LOWER_BOUND + offset) % span)
        block = list(range(candidate, candidate + count))
        if not forbidden.intersection(block):
            forbidden.update(block)
            return block
    raise RuntimeError(f"Could not find {count} fresh contiguous seeds for {task}/{role}")


def materialize_seed_protocol(
    *,
    authority: Mapping[str, Any],
    tasks: Iterable[str],
    used_seed_audit: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Resolve the digest/seed cycle with a frozen pre-protocol seed authority."""
    task_rows = tuple(str(task) for task in tasks)
    seed_authority = {
        "experiment_id": EVIDENCE_ID,
        "authority": authority,
        "tasks": task_rows,
        "confirmatory_seed_count_per_task": CONFIRMATORY_SEEDS_PER_TASK,
        "used_seeds_sha256": used_seed_audit["used_seeds_sha256"],
        "derivation": (
            "sha256(authority, task, role), then first non-overlapping contiguous block"
        ),
    }
    seed_authority_sha256 = canonical_sha256(seed_authority)
    forbidden = set(int(seed) for seed in used_seed_audit["used_seeds"])
    role_seeds: dict[str, dict[str, list[int]]] = {
        "screen": {},
        "smoke": {},
        "discovery": {},
        "evaluation": {},
    }
    for task in task_rows:
        for role, count in (
            ("screen", 1),
            ("smoke", 1),
            ("discovery", 1),
            ("evaluation", CONFIRMATORY_SEEDS_PER_TASK),
        ):
            role_seeds[role][task] = _fresh_contiguous_block(
                seed_authority_sha256,
                task,
                role,
                count,
                forbidden,
            )
    seed_protocol = {
        "screen": {"seeds_by_task": role_seeds["screen"]},
        "smoke": {"seeds_by_task": role_seeds["smoke"]},
        "discovery": {
            "count_per_task": 1,
            "seed_start_by_task": {
                task: values[0] for task, values in role_seeds["discovery"].items()
            },
        },
        "evaluation": {
            "count_per_task": CONFIRMATORY_SEEDS_PER_TASK,
            "seed_start_by_task": {
                task: values[0] for task, values in role_seeds["evaluation"].items()
            },
        },
    }
    return seed_protocol, seed_authority_sha256


def build_power_report() -> tuple[dict[str, Any], str]:
    """Freeze the EC-R3 extension target before controlled execution."""
    assumptions = {
        "rescue_probability": 0.60,
        "harm_probability": 0.05,
        "alpha": 0.05,
        "target_power": 0.80,
        "initial_opportunity_count": 10,
    }
    minimum_pairs, achieved = minimum_pair_count_for_power(
        rescue_probability=assumptions["rescue_probability"],
        harm_probability=assumptions["harm_probability"],
        alpha=assumptions["alpha"],
        target_power=assumptions["target_power"],
    )
    power_at_initial = exact_mcnemar_power(
        assumptions["initial_opportunity_count"],
        rescue_probability=assumptions["rescue_probability"],
        harm_probability=assumptions["harm_probability"],
        alpha=assumptions["alpha"],
    )
    mathematical_minimum_unanimous = next(
        count for count in range(1, 100) if (2.0 / (2.0**count)) < assumptions["alpha"]
    )
    report = {
        "schema_version": "0.1.0",
        "power_id": f"{EVIDENCE_ID}-ec-r3-prerun-power",
        "test": "exact_two_sided_mcnemar",
        "assumptions": assumptions,
        "mathematical_minimum_unanimous_pairs_for_p_lt_0_05": (mathematical_minimum_unanimous),
        "power_at_initial_10": power_at_initial,
        "predeclared_extension_target": minimum_pairs,
        "power_at_extension_target": achieved,
        "stopping_rule": (
            "Run 10 independent controlled opportunities; if G1/G2 authorize EC-R3, "
            "extend without interim effect-based stopping to exactly the target count."
        ),
        "observed_outcomes_used": False,
        "ok": minimum_pairs >= assumptions["initial_opportunity_count"],
    }
    markdown = "\n".join(
        [
            "# Evidence Consolidation EC-R3 Power Audit",
            "",
            "- Test: exact two-sided McNemar",
            "- Assumed rescue probability: 0.60",
            "- Assumed harm probability: 0.05",
            "- Alpha: 0.05",
            "- Target power: 0.80",
            f"- Power at 10 opportunities: {power_at_initial:.4f}",
            f"- Frozen extension target: {minimum_pairs} opportunities",
            f"- Power at target: {achieved:.4f}",
            f"- Unanimous mathematical minimum for p < 0.05: {mathematical_minimum_unanimous}",
            "",
            "The extension count is frozen before EC-R3 and is not changed from interim outcomes.",
            "",
        ]
    )
    return report, markdown


def build_evidence_protocol(
    *,
    repository_root: Path,
    base_protocol_path: Path,
    coordination_config_path: Path,
    plan_path: Path,
    negative_finalization_path: Path,
    task_selection_path: Path,
    used_seed_audit: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    root = repository_root.expanduser().resolve()
    base = _load_json(base_protocol_path)
    task_selection = _load_json(task_selection_path)
    tasks = tuple(task_selection["selected_tasks"])
    authority = {
        "plan_sha256": sha256_path(plan_path),
        "negative_finalization_sha256": sha256_path(negative_finalization_path),
        "task_selection_sha256": sha256_path(task_selection_path),
        "base_protocol_sha256": sha256_path(base_protocol_path),
        "coordination_config_sha256": sha256_path(coordination_config_path),
    }
    seed_protocol, seed_authority_sha256 = materialize_seed_protocol(
        authority=authority,
        tasks=tasks,
        used_seed_audit=used_seed_audit,
    )
    protocol = deepcopy(base)
    protocol.update(
        {
            "framework_id": EVIDENCE_ID,
            "framework_status": "evidence-consolidation-confirmatory-frozen",
            "authority": {
                "plan": _relative_or_absolute(plan_path, root),
                "plan_sha256": authority["plan_sha256"],
                "negative_finalization": _relative_or_absolute(negative_finalization_path, root),
                "negative_finalization_sha256": authority["negative_finalization_sha256"],
                "task_selection": _relative_or_absolute(task_selection_path, root),
                "task_selection_sha256": authority["task_selection_sha256"],
                "base_protocol": _relative_or_absolute(base_protocol_path, root),
                "base_protocol_sha256": authority["base_protocol_sha256"],
                "coordination_config": _relative_or_absolute(coordination_config_path, root),
                "coordination_config_sha256": authority["coordination_config_sha256"],
                "seed_derivation_authority_sha256": seed_authority_sha256,
                "used_seed_registry_sha256": used_seed_audit["used_seeds_sha256"],
            },
            "tasks": list(tasks),
            "task_portfolio": {
                "development": list(tasks),
                "verifier_heldout": [],
                "supported_seed_confirmation": list(tasks),
                "selection_frozen_before_method_outcomes": True,
                "task_transfer_claim_allowed": False,
                "seed_replacement_allowed": False,
                "infeasible_seeds_remain_in_denominator": True,
            },
            "task_families": {
                "handover_block": "handover",
                "pick_dual_bottles": "parallel_dual_object",
                "place_can_basket": "supported_receptacle",
            },
            "instructions": {
                "handover_block": (
                    "Use the left arm to pass the red block to the right arm and "
                    "place it on the blue pad."
                ),
                "pick_dual_bottles": base["instructions"]["pick_dual_bottles"],
                "place_can_basket": base["instructions"]["place_can_basket"],
            },
            "seed_protocol": seed_protocol,
        }
    )
    protocol["verifier"] = {
        **base["verifier"],
        "frozen_training_tasks": list(base["verifier"]["training_tasks"]),
        "confirmatory_tasks": list(tasks),
        "heldout_tasks": [],
        "task_transfer_claim_allowed": False,
        "training_tasks": list(base["verifier"]["training_tasks"]),
    }
    protocol["statistics"] = {
        "independent_unit": "task_seed_cluster",
        "primary_endpoint": "coordination_failure_auprc",
        "primary_comparisons": {
            "fastwam": ["current_only", "learned_future"],
            "xwam": ["xwam_current_action", "xwam_cowam"],
        },
        "strong_comparator": "future_consensus_v0.2",
        "cluster_bootstrap_samples": 10_000,
        "cluster_bootstrap_seed": 20260724,
        "multiplicity": "holm_two_source_primary_family",
        "family_alpha": 0.05,
        "confidence_level": 0.95,
        "report_effect_sizes_when_gate_fails": True,
    }
    protocol["power"] = {
        "ec_r3_power_report": "project/results/evidence_consolidation_power.json",
        "initial_controlled_opportunities": 10,
        "extension_target": 16,
        "target_power": 0.80,
    }
    protocol["scale_gate"] = {
        "ec_r3_and_ec_r4_sealed_until_g1_g2": True,
        "g1_positive_cowam_minus_current_each_source": True,
        "g1_holm_adjusted_pooled_evidence": True,
        "g2_correspondence_break_drop_each_claimed_source": True,
        "no_threshold_or_method_tuning": True,
    }
    validated = validate_protocol(protocol)
    evaluation_assignments = [
        {
            "task": task,
            "seed": seed,
            "dataset_split": "test",
            "scientific_role": "supported_task_fresh_seed_confirmation",
        }
        for task in tasks
        for seed in range(
            int(seed_protocol["evaluation"]["seed_start_by_task"][task]),
            int(seed_protocol["evaluation"]["seed_start_by_task"][task])
            + CONFIRMATORY_SEEDS_PER_TASK,
        )
    ]
    seed_audit = {
        "schema_version": "0.1.0",
        "seed_materialization_id": f"{EVIDENCE_ID}-fresh-seeds",
        "seed_derivation_authority_sha256": seed_authority_sha256,
        "used_seed_registry": used_seed_audit,
        "confirmatory_assignments": evaluation_assignments,
        "confirmatory_assignment_count": len(evaluation_assignments),
        "seed_replacement_allowed": False,
        "task_transfer_claim_allowed": False,
        "all_confirmatory_seeds_fresh": not set(
            row["seed"] for row in evaluation_assignments
        ).intersection(used_seed_audit["used_seeds"]),
        "ok": True,
    }
    seed_audit["ok"] = bool(seed_audit["all_confirmatory_seeds_fresh"])
    if not seed_audit["ok"]:
        raise ValueError("Generated confirmatory seeds overlap the prior seed registry")
    return validated, seed_audit, seed_authority_sha256


def build_collection_config(
    *,
    protocol_path: Path,
    base_collection_path: Path,
    task_selection_path: Path,
) -> dict[str, Any]:
    base = _load_json(base_collection_path)
    task_selection = _load_json(task_selection_path)
    protocol = _load_json(protocol_path)
    tasks = tuple(task_selection["selected_tasks"])
    starts = protocol["seed_protocol"]["evaluation"]["seed_start_by_task"]
    assignments = [
        {
            "task": task,
            "seed": seed,
            "dataset_split": "test",
            "scientific_role": "supported_task_fresh_seed_confirmation",
        }
        for task in tasks
        for seed in range(int(starts[task]), int(starts[task]) + CONFIRMATORY_SEEDS_PER_TASK)
    ]
    return {
        "schema_version": "0.1.0-evidence-consolidation",
        "collection_id": f"{EVIDENCE_ID}-dual-source-confirmatory",
        "protocol_config": str(protocol_path),
        "protocol_sha256_at_freeze": protocol_digest(protocol_path),
        "coordination_config": "configs/coordination/evidence_consolidation_v0.1.yaml",
        "planner": base["planner"],
        "candidate_pool": deepcopy(base["candidate_pool"]),
        "development_assignments": [],
        "heldout_assignments": assignments,
        "heldout_semantics": (
            "seed-heldout confirmation on supported tasks; not task-heldout transfer"
        ),
        "fit_contract": {
            "task_index_mode": "frozen_existing_mapping",
            "maximum_object_slots": 4,
            "heldout_used_for_fit": False,
            "heldout_used_for_early_stopping": False,
            "heldout_used_for_calibration": False,
            "heldout_used_for_threshold_selection": False,
        },
        "decision_indices_by_task": {
            "handover_block": [0, 3, 5, 8],
            "pick_dual_bottles": list(base["decision_indices_by_task"]["pick_dual_bottles"]),
            "place_can_basket": list(base["decision_indices_by_task"]["place_can_basket"]),
        },
        "decision_selection": {
            "rule": ("first and last plus half-up-rounded equally spaced interior indices"),
            "selected_count_per_task": 4,
            "handover_boundary_count_authority": 9,
            "handover_boundary_count_source": (
                "configs/experiments/learned_cowam_boundary_replay_v0.2.json"
            ),
            "candidate_or_label_outcomes_used": False,
        },
        "method_freeze": {
            "a13_checkpoints_retrained": False,
            "recalibration_allowed": False,
            "selector_tuning_allowed": False,
            "a21_future_consensus_definition_frozen": True,
        },
        "execution_contract": {
            "first_phase": "model_independent_expert_camera_feasibility_screen",
            "collection_only_for_screen_feasible_assignments": True,
            "infeasible_assignments_retained_in_master_denominator": True,
            "seed_replacement_allowed": False,
            "maximum_collection_attempts_per_source_assignment": 2,
        },
        "expected_confirmatory_assignment_count": len(assignments),
        "expected_state_count_per_complete_source": len(assignments) * 4,
    }


def aggregate_feasibility_screen(
    *,
    repository_root: Path,
    protocol_path: Path,
    master_collection_path: Path,
    run_root: Path,
    audit_output_path: Path,
    eligible_collection_output_path: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Classify all fixed seeds without replacement and freeze the eligible subset."""
    root = repository_root.expanduser().resolve()
    protocol = _load_json(protocol_path)
    master = _load_json(master_collection_path)
    expected = tuple(master["heldout_assignments"])
    protocol_sha256 = protocol_digest(protocol_path)
    requested = {
        str(task): tuple(int(index) for index in indices)
        for task, indices in master["decision_indices_by_task"].items()
    }
    rows: list[dict[str, Any]] = []
    eligible_assignments: list[dict[str, Any]] = []
    status_counts = {
        "eligible": 0,
        "expert_environment_infeasible": 0,
        "infrastructure_failure": 0,
        "incomplete": 0,
    }
    for assignment in expected:
        task = str(assignment["task"])
        seed = int(assignment["seed"])
        run_dir = run_root.expanduser().resolve() / f"{task}__seed-{seed}"
        report_path = run_dir / "metrics.json"
        exit_path = run_dir / "exit_code"
        report = _load_json(report_path) if report_path.is_file() else {}
        identity_checks = {
            "task": report.get("task") == task,
            "seed": int(report.get("seed", -1)) == seed,
            "protocol": report.get("protocol_sha256") == protocol_sha256,
            "split_role": report.get("split_role") == "evaluation",
            "model_independent": report.get("model_independent") is True,
            "official_expert": report.get("official_expert") is True,
        }
        checks = report.get("checks", {})
        nonexpert_checks = {
            name: checks.get(name) is True
            for name in (
                "tracked_fields_present",
                "initial_progress_available",
                "final_progress_available",
                "snapshot_state_restored",
                "snapshot_cameras_restored",
                "native_camera_shapes",
                "media_qa",
                "global_camera_workspace_coverage",
            )
        }
        boundary_count = int(report.get("expert_boundary_count", -1))
        boundaries_sufficient = bool(
            task in requested and requested[task] and boundary_count > max(requested[task])
        )
        complete = exit_path.is_file()
        eligible = bool(
            complete
            and report_path.is_file()
            and all(identity_checks.values())
            and all(nonexpert_checks.values())
            and report.get("ok") is True
            and checks.get("expert_success") is True
            and boundaries_sufficient
        )
        if eligible:
            status = "eligible"
            eligible_assignments.append(dict(assignment))
        elif not complete:
            status = "incomplete"
        elif (
            report_path.is_file()
            and all(identity_checks.values())
            and all(nonexpert_checks.values())
            and (checks.get("expert_success") is not True or not boundaries_sufficient)
        ):
            status = "expert_environment_infeasible"
        else:
            status = "infrastructure_failure"
        status_counts[status] += 1
        rows.append(
            {
                "task": task,
                "seed": seed,
                "status": status,
                "eligible": eligible,
                "report": (bind_artifact(report_path, root) if report_path.is_file() else None),
                "exit_code": (
                    int(exit_path.read_text(encoding="utf-8").strip())
                    if exit_path.is_file()
                    else None
                ),
                "identity_checks": identity_checks,
                "nonexpert_checks": nonexpert_checks,
                "expert_success": checks.get("expert_success"),
                "expert_error": report.get("expert_error"),
                "expert_boundary_count": boundary_count,
                "requested_decision_indices": list(requested.get(task, ())),
                "boundaries_sufficient": boundaries_sufficient,
            }
        )
    assignment_count = len(expected)
    completed_count = assignment_count - status_counts["incomplete"]
    complete = completed_count == assignment_count
    audit = {
        "schema_version": "0.1.0",
        "audit_id": f"{EVIDENCE_ID}-model-independent-feasibility-screen",
        "authority": {
            "protocol": bind_artifact(protocol_path, root),
            "master_collection": bind_artifact(master_collection_path, root),
        },
        "run_root": _relative_or_absolute(run_root, root),
        "selection_rule": (
            "fixed seeds; expert success, camera QA, snapshot QA, and all four "
            "registered boundaries; no method or label outcome"
        ),
        "expected_assignment_count": assignment_count,
        "completed_assignment_count": completed_count,
        "eligible_assignment_count": len(eligible_assignments),
        "status_counts": status_counts,
        "task_counts": {
            task: {
                status: sum(row["task"] == task and row["status"] == status for row in rows)
                for status in status_counts
            }
            for task in protocol["tasks"]
        },
        "seed_replacement_allowed": False,
        "method_or_label_outcomes_used": False,
        "infeasible_assignments_retained_in_denominator": True,
        "rows": rows,
        "complete": complete,
        "ok": complete
        and status_counts["infrastructure_failure"] == 0
        and len(eligible_assignments) > 0,
    }
    write_frozen_json(audit_output_path, audit)
    if not complete:
        return audit, None
    eligible_collection = deepcopy(master)
    eligible_collection.update(
        {
            "schema_version": "0.2.0-evidence-consolidation-eligible-subset",
            "collection_id": f"{EVIDENCE_ID}-dual-source-confirmatory-eligible",
            "master_collection_config": _relative_or_absolute(master_collection_path, root),
            "master_collection_config_sha256": sha256_path(master_collection_path),
            "feasibility_audit": _relative_or_absolute(audit_output_path, root),
            "feasibility_audit_sha256": sha256_path(audit_output_path),
            "heldout_assignments": eligible_assignments,
            "expected_confirmatory_assignment_count": len(eligible_assignments),
            "expected_state_count_per_complete_source": len(eligible_assignments) * 4,
            "master_denominator_assignment_count": assignment_count,
            "infeasible_assignment_count": (
                status_counts["expert_environment_infeasible"]
                + status_counts["infrastructure_failure"]
            ),
            "seed_replacement_allowed": False,
        }
    )
    write_frozen_json(eligible_collection_output_path, eligible_collection)
    return audit, eligible_collection


def validate_finite_report(report: Mapping[str, Any]) -> None:
    """Reject accidental NaN/Inf before a report is frozen."""

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Report contains a non-finite float")

    walk(report)
