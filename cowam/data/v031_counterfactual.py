"""Leakage-audited counterfactual data for the v0.3.1 eight-task portfolio."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..coordination.v031 import (
    V031OracleCoordinationLabeler,
    load_v031_coordination_specs,
)
from ..schemas import CoordinationLabels, FutureFrame, to_jsonable
from .counterfactual import (
    CAMERA_KEYS,
    LABEL_NAMES,
    _load_futures,
    _load_outcome_evidence,
    _matching_candidates_path,
    _sample_origin,
    _sha256_bytes,
    _write_json,
    _write_jsonl,
    _write_npz,
    discover_decision_bundles,
)
from .frozen_normalization import load_frozen_normalization

V031_DATASET_VERSION = "0.3.1-rc1"
V031_MAX_OBJECT_SLOTS = 4
V031_FUTURE_FEATURE_NAMES = (
    *(f"joint_state_{index}" for index in range(14)),
    *(f"left_tcp_{index}" for index in range(7)),
    *(f"right_tcp_{index}" for index in range(7)),
    "left_gripper_open",
    "right_gripper_open",
    *(
        f"object_{slot}_pose_{index}"
        for slot in range(V031_MAX_OBJECT_SLOTS)
        for index in range(7)
    ),
    *(f"object_{slot}_present" for slot in range(V031_MAX_OBJECT_SLOTS)),
    "progress",
    "progress_available",
    "inter_agent_distance",
)


@dataclass(frozen=True, slots=True)
class V031BuildResult:
    output_dir: Path
    group_count: int
    sample_count: int
    boundary_pair_count: int
    ivji_count: int
    duplicate_group_count: int
    split_counts: Mapping[str, int]


def _pose(payload: Mapping[str, Any]) -> tuple[float, ...]:
    return tuple(float(value) for value in payload["position"]) + tuple(
        float(value) for value in payload["quaternion_wxyz"]
    )


def encode_v031_future_frame(
    frame: FutureFrame,
    object_fields: Sequence[str],
) -> np.ndarray:
    """Encode one frame with four masked semantic object slots."""
    if len(frame.state) != 14:
        raise ValueError(f"Expected a 14-D future state, got {len(frame.state)}")
    if len(object_fields) > V031_MAX_OBJECT_SLOTS:
        raise ValueError(
            f"At most {V031_MAX_OBJECT_SLOTS} tracked objects are supported"
        )
    values = list(float(value) for value in frame.state)
    tcp_positions: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        tcp = tuple(float(value) for value in frame.agent_states[side]["tcp_pose"])
        if len(tcp) != 7:
            raise ValueError(f"Expected a 7-D {side} TCP pose, got {len(tcp)}")
        values.extend(tcp)
        tcp_positions[side] = np.asarray(tcp[:3], dtype=np.float64)
    values.extend(
        float(bool(frame.agent_states[side].get("gripper_open", False)))
        for side in ("left", "right")
    )
    for slot in range(V031_MAX_OBJECT_SLOTS):
        values.extend(
            _pose(frame.object_states[object_fields[slot]])
            if slot < len(object_fields)
            else (0.0,) * 7
        )
    values.extend(
        float(slot < len(object_fields)) for slot in range(V031_MAX_OBJECT_SLOTS)
    )
    values.extend(
        (
            float(frame.progress) if frame.progress is not None else 0.0,
            float(frame.progress is not None),
            float(np.linalg.norm(tcp_positions["left"] - tcp_positions["right"])),
        )
    )
    encoded = np.asarray(values, dtype=np.float32)
    if encoded.shape != (len(V031_FUTURE_FEATURE_NAMES),):
        raise AssertionError(f"v0.3.1 future feature contract mismatch: {encoded.shape}")
    if not np.isfinite(encoded).all():
        raise ValueError("Structured future contains non-finite values")
    return encoded


def _label_vector(label: CoordinationLabels) -> np.ndarray:
    return np.asarray(
        [float(bool(getattr(label, name))) for name in LABEL_NAMES],
        dtype=np.float32,
    )


def _normalization_stats(
    group_arrays: Sequence[Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    observations = np.stack(
        [group["observation_state"] for group in group_arrays], axis=0
    )
    actions = np.concatenate(
        [group["actions"][group["action_mask"].astype(bool)] for group in group_arrays],
        axis=0,
    )
    futures = np.concatenate(
        [group["future"][group["future_mask"].astype(bool)] for group in group_arrays],
        axis=0,
    )
    return {
        "observation_mean": observations.mean(axis=0).astype(np.float32),
        "observation_std": np.maximum(observations.std(axis=0), 1e-6).astype(
            np.float32
        ),
        "action_mean": actions.mean(axis=0).astype(np.float32),
        "action_std": np.maximum(actions.std(axis=0), 1e-6).astype(np.float32),
        "future_mean": futures.mean(axis=0).astype(np.float32),
        "future_std": np.maximum(futures.std(axis=0), 1e-6).astype(np.float32),
    }


def _assignment_map(config: Mapping[str, Any]) -> dict[tuple[str, int], str]:
    rows = tuple(config["development_assignments"]) + tuple(
        config["heldout_assignments"]
    )
    assignments: dict[tuple[str, int], str] = {}
    for row in rows:
        key = (str(row["task"]), int(row["seed"]))
        split = str(row["dataset_split"])
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid dataset split for {key}: {split!r}")
        if key in assignments:
            raise ValueError(f"Duplicate collection assignment: {key}")
        assignments[key] = split
    return assignments


def validate_v031_collection_coverage(
    *,
    runs_root: Path,
    collection_config: Path,
    include_heldout: bool = False,
) -> dict[str, Any]:
    """Require one accepted four-boundary report for every frozen assignment."""
    runs_root = runs_root.expanduser().resolve()
    collection_config = collection_config.expanduser().resolve()
    collection = json.loads(collection_config.read_text(encoding="utf-8"))
    assignment_splits = _assignment_map(collection)
    expected_assignments = {
        key: split
        for key, split in assignment_splits.items()
        if include_heldout or split != "test"
    }
    indices_by_task = collection.get("decision_indices_by_task")
    if not isinstance(indices_by_task, Mapping):
        raise ValueError("Collection config lacks task-specific decision indices")

    report_rows: list[dict[str, Any]] = []
    expected_indices: dict[tuple[str, int], tuple[int, ...]] = {}
    for (task, seed), split in sorted(expected_assignments.items()):
        indices = tuple(int(value) for value in indices_by_task.get(task, ()))
        if len(indices) != 4 or len(set(indices)) != 4 or tuple(sorted(indices)) != indices:
            raise ValueError(f"Expected four unique sorted boundaries for {task!r}")
        expected_indices[(task, seed)] = indices
        report_path = runs_root / f"{task}__seed-{seed}" / "metrics.json"
        if not report_path.is_file():
            raise ValueError(f"Missing collection report for {(task, seed)}: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        acceptance = report.get("data_acceptance", {})
        scans = tuple(report.get("scan_summaries", ()))
        observed_scan_indices = tuple(
            sorted(int(scan["decision_index"]) for scan in scans)
        )
        checks = {
            "report_ok": report.get("ok") is True,
            "assignment_matches": (report.get("task"), int(report.get("seed", -1)))
            == (task, seed),
            "collection_matches": report.get("collection_id")
            == collection["collection_id"],
            "protocol_matches": report.get("protocol_sha256")
            == collection["protocol_sha256_at_freeze"],
            "split_matches": report.get("dataset_split") == split,
            "requested_indices_match": tuple(report.get("requested_decision_indices", ()))
            == indices,
            "no_missing_indices": not report.get("missing_decision_indices"),
            "four_states_scanned": report.get("scanned_state_count") == 4,
            "scan_indices_match": observed_scan_indices == indices,
            "all_registered_boundaries_present": acceptance.get(
                "all_registered_boundaries_present"
            )
            is True,
            "all_scans_pass": acceptance.get("all_scans_pass") is True,
            "heldout_separation_enforced": acceptance.get(
                "heldout_separation_enforced"
            )
            is True,
            "scan_contracts_pass": len(scans) == 4
            and all(
                scan.get("ok") is True
                and scan.get("proposal_draw_count")
                == collection["candidate_pool"]["proposal_draw_count"]
                and scan.get("candidate_count")
                == collection["candidate_pool"]["candidate_count"]
                and scan.get("expanded_candidate_count")
                == collection["candidate_pool"]["candidate_count"] ** 2
                and float(scan.get("restore_state_max_abs", float("inf"))) == 0.0
                for scan in scans
            ),
            "heldout_access_matches": bool(report.get("heldout_unlocked"))
            == (split == "test"),
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise ValueError(
                f"Collection report for {(task, seed)} failed coverage checks: {failed}"
            )
        report_rows.append(
            {
                "task": task,
                "seed": seed,
                "split": split,
                "report": str(report_path),
                "decision_indices": list(indices),
                "checks": checks,
            }
        )

    bundles = discover_decision_bundles(
        runs_root,
        task_names=tuple(sorted({task for task, _ in expected_assignments})),
    )
    observed_indices: dict[tuple[str, int], list[int]] = defaultdict(list)
    for bundle in bundles:
        key = (bundle.task, bundle.seed)
        if key not in expected_assignments:
            continue
        state = json.loads(bundle.decision_state_path.read_text(encoding="utf-8"))
        observed_indices[key].append(int(state["decision_index"]))
    mismatches = {
        f"{task}:{seed}": {
            "expected": list(indices),
            "observed": sorted(observed_indices.get((task, seed), ())),
        }
        for (task, seed), indices in expected_indices.items()
        if tuple(sorted(observed_indices.get((task, seed), ()))) != indices
    }
    if mismatches:
        raise ValueError(f"Collection bundle coverage mismatch: {mismatches}")
    expected_state_count = 4 * len(expected_assignments)
    return {
        "ok": True,
        "assignment_count": len(expected_assignments),
        "state_count": expected_state_count,
        "expected_state_count": expected_state_count,
        "include_heldout": include_heldout,
        "reports": report_rows,
    }


def build_v031_counterfactual_dataset(
    *,
    runs_root: Path,
    coordination_config: Path,
    collection_config: Path,
    output_dir: Path,
    include_heldout: bool = False,
    normalization_source: Path | None = None,
) -> V031BuildResult:
    """Materialize task-agnostic grouped arrays under the frozen assignment map."""
    runs_root = runs_root.expanduser().resolve()
    coordination_config = coordination_config.expanduser().resolve()
    collection_config = collection_config.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    normalization_source = (
        normalization_source.expanduser().resolve()
        if normalization_source is not None
        else None
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite immutable dataset: {output_dir}")

    collection = json.loads(collection_config.read_text(encoding="utf-8"))
    assignment_splits = _assignment_map(collection)
    coverage_audit = validate_v031_collection_coverage(
        runs_root=runs_root,
        collection_config=collection_config,
        include_heldout=include_heldout,
    )
    specs = load_v031_coordination_specs(coordination_config)
    allowed_tasks = {
        task
        for task, split in assignment_splits
        if include_heldout or split != "test"
    }
    bundles = discover_decision_bundles(
        runs_root,
        task_names=tuple(sorted(allowed_tasks)),
    )
    bundles = tuple(
        bundle
        for bundle in bundles
        if (bundle.task, bundle.seed) in assignment_splits
        and (include_heldout or assignment_splits[(bundle.task, bundle.seed)] != "test")
    )
    if not bundles:
        raise ValueError(f"No registered v0.3.1 decision bundles found under {runs_root}")

    output_dir.mkdir(parents=True)
    groups_dir = output_dir / "groups"
    groups_dir.mkdir()
    seen_fingerprints: set[str] = set()
    duplicate_group_count = 0
    group_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    train_arrays: list[dict[str, np.ndarray]] = []
    observation_splits: dict[str, set[str]] = defaultdict(set)
    episode_splits: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()
    sample_count = 0
    ivji_count = 0

    for bundle in bundles:
        fingerprint = _sha256_bytes(
            bundle.observation_path.read_bytes(),
            bundle.candidates_path.read_bytes(),
            bundle.futures_path.read_bytes(),
        )
        if fingerprint in seen_fingerprints:
            duplicate_group_count += 1
            continue
        seen_fingerprints.add(fingerprint)
        group_id = f"v031-group-{fingerprint[:16]}"
        split = assignment_splits[(bundle.task, bundle.seed)]
        state = json.loads(bundle.decision_state_path.read_text(encoding="utf-8"))
        futures = _load_futures(bundle.futures_path)
        candidate_path = _matching_candidates_path(bundle.root, bundle.futures_path)
        if candidate_path is None:
            raise ValueError(f"No candidate array matches {bundle.futures_path}")
        with np.load(candidate_path, allow_pickle=False) as candidate_payload:
            actions_raw = np.asarray(candidate_payload["actions"], dtype=np.float32)
            candidate_ids = tuple(
                str(value) for value in candidate_payload["candidate_ids"]
            )
        if actions_raw.ndim != 3 or actions_raw.shape[2] != 14:
            raise ValueError(f"Invalid candidate action shape: {actions_raw.shape}")
        if tuple(future.candidate_id for future in futures) != candidate_ids:
            raise ValueError(f"Candidate/future alignment failure at {bundle.root}")

        spec = specs[bundle.task]
        labeler = V031OracleCoordinationLabeler(
            spec,
            initial_contacts=state["contacts"],
            initial_object_states=state["object_states"],
            initial_progress=state.get("progress"),
            initial_agent_states=state.get("agent_states", {}),
        )
        labels = tuple(labeler.label(future) for future in futures)
        max_horizon = max(
            actions_raw.shape[1],
            max(len(future.frames) for future in futures),
        )
        actions = np.zeros((len(futures), max_horizon, 14), dtype=np.float32)
        action_mask = np.zeros((len(futures), max_horizon), dtype=np.uint8)
        actions[:, : actions_raw.shape[1]] = actions_raw
        action_mask[:, : actions_raw.shape[1]] = 1
        future_array = np.zeros(
            (len(futures), max_horizon, len(V031_FUTURE_FEATURE_NAMES)),
            dtype=np.float32,
        )
        future_mask = np.zeros((len(futures), max_horizon), dtype=np.uint8)
        for candidate_index, future in enumerate(futures):
            for frame_index, frame in enumerate(future.frames):
                future_array[candidate_index, frame_index] = encode_v031_future_frame(
                    frame,
                    spec.tracked_object_fields,
                )
                future_mask[candidate_index, frame_index] = 1

        with np.load(bundle.observation_path, allow_pickle=False) as observation:
            images = np.stack(
                [np.asarray(observation[key], dtype=np.uint8) for key in CAMERA_KEYS]
            )
            observation_state = np.asarray(observation["state"], dtype=np.float32)
            instruction = str(observation["instruction"].item())
        if observation_state.shape != (14,):
            raise ValueError(f"Invalid observation state: {observation_state.shape}")
        label_array = np.stack([_label_vector(label) for label in labels])
        progress_delta = np.asarray(
            [label.progress_delta for label in labels], dtype=np.float32
        )
        group_array = {
            "images": images,
            "observation_state": observation_state,
            "actions": actions,
            "action_mask": action_mask,
            "future": future_array,
            "future_mask": future_mask,
            "labels": label_array,
            "progress_delta": progress_delta,
            "candidate_ids": np.asarray(candidate_ids),
        }
        _write_npz(groups_dir / f"{group_id}.npz", **group_array)

        observation_hash = _sha256_bytes(images.tobytes(), observation_state.tobytes())
        observation_splits[observation_hash].add(split)
        episode_splits[(bundle.task, bundle.seed, bundle.episode_id)].add(split)
        group_rows.append(
            {
                "group_id": group_id,
                "task": bundle.task,
                "seed": bundle.seed,
                "episode_id": bundle.episode_id,
                "decision_id": bundle.decision_id,
                "instruction": instruction,
                "candidate_count": len(candidate_ids),
                "horizon": max_horizon,
                "primary_split": split,
                "task_ood_split": "test" if split == "test" else split,
                "task_index": 0,
                "observation_hash": observation_hash,
                "content_hash": fingerprint,
                "source_dir": str(bundle.root),
                "array_path": f"groups/{group_id}.npz",
            }
        )
        if split == "train":
            train_arrays.append(group_array)

        valid_indices = [
            index for index, label in enumerate(labels) if label.coordination_valid
        ]
        for negative_index, label in enumerate(labels):
            if label.coordination_valid or not valid_indices:
                continue
            positive_index = min(
                valid_indices,
                key=lambda index: float(
                    np.mean(np.abs(actions[index] - actions[negative_index]))
                ),
            )
            boundary_rows.append(
                {
                    "pair_id": f"{group_id}:boundary-{negative_index}",
                    "group_id": group_id,
                    "positive_candidate_id": candidate_ids[positive_index],
                    "negative_candidate_id": candidate_ids[negative_index],
                    "positive_index": positive_index,
                    "negative_index": negative_index,
                    "action_mean_absolute_distance": float(
                        np.mean(np.abs(actions[positive_index] - actions[negative_index]))
                    ),
                    "split": split,
                }
            )

        manifest = (
            json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
            if bundle.manifest_path is not None
            else {}
        )
        outcomes = _load_outcome_evidence(bundle.outcomes_path)
        for candidate_index, (candidate_id, label) in enumerate(
            zip(candidate_ids, labels, strict=True)
        ):
            outcome = outcomes.get(candidate_id)
            individual = outcome.get("individual_validity", {}) if outcome else {}
            individual_left = individual.get("left")
            individual_right = individual.get("right")
            ivji = bool(
                individual_left is True
                and individual_right is True
                and not label.coordination_valid
            )
            origin = _sample_origin(candidate_id, manifest, outcome)
            sample_rows.append(
                {
                    "sample_id": f"{group_id}:candidate-{candidate_index}",
                    "group_id": group_id,
                    "candidate_index": candidate_index,
                    "candidate_id": candidate_id,
                    "task": bundle.task,
                    "seed": bundle.seed,
                    "primary_split": split,
                    "task_ood_split": "test" if split == "test" else split,
                    "task_index": 0,
                    "origin": origin,
                    "individual_valid_left": individual_left,
                    "individual_valid_right": individual_right,
                    "ivji": ivji,
                    "labels": to_jsonable(label),
                }
            )
            sample_count += 1
            split_counts[split] += 1
            task_counts[bundle.task] += 1
            origin_counts[origin] += 1
            ivji_count += int(ivji)
            failure_counts.update(failure.value for failure in label.failure_modes)

    if train_arrays and normalization_source is not None:
        raise ValueError(
            "normalization_source is only valid for datasets without training groups"
        )
    if not train_arrays and normalization_source is None:
        raise ValueError(
            "v0.3.1 dataset contains no registered training groups; "
            "provide frozen normalization_source"
        )
    cross_split_observations = {
        key: sorted(value)
        for key, value in observation_splits.items()
        if len(value) > 1
    }
    cross_split_episodes = {
        ":".join(map(str, key)): sorted(value)
        for key, value in episode_splits.items()
        if len(value) > 1
    }
    if cross_split_observations or cross_split_episodes:
        raise ValueError("v0.3.1 split leakage detected")

    _write_jsonl(output_dir / "groups.jsonl", group_rows)
    _write_jsonl(output_dir / "samples.jsonl", sample_rows)
    _write_jsonl(output_dir / "boundary_pairs.jsonl", boundary_rows)
    _write_json(
        output_dir / "splits.json",
        {
            "type": "registered_seed_and_task_disjoint",
            "task_index_mode": "shared_task_agnostic_index_zero",
            "assignments": [
                {"task": task, "seed": seed, "split": split}
                for (task, seed), split in sorted(assignment_splits.items())
                if include_heldout or split != "test"
            ],
            "heldout_included": include_heldout,
        },
    )
    _write_json(
        output_dir / "leakage_audit.json",
        {
            "ok": True,
            "duplicate_source_groups_removed": duplicate_group_count,
            "cross_split_observation_hashes": cross_split_observations,
            "cross_split_episode_groups": cross_split_episodes,
            "heldout_used_for_fit": False,
            "heldout_used_for_threshold_selection": False,
        },
    )
    if train_arrays:
        normalization = _normalization_stats(train_arrays)
        normalization_provenance = {
            "fit_split": "train",
            "source": "this_dataset",
            "source_sha256": "",
        }
    else:
        assert normalization_source is not None
        normalization, normalization_provenance = load_frozen_normalization(
            normalization_source,
            required_keys=(
                "observation_mean",
                "observation_std",
                "action_mean",
                "action_std",
                "future_mean",
                "future_std",
            ),
        )
    _write_npz(output_dir / "normalization.npz", **normalization)
    dataset_manifest = {
        "dataset_version": V031_DATASET_VERSION,
        "schema_version": "0.1.0",
        "labeler_version": next(iter(sample_rows))["labels"]["metadata"][
            "labeler_version"
        ],
        "runs_root": str(runs_root),
        "coordination_config": str(coordination_config),
        "coordination_config_sha256": hashlib.sha256(
            coordination_config.read_bytes()
        ).hexdigest(),
        "collection_config": str(collection_config),
        "collection_config_sha256": hashlib.sha256(
            collection_config.read_bytes()
        ).hexdigest(),
        "group_count": len(group_rows),
        "sample_count": sample_count,
        "boundary_pair_count": len(boundary_rows),
        "ivji_count": ivji_count,
        "duplicate_group_count": duplicate_group_count,
        "camera_keys": list(CAMERA_KEYS),
        "action_shape": ["candidate", "time", 14],
        "future_feature_names": list(V031_FUTURE_FEATURE_NAMES),
        "future_dim": len(V031_FUTURE_FEATURE_NAMES),
        "maximum_object_slots": V031_MAX_OBJECT_SLOTS,
        "task_count": 1,
        "task_index_mode": "shared_task_agnostic_index_zero",
        "label_names": list(LABEL_NAMES),
        "split_counts": dict(sorted(split_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "origin_counts": dict(sorted(origin_counts.items())),
        "failure_counts": dict(sorted(failure_counts.items())),
        "heldout_included": include_heldout,
        "collection_coverage_audit": coverage_audit,
        "leakage_audit": "leakage_audit.json",
        "normalization_stats": "normalization.npz",
        "normalization_provenance": normalization_provenance,
    }
    _write_json(output_dir / "manifest.json", dataset_manifest)
    return V031BuildResult(
        output_dir=output_dir,
        group_count=len(group_rows),
        sample_count=sample_count,
        boundary_pair_count=len(boundary_rows),
        ivji_count=ivji_count,
        duplicate_group_count=duplicate_group_count,
        split_counts=dict(split_counts),
    )
