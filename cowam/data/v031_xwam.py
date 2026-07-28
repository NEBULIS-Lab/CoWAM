"""Leakage-audited paired X-WAM data for the v0.3.1 task portfolio."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..proposers.xwam import XWAM_VIEW_ORDER, array_sha256
from ..schemas import CoordinationFailure, CoordinationLabels, to_jsonable
from .counterfactual import LABEL_NAMES, _sha256_bytes, _write_json, _write_jsonl, _write_npz
from .frozen_normalization import load_frozen_normalization

V031_XWAM_COLLECTION_MODE = "expert_first_deferred_candidate_rollout"
V031_XWAM_DATASET_VERSION = "0.3.1-xwam-rc2"
XWAM_CAMERA_KEYS = tuple(f"{name}_rgb" for name in XWAM_VIEW_ORDER)
XWAM_REQUIRED_ARRAYS = (
    "candidate_ids",
    "generation_seeds",
    "relative_actions",
    "absolute_ee_actions",
    "predicted_proprios",
    "rgb_futures",
    "depth_futures",
)


def requires_xwam_initial_snapshot_roundtrip(
    collection: Mapping[str, Any], *, task: str, seed: int
) -> bool:
    """Return whether A9 requires initialization normalization for an assignment."""
    amendment = collection.get("execution_reliability_amendment", {})
    assignments = amendment.get("required_initial_snapshot_roundtrip_assignments", ())
    return any(
        row.get("source") == "xwam"
        and row.get("task") == task
        and int(row.get("seed", -1)) == seed
        for row in assignments
    )


def xwam_execution_reliability_passes(
    report: Mapping[str, Any], collection: Mapping[str, Any], *, task: str, seed: int
) -> bool:
    """Validate the A9 report fields when the assignment is covered by the amendment."""
    if not requires_xwam_initial_snapshot_roundtrip(collection, task=task, seed=seed):
        return True
    amendment = collection["execution_reliability_amendment"]
    initialization = report.get("expert_initialization", {})
    return bool(
        initialization.get("required") is True
        and initialization.get("applied") is True
        and initialization.get("amendment_id") == amendment.get("amendment_id")
        and initialization.get("state_restored_within_tolerance") is True
        and initialization.get("rgb_cameras_restored_exactly") is True
        and initialization.get("passed") is True
        and report.get("data_acceptance", {}).get(
            "expert_initial_snapshot_roundtrip"
        )
        is True
    )


def requires_xwam_expert_phase_observation_sync(
    collection: Mapping[str, Any], *, task: str, seed: int
) -> bool:
    """Return whether A10 requires post-move observation synchronization."""
    amendment = collection.get("expert_phase_observation_amendment", {})
    assignments = amendment.get("required_post_move_observation_assignments", ())
    return any(
        row.get("source") == "xwam"
        and row.get("task") == task
        and int(row.get("seed", -1)) == seed
        for row in assignments
    )


def xwam_expert_phase_observation_sync_passes(
    report: Mapping[str, Any], collection: Mapping[str, Any], *, task: str, seed: int
) -> bool:
    """Validate A10 phase synchronization when required for an assignment."""
    if not requires_xwam_expert_phase_observation_sync(
        collection, task=task, seed=seed
    ):
        return True
    amendment = collection["expert_phase_observation_amendment"]
    synchronization = report.get("expert_phase_observation_sync", {})
    minimum_count = int(amendment["minimum_post_move_observation_count"])
    return bool(
        synchronization.get("required") is True
        and synchronization.get("applied") is True
        and synchronization.get("amendment_id") == amendment.get("amendment_id")
        and int(synchronization.get("observation_count", -1)) >= minimum_count
        and synchronization.get("passed") is True
        and report.get("data_acceptance", {}).get("expert_phase_observation_sync")
        is True
    )


@dataclass(frozen=True, slots=True)
class V031XWAMBuildResult:
    output_dir: Path
    group_count: int
    sample_count: int
    boundary_pair_count: int
    split_counts: Mapping[str, int]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assignment_map(collection: Mapping[str, Any]) -> dict[tuple[str, int], str]:
    rows = tuple(collection["development_assignments"]) + tuple(
        collection["heldout_assignments"]
    )
    assignments: dict[tuple[str, int], str] = {}
    for row in rows:
        key = (str(row["task"]), int(row["seed"]))
        split = str(row["dataset_split"])
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid X-WAM dataset split for {key}: {split!r}")
        if key in assignments:
            raise ValueError(f"Duplicate X-WAM assignment: {key}")
        assignments[key] = split
    return assignments


def _expected_assignments(
    collection: Mapping[str, Any], *, include_heldout: bool
) -> dict[tuple[str, int], str]:
    return {
        key: split
        for key, split in _assignment_map(collection).items()
        if include_heldout or split != "test"
    }


def _label_from_payload(payload: Mapping[str, Any]) -> CoordinationLabels:
    return CoordinationLabels(
        candidate_id=str(payload["candidate_id"]),
        coordination_valid=bool(payload["coordination_valid"]),
        task_success=bool(payload["task_success"]),
        failure_modes=tuple(
            CoordinationFailure(value) for value in payload.get("failure_modes", ())
        ),
        collision_free=bool(payload["collision_free"]),
        synchronized=bool(payload["synchronized"]),
        object_consistent=bool(payload["object_consistent"]),
        role_compatible=bool(payload["role_compatible"]),
        recoverable=bool(payload["recoverable"]),
        progress_made=bool(payload["progress_made"]),
        progress_delta=float(payload["progress_delta"]),
        terminal_failure=bool(payload.get("terminal_failure", False)),
        min_inter_agent_distance=(
            float(payload["min_inter_agent_distance"])
            if payload.get("min_inter_agent_distance") is not None
            else None
        ),
        event_timestamps={
            str(name): float(value)
            for name, value in payload.get("event_timestamps", {}).items()
        },
        metadata=dict(payload.get("metadata", {})),
        schema_version=str(payload.get("schema_version", "0.1.0")),
    )


def _label_vector(label: CoordinationLabels) -> np.ndarray:
    return np.asarray(
        [float(bool(getattr(label, name))) for name in LABEL_NAMES],
        dtype=np.float32,
    )


def _resolve_arrays_path(state_dir: Path, manifest: Mapping[str, Any]) -> Path:
    configured = Path(str(manifest["arrays_path"])).expanduser()
    candidates = (
        configured,
        state_dir / configured,
        state_dir / configured.name,
        state_dir / "xwam_paired_candidates.npz",
    )
    return next((path.resolve() for path in candidates if path.is_file()), configured.resolve())


def _load_pool_arrays(state_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any], Path]:
    manifest_path = state_dir / "xwam_paired_candidates_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing X-WAM pool manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "0.1.0":
        raise ValueError(f"Unsupported X-WAM pool schema at {manifest_path}")
    if manifest.get("early_stop") is not False or manifest.get("run_depth") is not True:
        raise ValueError(f"X-WAM generation contract failed at {state_dir}")
    arrays_path = _resolve_arrays_path(state_dir, manifest)
    if not arrays_path.is_file():
        raise FileNotFoundError(f"Missing X-WAM paired arrays: {arrays_path}")
    observed_digest = array_sha256(
        np.frombuffer(arrays_path.read_bytes(), dtype=np.uint8)
    )
    if observed_digest != manifest.get("arrays_sha256"):
        raise ValueError(f"X-WAM paired array digest drift at {state_dir}")
    with np.load(arrays_path, allow_pickle=False) as payload:
        missing = sorted(set(XWAM_REQUIRED_ARRAYS) - set(payload.files))
        if missing:
            raise ValueError(f"X-WAM pool is missing arrays at {state_dir}: {missing}")
        arrays = {name: np.asarray(payload[name]) for name in XWAM_REQUIRED_ARRAYS}

    candidate_ids = tuple(str(value) for value in arrays["candidate_ids"])
    generation_seeds = np.asarray(arrays["generation_seeds"], dtype=np.int64)
    relative_actions = np.asarray(arrays["relative_actions"], dtype=np.float32)
    absolute_actions = np.asarray(arrays["absolute_ee_actions"], dtype=np.float64)
    proprios = np.asarray(arrays["predicted_proprios"], dtype=np.float32)
    rgb = np.asarray(arrays["rgb_futures"], dtype=np.uint8)
    depth = np.asarray(arrays["depth_futures"], dtype=np.uint8)
    candidate_count = int(manifest.get("candidate_count", -1))
    checks = {
        "candidate_count": candidate_count > 0 and len(candidate_ids) == candidate_count,
        "unique_candidate_ids": len(candidate_ids) == len(set(candidate_ids)),
        "generation_seeds": generation_seeds.shape == (candidate_count,)
        and len(set(int(value) for value in generation_seeds)) == candidate_count,
        "relative_actions": relative_actions.ndim == 3
        and relative_actions.shape[0] == candidate_count
        and relative_actions.shape[-1] == 14,
        "absolute_actions": absolute_actions.ndim == 3
        and absolute_actions.shape[:2] == relative_actions.shape[:2]
        and absolute_actions.shape[-1] == 16,
        "predicted_proprios": proprios.ndim == 3
        and proprios.shape[0] == candidate_count
        and proprios.shape[:2] == rgb.shape[:2]
        and proprios.shape[-1] == 16,
        "rgb_futures": rgb.ndim == 6
        and rgb.shape[0] == candidate_count
        and rgb.shape[2] == len(XWAM_VIEW_ORDER)
        and rgb.shape[-1] == 3,
        "depth_futures": depth.shape == rgb.shape,
        "finite": np.isfinite(relative_actions).all()
        and np.isfinite(absolute_actions).all()
        and np.isfinite(proprios).all(),
    }
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"X-WAM pool shape/value contract failed at {state_dir}: {failed}")

    rows = tuple(manifest.get("samples", ()))
    if len(rows) != candidate_count:
        raise ValueError(f"X-WAM sample manifest count mismatch at {state_dir}")
    for index, row in enumerate(rows):
        expected = {
            "candidate_id": candidate_ids[index],
            "generation_seed": int(generation_seeds[index]),
            "relative_action_sha256": array_sha256(relative_actions[index]),
            "absolute_ee_sha256": array_sha256(absolute_actions[index]),
            "relative_actions_sha256": array_sha256(relative_actions[index]),
            "predicted_proprios_sha256": array_sha256(proprios[index]),
            "rgb_futures_sha256": array_sha256(rgb[index]),
            "depth_futures_sha256": array_sha256(depth[index]),
        }
        if any(row.get(name) != value for name, value in expected.items()):
            raise ValueError(
                f"X-WAM candidate pairing/hash drift at {state_dir} index {index}"
            )
    return {
        "candidate_ids": np.asarray(candidate_ids),
        "generation_seeds": generation_seeds,
        "relative_actions": relative_actions,
        "absolute_ee_actions": absolute_actions,
        "predicted_proprios": proprios,
        "rgb_futures": rgb,
        "depth_futures": depth,
    }, manifest, arrays_path


def _load_labels(state_dir: Path, candidate_ids: Sequence[str]) -> tuple[CoordinationLabels, ...]:
    path = state_dir / "labels.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = tuple(_label_from_payload(item) for item in payload)
    if tuple(label.candidate_id for label in labels) != tuple(candidate_ids):
        raise ValueError(f"X-WAM label/candidate identity drift at {state_dir}")
    return labels


def _validate_state(
    state_dir: Path,
    *,
    collection: Mapping[str, Any],
    task: str,
    seed: int,
    split: str,
    decision_index: int,
    candidate_count: int,
) -> dict[str, Any]:
    required = (
        "decision_state.json",
        "observation.npz",
        "candidate_manifest.json",
        "labels.json",
        "futures.json",
        "summary.json",
        "xwam_paired_candidates_manifest.json",
    )
    missing = [name for name in required if not (state_dir / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete X-WAM state {state_dir}: {missing}")
    state = json.loads((state_dir / "decision_state.json").read_text(encoding="utf-8"))
    summary = json.loads((state_dir / "summary.json").read_text(encoding="utf-8"))
    candidate_manifest = json.loads(
        (state_dir / "candidate_manifest.json").read_text(encoding="utf-8")
    )
    arrays, pool_manifest, arrays_path = _load_pool_arrays(state_dir)
    candidate_ids = tuple(str(value) for value in arrays["candidate_ids"])
    labels = _load_labels(state_dir, candidate_ids)
    futures = json.loads((state_dir / "futures.json").read_text(encoding="utf-8"))
    future_ids = tuple(str(item["candidate_id"]) for item in futures)
    checks = {
        "source": state.get("source") == "xwam" and summary.get("source") == "xwam",
        "collection": state.get("collection_id") == collection["collection_id"]
        and summary.get("collection_id") == collection["collection_id"],
        "protocol": state.get("protocol_sha256")
        == collection["protocol_sha256_at_freeze"],
        "split": state.get("dataset_split") == split
        and summary.get("dataset_split") == split,
        "assignment": summary.get("task") == task and int(summary.get("seed", -1)) == seed,
        "decision": int(state.get("decision_index", -1)) == decision_index
        and int(summary.get("decision_index", -1)) == decision_index,
        "summary_ok": summary.get("ok") is True,
        "restore_exact": float(summary.get("restore_state_max_abs", float("inf"))) == 0.0,
        "candidate_count": len(candidate_ids) == candidate_count
        and int(summary.get("candidate_count", -1)) == candidate_count
        and int(pool_manifest.get("candidate_count", -1)) == candidate_count,
        "candidate_order": tuple(summary.get("candidate_ids", ())) == candidate_ids
        and tuple(candidate_manifest.get("candidate_ids", ())) == candidate_ids
        and future_ids == candidate_ids
        and tuple(label.candidate_id for label in labels) == candidate_ids,
        "paired_seed_count": len(set(int(value) for value in arrays["generation_seeds"]))
        == candidate_count,
    }
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"X-WAM state contract failed at {state_dir}: {failed}")
    return {
        "state_dir": str(state_dir),
        "decision_index": decision_index,
        "candidate_ids": list(candidate_ids),
        "generation_seeds": [int(value) for value in arrays["generation_seeds"]],
        "arrays_path": str(arrays_path),
        "arrays_sha256": str(pool_manifest["arrays_sha256"]),
        "checks": checks,
    }


def validate_v031_xwam_collection_coverage(
    *,
    runs_root: Path,
    collection_config: Path,
    include_heldout: bool = False,
) -> dict[str, Any]:
    """Require an accepted, paired four-boundary X-WAM report per assignment."""
    runs_root = runs_root.expanduser().resolve()
    collection_config = collection_config.expanduser().resolve()
    collection = json.loads(collection_config.read_text(encoding="utf-8"))
    assignments = _expected_assignments(collection, include_heldout=include_heldout)
    indices_by_task = collection.get("decision_indices_by_task", {})
    candidate_count = 4
    reports = []
    for (task, seed), split in sorted(assignments.items()):
        indices = tuple(int(value) for value in indices_by_task.get(task, ()))
        if len(indices) != 4 or tuple(sorted(set(indices))) != indices:
            raise ValueError(f"Expected four sorted unique X-WAM boundaries for {task}")
        run_dir = runs_root / f"{task}__seed-{seed}"
        report_path = run_dir / "metrics.json"
        if not report_path.is_file():
            raise ValueError(f"Missing X-WAM collection report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        acceptance = report.get("data_acceptance", {})
        scans = tuple(report.get("scan_summaries", ()))
        scan_indices = tuple(sorted(int(scan["decision_index"]) for scan in scans))
        checks = {
            "report_ok": report.get("ok") is True,
            "source": report.get("source") == "xwam",
            "collection_mode": report.get("collection_mode")
            == V031_XWAM_COLLECTION_MODE,
            "execution_reliability": xwam_execution_reliability_passes(
                report, collection, task=task, seed=seed
            ),
            "expert_phase_observation_sync": (
                xwam_expert_phase_observation_sync_passes(
                    report, collection, task=task, seed=seed
                )
            ),
            "assignment": (report.get("task"), int(report.get("seed", -1)))
            == (task, seed),
            "split": report.get("dataset_split") == split,
            "collection": report.get("collection_id") == collection["collection_id"],
            "protocol": report.get("protocol_sha256")
            == collection["protocol_sha256_at_freeze"],
            "boundaries": tuple(report.get("requested_decision_indices", ())) == indices
            and not report.get("missing_decision_indices")
            and int(report.get("scanned_state_count", -1)) == 4
            and scan_indices == indices,
            "candidate_count": int(report.get("candidate_count", -1)) == candidate_count,
            "scans": len(scans) == 4
            and all(
                scan.get("ok") is True
                and int(scan.get("candidate_count", -1)) == candidate_count
                and float(scan.get("restore_state_max_abs", float("inf"))) == 0.0
                for scan in scans
            ),
            "acceptance": acceptance.get("all_registered_boundaries_present") is True
            and acceptance.get("all_scans_pass") is True
            and acceptance.get("expert_trajectory_succeeded") is True
            and acceptance.get("deferred_scans_completed_without_error") is True
            and acceptance.get("heldout_separation_enforced") is True
            and acceptance.get("paired_action_rgbd_proprio") is True,
            "heldout_access": bool(report.get("heldout_unlocked")) == (split == "test"),
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise ValueError(f"X-WAM report for {(task, seed)} failed: {failed}")
        states = [
            _validate_state(
                run_dir / "artifacts" / "states" / f"decision-{index:02d}",
                collection=collection,
                task=task,
                seed=seed,
                split=split,
                decision_index=index,
                candidate_count=candidate_count,
            )
            for index in indices
        ]
        reports.append(
            {
                "task": task,
                "seed": seed,
                "split": split,
                "report": str(report_path),
                "decision_indices": list(indices),
                "checks": checks,
                "states": states,
            }
        )
    return {
        "ok": True,
        "assignment_count": len(assignments),
        "state_count": 4 * len(assignments),
        "candidate_count_per_state": candidate_count,
        "include_heldout": include_heldout,
        "reports": reports,
    }


def _normalization_stats(groups: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    observations = np.stack([group["observation_state"] for group in groups])
    actions = np.concatenate([group["relative_actions"].reshape(-1, 14) for group in groups])
    proprios = np.concatenate(
        [group["predicted_proprios"].reshape(-1, 16) for group in groups]
    )

    def stats(name: str, values: np.ndarray) -> dict[str, np.ndarray]:
        return {
            f"{name}_mean": values.mean(axis=0).astype(np.float32),
            f"{name}_std": np.maximum(values.std(axis=0), 1e-6).astype(np.float32),
        }

    return {
        **stats("observation", observations),
        **stats("action", actions),
        **stats("proprio", proprios),
    }


def build_v031_xwam_dataset(
    *,
    runs_root: Path,
    collection_config: Path,
    output_dir: Path,
    include_heldout: bool = False,
    normalization_source: Path | None = None,
) -> V031XWAMBuildResult:
    """Build small numeric groups while retaining hashed links to raw RGB-D pools."""
    runs_root = runs_root.expanduser().resolve()
    collection_config = collection_config.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    normalization_source = (
        normalization_source.expanduser().resolve()
        if normalization_source is not None
        else None
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite immutable X-WAM dataset: {output_dir}")
    collection = json.loads(collection_config.read_text(encoding="utf-8"))
    assignments = _expected_assignments(collection, include_heldout=include_heldout)
    coverage = validate_v031_xwam_collection_coverage(
        runs_root=runs_root,
        collection_config=collection_config,
        include_heldout=include_heldout,
    )
    output_dir.mkdir(parents=True)
    groups_dir = output_dir / "groups"
    groups_dir.mkdir()

    group_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    train_groups: list[dict[str, np.ndarray]] = []
    split_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()
    observation_splits: dict[str, set[str]] = defaultdict(set)
    episode_splits: dict[tuple[str, int, str], set[str]] = defaultdict(set)

    for report in coverage["reports"]:
        task = str(report["task"])
        seed = int(report["seed"])
        split = assignments[(task, seed)]
        for state_meta in report["states"]:
            state_dir = Path(state_meta["state_dir"])
            observation_path = state_dir / "observation.npz"
            labels_path = state_dir / "labels.json"
            futures_path = state_dir / "futures.json"
            summary_path = state_dir / "summary.json"
            arrays, pool_manifest, arrays_path = _load_pool_arrays(state_dir)
            candidate_ids = tuple(str(value) for value in arrays["candidate_ids"])
            labels = _load_labels(state_dir, candidate_ids)
            fingerprint = _sha256_bytes(
                observation_path.read_bytes(),
                arrays_path.read_bytes(),
                labels_path.read_bytes(),
                futures_path.read_bytes(),
                summary_path.read_bytes(),
            )
            group_id = f"v031-xwam-group-{fingerprint[:16]}"
            state = json.loads(
                (state_dir / "decision_state.json").read_text(encoding="utf-8")
            )
            with np.load(observation_path, allow_pickle=False) as observation:
                missing_cameras = [key for key in XWAM_CAMERA_KEYS if key not in observation]
                if missing_cameras:
                    raise ValueError(
                        f"X-WAM observation at {state_dir} lacks cameras: {missing_cameras}"
                    )
                images = np.stack(
                    [np.asarray(observation[key], dtype=np.uint8) for key in XWAM_CAMERA_KEYS]
                )
                observation_state = np.asarray(observation["state"], dtype=np.float32)
                instruction = str(observation["instruction"].item())
            if observation_state.shape != (14,):
                raise ValueError(
                    f"Invalid X-WAM current qpos at {state_dir}: "
                    f"{observation_state.shape}"
                )
            relative_actions = np.asarray(arrays["relative_actions"], dtype=np.float32)
            absolute_actions = np.asarray(arrays["absolute_ee_actions"], dtype=np.float64)
            predicted_proprios = np.asarray(arrays["predicted_proprios"], dtype=np.float32)
            action_mask = np.ones(relative_actions.shape[:2], dtype=np.uint8)
            future_mask = np.ones(predicted_proprios.shape[:2], dtype=np.uint8)
            label_array = np.stack([_label_vector(label) for label in labels])
            progress_delta = np.asarray(
                [label.progress_delta for label in labels], dtype=np.float32
            )
            group_array = {
                "images": images,
                "observation_state": observation_state,
                "relative_actions": relative_actions,
                "absolute_ee_actions": absolute_actions,
                "action_mask": action_mask,
                "predicted_proprios": predicted_proprios,
                "future_mask": future_mask,
                "labels": label_array,
                "progress_delta": progress_delta,
                "candidate_ids": np.asarray(candidate_ids),
                "generation_seeds": np.asarray(arrays["generation_seeds"], dtype=np.uint32),
            }
            _write_npz(groups_dir / f"{group_id}.npz", **group_array)
            observation_hash = _sha256_bytes(images.tobytes(), observation_state.tobytes())
            episode_id = str(state["episode_id"])
            observation_splits[observation_hash].add(split)
            episode_splits[(task, seed, episode_id)].add(split)
            group_rows.append(
                {
                    "group_id": group_id,
                    "source": "xwam",
                    "task": task,
                    "seed": seed,
                    "episode_id": episode_id,
                    "decision_index": int(state_meta["decision_index"]),
                    "instruction": instruction,
                    "candidate_count": len(candidate_ids),
                    "action_horizon": int(relative_actions.shape[1]),
                    "future_horizon": int(predicted_proprios.shape[1]),
                    "primary_split": split,
                    "task_ood_split": "test" if split == "test" else split,
                    "task_index": 0,
                    "observation_hash": observation_hash,
                    "content_hash": fingerprint,
                    "source_dir": str(state_dir),
                    "source_pool_path": str(arrays_path),
                    "source_pool_sha256": str(pool_manifest["arrays_sha256"]),
                    "array_path": f"groups/{group_id}.npz",
                }
            )
            source_rows.append(
                {
                    "group_id": group_id,
                    "state_dir": str(state_dir),
                    "observation_sha256": _sha256_file(observation_path),
                    "paired_pool_path": str(arrays_path),
                    "paired_pool_sha256": str(pool_manifest["arrays_sha256"]),
                    "labels_sha256": _sha256_file(labels_path),
                    "futures_sha256": _sha256_file(futures_path),
                    "summary_sha256": _sha256_file(summary_path),
                }
            )
            if split == "train":
                train_groups.append(group_array)

            valid_indices = [
                index for index, label in enumerate(labels) if label.coordination_valid
            ]
            for negative_index, label in enumerate(labels):
                if label.coordination_valid or not valid_indices:
                    continue
                positive_index = min(
                    valid_indices,
                    key=lambda index: float(
                        np.mean(
                            np.abs(
                                relative_actions[index]
                                - relative_actions[negative_index]
                            )
                        )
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
                            np.mean(
                                np.abs(
                                    relative_actions[positive_index]
                                    - relative_actions[negative_index]
                                )
                            )
                        ),
                        "split": split,
                    }
                )
            for index, label in enumerate(labels):
                sample_rows.append(
                    {
                        "sample_id": f"{group_id}:candidate-{index}",
                        "group_id": group_id,
                        "candidate_index": index,
                        "candidate_id": candidate_ids[index],
                        "generation_seed": int(arrays["generation_seeds"][index]),
                        "task": task,
                        "seed": seed,
                        "primary_split": split,
                        "task_ood_split": "test" if split == "test" else split,
                        "task_index": 0,
                        "origin": "natural_xwam_v031",
                        "labels": to_jsonable(label),
                    }
                )
                split_counts[split] += 1
                task_counts[task] += 1
                failure_counts.update(mode.value for mode in label.failure_modes)

    if train_groups and normalization_source is not None:
        raise ValueError(
            "normalization_source is only valid for datasets without training groups"
        )
    if not train_groups and normalization_source is None:
        raise ValueError(
            "X-WAM dataset contains no training groups; provide frozen "
            "normalization_source"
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
        raise ValueError("X-WAM dataset split leakage detected")

    _write_jsonl(output_dir / "groups.jsonl", group_rows)
    _write_jsonl(output_dir / "samples.jsonl", sample_rows)
    _write_jsonl(output_dir / "boundary_pairs.jsonl", boundary_rows)
    _write_jsonl(output_dir / "source_integrity.jsonl", source_rows)
    if train_groups:
        normalization = _normalization_stats(train_groups)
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
                "proprio_mean",
                "proprio_std",
            ),
        )
    _write_npz(output_dir / "normalization.npz", **normalization)
    _write_json(
        output_dir / "splits.json",
        {
            "type": "registered_seed_and_task_disjoint",
            "task_index_mode": "shared_task_agnostic_index_zero",
            "assignments": [
                {"task": task, "seed": seed, "split": split}
                for (task, seed), split in sorted(assignments.items())
            ],
            "heldout_included": include_heldout,
        },
    )
    leakage = {
        "ok": True,
        "cross_split_observation_hashes": cross_split_observations,
        "cross_split_episode_groups": cross_split_episodes,
        "heldout_used_for_fit": False,
        "heldout_used_for_early_stopping": False,
        "heldout_used_for_calibration": False,
        "heldout_used_for_threshold_selection": False,
    }
    _write_json(output_dir / "leakage_audit.json", leakage)
    manifest = {
        "dataset_version": V031_XWAM_DATASET_VERSION,
        "schema_version": "0.1.0",
        "source": "xwam",
        "runs_root": str(runs_root),
        "collection_config": str(collection_config),
        "collection_config_sha256": _sha256_file(collection_config),
        "group_count": len(group_rows),
        "sample_count": len(sample_rows),
        "boundary_pair_count": len(boundary_rows),
        "candidate_count_per_group": 4,
        "camera_keys": list(XWAM_CAMERA_KEYS),
        "view_order": list(XWAM_VIEW_ORDER),
        "source_action_shape": ["candidate", "time", 14],
        "execution_action_shape": ["candidate", "time", 16],
        "predicted_proprio_shape": ["candidate", "time", 16],
        "raw_rgbd_storage": "hashed_source_pool_reference",
        "task_count": 1,
        "task_index_mode": "shared_task_agnostic_index_zero",
        "label_names": list(LABEL_NAMES),
        "split_counts": dict(sorted(split_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "failure_counts": dict(sorted(failure_counts.items())),
        "heldout_included": include_heldout,
        "collection_coverage_audit": coverage,
        "leakage_audit": leakage,
        "normalization_stats": "normalization.npz",
        "normalization_provenance": normalization_provenance,
        "source_integrity": "source_integrity.jsonl",
    }
    _write_json(output_dir / "manifest.json", manifest)
    return V031XWAMBuildResult(
        output_dir=output_dir,
        group_count=len(group_rows),
        sample_count=len(sample_rows),
        boundary_pair_count=len(boundary_rows),
        split_counts=dict(split_counts),
    )
