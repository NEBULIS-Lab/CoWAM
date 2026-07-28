"""Build a leakage-audited grouped counterfactual dataset from Oracle runs."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..coordination import OracleCoordinationLabeler, load_pilot_coordination_specs
from ..schemas import CoordinationLabels, FutureFrame, FutureSource, PredictedFuture, to_jsonable

DATASET_VERSION = "0.1.0"
CAMERA_KEYS = (
    "front_camera_rgb",
    "head_camera_rgb",
    "left_camera_rgb",
    "right_camera_rgb",
)
LABEL_NAMES = (
    "coordination_valid",
    "collision_free",
    "synchronized",
    "object_consistent",
    "role_compatible",
    "recoverable",
    "progress_made",
    "task_success",
)
FUTURE_FEATURE_NAMES = (
    *(f"joint_state_{index}" for index in range(14)),
    *(f"left_tcp_{index}" for index in range(7)),
    *(f"right_tcp_{index}" for index in range(7)),
    "left_gripper_open",
    "right_gripper_open",
    *(f"object_0_pose_{index}" for index in range(7)),
    *(f"object_1_pose_{index}" for index in range(7)),
    "object_0_present",
    "object_1_present",
    "progress",
    "progress_available",
    "inter_agent_distance",
)

_FUTURE_NAMES = (
    "screening_futures.json",
    "futures.json",
    "decision_futures.json",
)


@dataclass(frozen=True, slots=True)
class DecisionBundle:
    root: Path
    decision_state_path: Path
    observation_path: Path
    candidates_path: Path
    futures_path: Path
    outcomes_path: Path | None
    manifest_path: Path | None
    task: str
    seed: int
    episode_id: str
    decision_id: str


@dataclass(frozen=True, slots=True)
class BuildResult:
    output_dir: Path
    group_count: int
    sample_count: int
    boundary_pair_count: int
    ivji_count: int
    duplicate_group_count: int
    split_counts: Mapping[str, int]


def _sha256_bytes(*payloads: bytes) -> str:
    digest = hashlib.sha256()
    for payload in payloads:
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, payloads: Iterable[Mapping[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for payload in payloads:
            stream.write(json.dumps(payload, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _infer_task(episode_id: str, path: Path, task_names: Sequence[str]) -> str | None:
    return next(
        (task for task in task_names if episode_id.startswith(task) or task in str(path)),
        None,
    )


def _infer_seed(episode_id: str, path: Path) -> int | None:
    match = re.search(r"seed[-_]?([0-9]+)", f"{episode_id} {path}")
    return int(match.group(1)) if match else None


def _matching_candidates_path(root: Path, futures_path: Path) -> Path | None:
    future_payload = json.loads(futures_path.read_text(encoding="utf-8"))
    future_ids = tuple(str(future["candidate_id"]) for future in future_payload)
    matches: list[tuple[Path, np.ndarray]] = []
    for candidate_path in sorted(root.glob("*candidates.npz")):
        with np.load(candidate_path, allow_pickle=False) as payload:
            if not {"actions", "candidate_ids"}.issubset(payload.files):
                continue
            candidate_ids = tuple(str(value) for value in payload["candidate_ids"])
            actions = np.asarray(payload["actions"])
        if candidate_ids == future_ids:
            matches.append((candidate_path, actions))
    if len(matches) > 1:
        if not all(np.array_equal(matches[0][1], actions) for _, actions in matches[1:]):
            raise ValueError(
                f"Candidate files share IDs but differ in actions for {futures_path}: "
                f"{[path.name for path, _ in matches]}"
            )
        priority = {
            "screening_candidates.npz": 0,
            "natural_candidates.npz": 1,
            "decision_candidates.npz": 2,
            "base_candidates.npz": 3,
            "expanded_candidates.npz": 4,
        }
        matches.sort(key=lambda item: priority.get(item[0].name, 100))
    return matches[0][0] if matches else None


def discover_decision_bundles(
    runs_root: Path,
    *,
    task_names: Sequence[str] = ("handover_block", "lift_pot", "pick_dual_bottles"),
) -> tuple[DecisionBundle, ...]:
    """Find complete same-state candidate/future bundles with relabeling evidence."""
    bundles: list[DecisionBundle] = []
    resolved_root = runs_root.expanduser().resolve()
    state_paths = set(resolved_root.rglob("decision_state.json"))
    for child in resolved_root.iterdir():
        if child.is_symlink() and child.is_dir():
            state_paths.update(child.resolve().rglob("decision_state.json"))
    for decision_state_path in sorted(state_paths):
        root = decision_state_path.parent
        observation_path = root / "observation.npz"
        if not observation_path.is_file():
            continue
        futures_path = next(
            (root / name for name in _FUTURE_NAMES if (root / name).is_file()),
            None,
        )
        if futures_path is None:
            continue
        candidates_path = _matching_candidates_path(root, futures_path)
        if candidates_path is None:
            continue
        state = json.loads(decision_state_path.read_text(encoding="utf-8"))
        episode_id = str(state.get("episode_id", ""))
        task = _infer_task(episode_id, root, task_names)
        seed = _infer_seed(episode_id, root)
        if task is None or seed is None:
            continue
        decision_token = state.get(
            "replan_index",
            state.get("decision_index", state.get("policy_step", root.name)),
        )
        bundles.append(
            DecisionBundle(
                root=root,
                decision_state_path=decision_state_path,
                observation_path=observation_path,
                candidates_path=candidates_path,
                futures_path=futures_path,
                outcomes_path=(
                    (root / "outcomes.json")
                    if (root / "outcomes.json").is_file()
                    else None
                ),
                manifest_path=(
                    (root / "candidate_manifest.json")
                    if (root / "candidate_manifest.json").is_file()
                    else None
                ),
                task=task,
                seed=seed,
                episode_id=episode_id,
                decision_id=f"{episode_id}:decision-{decision_token}",
            )
        )
    return tuple(bundles)


def _load_futures(path: Path) -> tuple[PredictedFuture, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        PredictedFuture(
            candidate_id=str(future["candidate_id"]),
            source=FutureSource(future["source"]),
            frames=tuple(
                FutureFrame(
                    step=int(frame["step"]),
                    state=tuple(float(value) for value in frame["state"]),
                    agent_states=frame["agent_states"],
                    object_states=frame["object_states"],
                    contacts=tuple(frame["contacts"]),
                    progress=(
                        float(frame["progress"]) if frame["progress"] is not None else None
                    ),
                )
                for frame in future["frames"]
            ),
            uncertainty=float(future["uncertainty"]),
            metadata=future["metadata"],
        )
        for future in payload
    )


def _pose(payload: Mapping[str, Any]) -> tuple[float, ...]:
    return tuple(float(value) for value in payload["position"]) + tuple(
        float(value) for value in payload["quaternion_wxyz"]
    )


def encode_future_frame(frame: FutureFrame, object_fields: Sequence[str]) -> np.ndarray:
    """Encode a simulator frame into the fixed structured future contract."""
    if len(frame.state) != 14:
        raise ValueError(f"Expected a 14-D future state, got {len(frame.state)}")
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
    for index in range(2):
        object_pose = (
            _pose(frame.object_states[object_fields[index]])
            if index < len(object_fields)
            else (0.0,) * 7
        )
        values.extend(object_pose)
    values.extend(float(index < len(object_fields)) for index in range(2))
    values.extend(
        (
            float(frame.progress) if frame.progress is not None else 0.0,
            float(frame.progress is not None),
            float(np.linalg.norm(tcp_positions["left"] - tcp_positions["right"])),
        )
    )
    encoded = np.asarray(values, dtype=np.float32)
    if encoded.shape != (len(FUTURE_FEATURE_NAMES),):
        raise AssertionError(f"Future feature contract mismatch: {encoded.shape}")
    if not np.isfinite(encoded).all():
        raise ValueError("Structured future contains non-finite values")
    return encoded


def _load_outcome_evidence(path: Path | None) -> dict[str, Mapping[str, Any]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries: list[Mapping[str, Any]] = []
    if isinstance(payload, list):
        entries.extend(payload)
    elif isinstance(payload, Mapping):
        for value in payload.values():
            if isinstance(value, list):
                entries.extend(item for item in value if isinstance(item, Mapping))
    evidence: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        candidate_id = str(entry.get("candidate_id", ""))
        if candidate_id and candidate_id not in evidence:
            evidence[candidate_id] = entry
    return evidence


def _sample_origin(
    candidate_id: str,
    manifest: Mapping[str, Any],
    outcome: Mapping[str, Any] | None,
) -> str:
    pool_origin = str(manifest.get("pool_origin", "natural_fastwam"))
    if "recombined" in candidate_id:
        return "recombined"
    if outcome is not None and candidate_id.startswith("recombined"):
        return "recombined"
    if bool(manifest.get("synthetic", False)) or pool_origin.startswith("structured"):
        return "controlled"
    if "priority" in pool_origin or "timing" in candidate_id or "release" in candidate_id:
        return "controlled"
    return "natural"


def _primary_split(seed: int, validation_seeds: set[int], test_seeds: set[int]) -> str:
    if seed in test_seeds:
        return "test"
    if seed in validation_seeds:
        return "validation"
    return "train"


def _task_split(task: str) -> str:
    return {
        "pick_dual_bottles": "train",
        "lift_pot": "validation",
        "handover_block": "test",
    }[task]


def _label_vector(label: CoordinationLabels) -> np.ndarray:
    return np.asarray([float(bool(getattr(label, name))) for name in LABEL_NAMES], dtype=np.float32)


def _normalization_stats(group_arrays: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    observation_states = np.stack(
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
        "observation_mean": observation_states.mean(axis=0).astype(np.float32),
        "observation_std": np.maximum(observation_states.std(axis=0), 1e-6).astype(
            np.float32
        ),
        "action_mean": actions.mean(axis=0).astype(np.float32),
        "action_std": np.maximum(actions.std(axis=0), 1e-6).astype(np.float32),
        "future_mean": futures.mean(axis=0).astype(np.float32),
        "future_std": np.maximum(futures.std(axis=0), 1e-6).astype(np.float32),
    }


def build_counterfactual_dataset(
    *,
    runs_root: Path,
    coordination_config: Path,
    output_dir: Path,
    validation_seeds: Sequence[int] = (100003,),
    test_seeds: Sequence[int] = (100004,),
) -> BuildResult:
    """Materialize grouped arrays, labels, fixed splits, and leakage/QC reports."""
    runs_root = runs_root.expanduser().resolve()
    coordination_config = coordination_config.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite immutable dataset: {output_dir}")
    if set(validation_seeds) & set(test_seeds):
        raise ValueError("Validation and test seeds must be disjoint")

    specs = load_pilot_coordination_specs(coordination_config)
    bundles = discover_decision_bundles(runs_root, task_names=tuple(specs))
    if not bundles:
        raise ValueError(f"No complete decision bundles found under {runs_root}")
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
    failure_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    ivji_count = 0
    sample_count = 0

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
        group_id = f"group-{fingerprint[:16]}"
        state = json.loads(bundle.decision_state_path.read_text(encoding="utf-8"))
        futures = _load_futures(bundle.futures_path)
        with np.load(bundle.candidates_path, allow_pickle=False) as candidate_payload:
            actions_raw = np.asarray(candidate_payload["actions"], dtype=np.float32)
            candidate_ids = tuple(str(value) for value in candidate_payload["candidate_ids"])
        if actions_raw.ndim != 3 or actions_raw.shape[2] != 14:
            raise ValueError(
                f"Invalid candidate action shape at {bundle.root}: {actions_raw.shape}"
            )
        if len(futures) != len(candidate_ids) or tuple(
            future.candidate_id for future in futures
        ) != candidate_ids:
            raise ValueError(f"Candidate/future alignment failure at {bundle.root}")

        labeler = OracleCoordinationLabeler(
            specs[bundle.task],
            initial_contacts=state["contacts"],
            initial_object_states=state["object_states"],
            initial_progress=state.get("progress"),
            initial_agent_states=state.get("agent_states", {}),
        )
        labels = tuple(labeler.label(future) for future in futures)
        max_horizon = max(actions_raw.shape[1], max(len(future.frames) for future in futures))
        actions = np.zeros((len(futures), max_horizon, 14), dtype=np.float32)
        action_mask = np.zeros((len(futures), max_horizon), dtype=np.uint8)
        actions[:, : actions_raw.shape[1]] = actions_raw
        action_mask[:, : actions_raw.shape[1]] = 1
        future_array = np.zeros(
            (len(futures), max_horizon, len(FUTURE_FEATURE_NAMES)), dtype=np.float32
        )
        future_mask = np.zeros((len(futures), max_horizon), dtype=np.uint8)
        for candidate_index, future in enumerate(futures):
            for frame_index, frame in enumerate(future.frames):
                future_array[candidate_index, frame_index] = encode_future_frame(
                    frame, specs[bundle.task].tracked_object_fields
                )
                future_mask[candidate_index, frame_index] = 1

        with np.load(bundle.observation_path, allow_pickle=False) as observation:
            images = np.stack([np.asarray(observation[key], dtype=np.uint8) for key in CAMERA_KEYS])
            observation_state = np.asarray(observation["state"], dtype=np.float32)
            instruction = str(observation["instruction"].item())
        if observation_state.shape != (14,):
            raise ValueError(
                f"Invalid observation state at {bundle.root}: {observation_state.shape}"
            )

        label_array = np.stack([_label_vector(label) for label in labels])
        progress_delta = np.asarray([label.progress_delta for label in labels], dtype=np.float32)
        min_distance = np.asarray(
            [
                label.min_inter_agent_distance
                if label.min_inter_agent_distance is not None
                else np.nan
                for label in labels
            ],
            dtype=np.float32,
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
            "min_inter_agent_distance": min_distance,
            "candidate_ids": np.asarray(candidate_ids),
        }
        _write_npz(groups_dir / f"{group_id}.npz", **group_array)

        manifest = (
            json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
            if bundle.manifest_path is not None
            else {}
        )
        outcomes = _load_outcome_evidence(bundle.outcomes_path)
        primary_split = _primary_split(
            bundle.seed, set(validation_seeds), set(test_seeds)
        )
        observation_hash = _sha256_bytes(images.tobytes(), observation_state.tobytes())
        observation_splits[observation_hash].add(primary_split)
        episode_splits[(bundle.task, bundle.seed, bundle.episode_id)].add(primary_split)
        group_row = {
            "group_id": group_id,
            "task": bundle.task,
            "seed": bundle.seed,
            "episode_id": bundle.episode_id,
            "decision_id": bundle.decision_id,
            "instruction": instruction,
            "candidate_count": len(candidate_ids),
            "horizon": max_horizon,
            "primary_split": primary_split,
            "task_ood_split": _task_split(bundle.task),
            "observation_hash": observation_hash,
            "content_hash": fingerprint,
            "source_dir": str(bundle.root),
            "array_path": f"groups/{group_id}.npz",
        }
        group_rows.append(group_row)
        if primary_split == "train":
            train_arrays.append(group_array)

        valid_indices = [index for index, label in enumerate(labels) if label.coordination_valid]
        invalid_indices = [
            index for index, label in enumerate(labels) if not label.coordination_valid
        ]
        for negative_index in invalid_indices:
            if not valid_indices:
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
                    "split": primary_split,
                }
            )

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
                    "primary_split": primary_split,
                    "task_ood_split": _task_split(bundle.task),
                    "origin": origin,
                    "individual_valid_left": individual_left,
                    "individual_valid_right": individual_right,
                    "ivji": ivji,
                    "labels": to_jsonable(label),
                }
            )
            sample_count += 1
            split_counts[primary_split] += 1
            task_counts[bundle.task] += 1
            origin_counts[origin] += 1
            ivji_count += int(ivji)
            failure_counts.update(failure.value for failure in label.failure_modes)

    if not train_arrays:
        raise ValueError("Primary split contains no training groups")
    cross_split_observations = {
        key: sorted(value) for key, value in observation_splits.items() if len(value) > 1
    }
    cross_split_episodes = {
        ":".join(map(str, key)): sorted(value)
        for key, value in episode_splits.items()
        if len(value) > 1
    }
    leakage_ok = not cross_split_observations and not cross_split_episodes
    if not leakage_ok:
        raise ValueError("Split leakage detected; inspect leakage_audit.json")

    _write_jsonl(output_dir / "groups.jsonl", group_rows)
    _write_jsonl(output_dir / "samples.jsonl", sample_rows)
    _write_jsonl(output_dir / "boundary_pairs.jsonl", boundary_rows)
    _write_json(
        output_dir / "splits.json",
        {
            "primary": {
                "type": "seed_disjoint",
                "validation_seeds": sorted(set(validation_seeds)),
                "test_seeds": sorted(set(test_seeds)),
            },
            "task_ood": {
                "type": "task_disjoint",
                "train_tasks": ["pick_dual_bottles"],
                "validation_tasks": ["lift_pot"],
                "test_tasks": ["handover_block"],
            },
        },
    )
    _write_json(
        output_dir / "leakage_audit.json",
        {
            "ok": leakage_ok,
            "group_content_hash_unique": True,
            "duplicate_source_groups_removed": duplicate_group_count,
            "cross_split_observation_hashes": cross_split_observations,
            "cross_split_episode_groups": cross_split_episodes,
        },
    )
    _write_npz(output_dir / "normalization.npz", **_normalization_stats(train_arrays))
    manifest = {
        "dataset_version": DATASET_VERSION,
        "schema_version": "0.1.0",
        "labeler_version": next(iter(sample_rows))["labels"]["metadata"]["labeler_version"],
        "runs_root": str(runs_root),
        "coordination_config": str(coordination_config),
        "coordination_config_sha256": hashlib.sha256(coordination_config.read_bytes()).hexdigest(),
        "collection_commit": "UNCOMMITTED",
        "group_count": len(group_rows),
        "sample_count": sample_count,
        "boundary_pair_count": len(boundary_rows),
        "ivji_count": ivji_count,
        "duplicate_group_count": duplicate_group_count,
        "camera_keys": list(CAMERA_KEYS),
        "action_shape": ["candidate", "time", 14],
        "future_feature_names": list(FUTURE_FEATURE_NAMES),
        "label_names": list(LABEL_NAMES),
        "split_counts": dict(sorted(split_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "origin_counts": dict(sorted(origin_counts.items())),
        "failure_counts": dict(sorted(failure_counts.items())),
        "leakage_audit": "leakage_audit.json",
        "normalization_stats": "normalization.npz",
    }
    _write_json(output_dir / "manifest.json", manifest)
    return BuildResult(
        output_dir=output_dir,
        group_count=len(group_rows),
        sample_count=sample_count,
        boundary_pair_count=len(boundary_rows),
        ivji_count=ivji_count,
        duplicate_group_count=duplicate_group_count,
        split_counts=dict(split_counts),
    )
