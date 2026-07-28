#!/usr/bin/env python3
"""Evaluate deployable Future-Consensus on frozen development candidate pools."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cowam.evaluation.future_consensus import (
    predicted_structured_future_consensus_scores,
    select_consensus_candidate,
    xwam_rgb_future_consensus_scores,
)
from cowam.learned.dataset import CounterfactualGroupDataset
from cowam.learned.model import LearnedCoWAMConfig, LeWorldModelCoWAM
from cowam.learned.xwam_dataset import XWAMGroupDataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _selection_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Cannot summarize an empty Future-Consensus split")

    def rate(key: str) -> float:
        return float(np.mean([bool(row[key]) for row in rows]))

    targets = np.concatenate(
        [np.asarray(row["candidate_coordination_failure"], dtype=np.float64) for row in rows]
    )
    distances = np.concatenate(
        [-np.asarray(row["scores"], dtype=np.float64) for row in rows]
    )
    return {
        "group_count": len(rows),
        "candidate_count": int(targets.size),
        "policy_top1": {
            "coordination_failure_rate": rate("policy_top1_coordination_failure"),
            "task_success_rate": rate("policy_top1_task_success"),
            "mean_progress_delta": float(
                np.mean([float(row["policy_top1_progress_delta"]) for row in rows])
            ),
        },
        "future_consensus": {
            "coordination_failure_rate": rate("selected_coordination_failure"),
            "task_success_rate": rate("selected_task_success"),
            "mean_progress_delta": float(
                np.mean([float(row["selected_progress_delta"]) for row in rows])
            ),
            "intervention_count": sum(int(row["selected_index"]) != 0 for row in rows),
            "rescue_count": sum(
                bool(row["policy_top1_coordination_failure"])
                and not bool(row["selected_coordination_failure"])
                for row in rows
            ),
            "harm_count": sum(
                not bool(row["policy_top1_coordination_failure"])
                and bool(row["selected_coordination_failure"])
                for row in rows
            ),
        },
        "candidate_coordination_ranking": {
            "count": int(targets.size),
            "positive_count": int(targets.sum()),
            "auprc": (
                float(average_precision_score(targets, distances))
                if targets.sum()
                else None
            ),
            "auroc": (
                float(roc_auc_score(targets, distances))
                if len(np.unique(targets)) > 1
                else None
            ),
            "score_orientation": "positive_distance_predicts_coordination_failure",
        },
    }


def _source_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[str(row["primary_split"])].append(row)
    return {
        "all": _selection_metrics(rows),
        **{
            split: _selection_metrics(split_rows)
            for split, split_rows in sorted(by_split.items())
        },
    }


def _base_row(
    *,
    group: dict[str, Any],
    candidate_ids: list[str],
    labels: np.ndarray,
    progress_delta: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    count = len(candidate_ids)
    labels = np.asarray(labels, dtype=np.float64)
    progress_delta = np.asarray(progress_delta, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        labels.shape != (count, 8)
        or progress_delta.shape != (count,)
        or scores.shape != (count,)
    ):
        raise ValueError(f"Candidate-alignment failure in {group['group_id']}")
    selected = select_consensus_candidate(scores)
    coordination_failure = ~(labels[:, 0] > 0.5)
    task_success = labels[:, 7] > 0.5
    return {
        "group_id": str(group["group_id"]),
        "task": str(group["task"]),
        "seed": int(group["seed"]),
        "primary_split": str(group["primary_split"]),
        "candidate_ids": candidate_ids,
        "scores": [float(value) for value in scores],
        "selected_index": selected,
        "selected_candidate_id": candidate_ids[selected],
        "policy_top1_coordination_failure": bool(coordination_failure[0]),
        "selected_coordination_failure": bool(coordination_failure[selected]),
        "policy_top1_task_success": bool(task_success[0]),
        "selected_task_success": bool(task_success[selected]),
        "policy_top1_progress_delta": float(progress_delta[0]),
        "selected_progress_delta": float(progress_delta[selected]),
        "candidate_coordination_failure": [
            bool(value) for value in coordination_failure
        ],
    }


def _validate_inputs(
    config_path: Path,
    config: dict[str, Any],
) -> tuple[Path, dict[str, bool], list[dict[str, Any]]]:
    repository_root = Path(__file__).resolve().parents[2]
    dataset_root = Path(config["dataset"]["root"]).expanduser().resolve()
    checks = {
        "authority": _sha256(repository_root / config["authority"])
        == config["authority_sha256"],
        "parent_authority": _sha256(repository_root / config["parent_authority"])
        == config["parent_authority_sha256"],
        "literature_audit": _sha256(repository_root / config["literature_audit"])
        == config["literature_audit_sha256"],
        "superseded_semantic_scope_audit": _sha256(
            repository_root / config["superseded_semantic_scope_audit"]
        )
        == config["superseded_semantic_scope_audit_sha256"],
        "structured_manifest": _sha256(dataset_root / "structured/manifest.json")
        == config["dataset"]["structured_manifest_sha256"],
        "structured_groups": _sha256(dataset_root / "structured/groups.jsonl")
        == config["dataset"]["structured_groups_sha256"],
        "structured_samples": _sha256(dataset_root / "structured/samples.jsonl")
        == config["dataset"]["structured_samples_sha256"],
        "structured_normalization": _sha256(
            dataset_root / "structured/normalization.npz"
        )
        == config["dataset"]["structured_normalization_sha256"],
        "structured_features": _sha256(
            dataset_root / "features_structured/manifest.json"
        )
        == config["dataset"]["structured_feature_manifest_sha256"],
        "xwam_manifest": _sha256(dataset_root / "xwam/manifest.json")
        == config["dataset"]["xwam_manifest_sha256"],
        "xwam_groups": _sha256(dataset_root / "xwam/groups.jsonl")
        == config["dataset"]["xwam_groups_sha256"],
        "xwam_samples": _sha256(dataset_root / "xwam/samples.jsonl")
        == config["dataset"]["xwam_samples_sha256"],
        "xwam_features": _sha256(dataset_root / "features_xwam/manifest.json")
        == config["dataset"]["xwam_feature_manifest_sha256"],
        "xwam_feature_sources": _sha256(
            dataset_root / "features_xwam/sources.jsonl"
        )
        == config["dataset"]["xwam_feature_sources_sha256"],
        "config_frozen": config.get("frozen_before_corrected_implementation") is True
        and config.get("frozen_before_corrected_outcome") is True,
        "heldout_prohibited": config["dataset"]["heldout_allowed"] is False
        and config.get("heldout_accessed") is False,
        "config_identity": _sha256(config_path)
        == "bf61ded3c0faafb5595ac53691bbbcf8e553867cc3d81e3722b898523f2c1fab",
    }
    model_rows = []
    for expected in config["structured_world_models"]:
        checkpoint_path = Path(expected["checkpoint"]).expanduser().resolve()
        report_path = Path(expected["calibration_report"]).expanduser().resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        seed = int(expected["seed"])
        row = {
            "seed": seed,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "calibration_report": str(report_path),
            "calibration_report_sha256": _sha256(report_path),
            "checks": {
                "checkpoint_digest": _sha256(checkpoint_path)
                == expected["checkpoint_sha256"],
                "report_digest": _sha256(report_path)
                == expected["calibration_report_sha256"],
                "report_source": report.get("source") == "structured",
                "report_seed": int(report.get("training_seed", -1)) == seed,
                "report_heldout_free": report.get("calibration", {}).get(
                    "heldout_used"
                )
                is False,
                "report_checkpoint": Path(str(report.get("checkpoint", "")))
                .expanduser()
                .resolve()
                == checkpoint_path,
            },
        }
        checks[f"model_{seed}"] = all(row["checks"].values())
        model_rows.append(row)
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"A21 v0.2 frozen input check failed: {failed}")
    return dataset_root, checks, model_rows


def _load_worlds(
    config: dict[str, Any],
    *,
    device: torch.device,
) -> list[tuple[int, LeWorldModelCoWAM]]:
    worlds = []
    for row in config["structured_world_models"]:
        checkpoint = torch.load(
            Path(row["checkpoint"]).expanduser().resolve(),
            map_location="cpu",
            weights_only=False,
        )
        seed = int(row["seed"])
        if checkpoint.get("schema_version") != "0.3.1":
            raise ValueError(f"World checkpoint schema mismatch for seed {seed}")
        if int(checkpoint["training_config"]["seed"]) != seed:
            raise ValueError(f"World checkpoint seed mismatch for seed {seed}")
        if checkpoint.get("data_contract", {}).get("heldout_used"):
            raise ValueError(f"World checkpoint used heldout data for seed {seed}")
        world = LeWorldModelCoWAM(
            LearnedCoWAMConfig(**checkpoint["world_model_config"])
        )
        world.load_state_dict(checkpoint["state_dicts"]["world_model"], strict=True)
        world.to(device).eval().requires_grad_(False)
        worlds.append((seed, world))
    return worlds


@torch.inference_mode()
def _structured_rows(
    dataset_root: Path,
    worlds: list[tuple[int, LeWorldModelCoWAM]],
    *,
    device: torch.device,
) -> tuple[list[dict[str, Any]], bool]:
    rows = []
    deterministic_repeat = True
    for split in ("train", "validation"):
        dataset = CounterfactualGroupDataset(
            dataset_root / "structured",
            split=split,
            feature_dir=dataset_root / "features_structured",
        )
        for index in range(len(dataset)):
            raw = dataset[index]
            group = dataset.groups[index]
            model_predictions = []
            for _, world in worlds:
                output = world(
                    raw["observation_state"].to(device),
                    raw["visual_features"].to(device),
                    raw["task_index"].to(device),
                    raw["actions"].to(device),
                    raw["action_mask"].to(device),
                )
                model_predictions.append(output["future"].cpu().numpy())
            predictions = np.stack(model_predictions)
            action_mask = raw["action_mask"].numpy()
            scores = predicted_structured_future_consensus_scores(
                predictions,
                action_mask,
            )
            repeated = predicted_structured_future_consensus_scores(
                predictions,
                action_mask,
            )
            deterministic_repeat &= bool(np.array_equal(scores, repeated))
            row = _base_row(
                group=group,
                candidate_ids=list(raw["candidate_ids"]),
                labels=raw["labels"].numpy(),
                progress_delta=raw["progress_delta"].numpy(),
                scores=scores,
            )
            row.update(
                {
                    "source": "structured",
                    "score_input": "frozen_world_model_predictions",
                    "prediction_mask": "action_mask",
                    "world_model_seeds": [seed for seed, _ in worlds],
                    "predicted_futures_sha256": _array_sha256(predictions),
                    "score_input_mask_sha256": _array_sha256(action_mask),
                    "realized_future_consumed_by_score": False,
                    "realized_future_mask_consumed_by_score": False,
                }
            )
            rows.append(row)
    return rows, deterministic_repeat


def _xwam_rows(dataset_root: Path) -> tuple[list[dict[str, Any]], bool]:
    rows = []
    deterministic_repeat = True
    for split in ("train", "validation"):
        dataset = XWAMGroupDataset(
            dataset_root / "xwam",
            split=split,
            feature_dir=dataset_root / "features_xwam",
        )
        for index in range(len(dataset)):
            raw = dataset[index]
            group = dataset.groups[index]
            features = raw["rgb_features"].numpy()
            future_mask = raw["future_mask"].numpy()
            scores = xwam_rgb_future_consensus_scores(features, future_mask)
            repeated = xwam_rgb_future_consensus_scores(features, future_mask)
            deterministic_repeat &= bool(np.array_equal(scores, repeated))
            row = _base_row(
                group=group,
                candidate_ids=list(raw["candidate_ids"]),
                labels=raw["labels"].numpy(),
                progress_delta=raw["progress_delta"].numpy(),
                scores=scores,
            )
            row.update(
                {
                    "source": "xwam",
                    "score_input": "generated_rgb_future_features",
                    "prediction_mask": "generated_future_mask",
                    "rgb_features_sha256": _array_sha256(features),
                    "score_input_mask_sha256": _array_sha256(future_mask),
                    "simulator_future_consumed_by_score": False,
                }
            )
            rows.append(row)
    return rows, deterministic_repeat


def evaluate(
    config_path: Path,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config_path = config_path.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_root, digest_checks, model_audit = _validate_inputs(config_path, config)

    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    worlds = _load_worlds(config, device=device)
    structured_rows, structured_repeat = _structured_rows(
        dataset_root,
        worlds,
        device=device,
    )
    xwam_rows, xwam_repeat = _xwam_rows(dataset_root)
    rows = [*structured_rows, *xwam_rows]
    rows_by_source = {
        source: [row for row in rows if row["source"] == source]
        for source in ("structured", "xwam")
    }
    expected = int(config["dataset"]["expected_groups_per_source"])
    score_functions = (
        predicted_structured_future_consensus_scores,
        xwam_rgb_future_consensus_scores,
    )
    prohibited_parameters = {
        "future",
        "realized_future",
        "labels",
        "progress",
        "outcomes",
        "probabilities",
        "calibration",
    }
    engineering_checks = {
        "digest_checks": all(digest_checks.values()),
        "model_checks": all(
            all(row["checks"].values()) for row in model_audit
        ),
        "development_only": all(
            row["primary_split"] in {"train", "validation"} for row in rows
        ),
        "expected_group_count": all(
            len(source_rows) == expected for source_rows in rows_by_source.values()
        ),
        "all_scores_finite": all(
            np.isfinite(np.asarray(row["scores"], dtype=np.float64)).all()
            for row in rows
        ),
        "candidate_identity_preserved": all(
            row["selected_candidate_id"]
            == row["candidate_ids"][int(row["selected_index"])]
            for row in rows
        ),
        "deterministic_repeat": structured_repeat and xwam_repeat,
        "predicted_structured_input_only": all(
            row["score_input"] == "frozen_world_model_predictions"
            and row["prediction_mask"] == "action_mask"
            and not row["realized_future_consumed_by_score"]
            and not row["realized_future_mask_consumed_by_score"]
            for row in structured_rows
        ),
        "score_api_excludes_prohibited_parameters": all(
            not (
                set(inspect.signature(function).parameters)
                & prohibited_parameters
            )
            for function in score_functions
        ),
        "no_scientific_performance_gate": (
            config["scientific_performance_gate"] is None
        ),
    }
    report = {
        "schema_version": "0.2.0",
        "experiment_id": config["experiment_id"],
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "authority": config["authority"],
        "authority_sha256": config["authority_sha256"],
        "superseded_semantic_scope_audit": config[
            "superseded_semantic_scope_audit"
        ],
        "superseded_semantic_scope_audit_sha256": config[
            "superseded_semantic_scope_audit_sha256"
        ],
        "dataset_root": str(dataset_root),
        "device": str(device),
        "score_contract": config["score"],
        "prohibited_score_inputs": config["prohibited_score_inputs"],
        "digest_checks": digest_checks,
        "world_model_audit": model_audit,
        "engineering_checks": engineering_checks,
        "sources": {
            source: _source_metrics(source_rows)
            for source, source_rows in rows_by_source.items()
        },
        "heldout_accessed": False,
        "claim_eligibility": (
            "Deployable development baseline evidence only; no task-heldout or "
            "closed-loop superiority claim."
        ),
    }
    report["ok"] = bool(all(engineering_checks.values()))
    return report, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report, rows = evaluate(args.config, device=torch.device(args.device))
    args.details.parent.mkdir(parents=True, exist_ok=True)
    args.details.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    report["details"] = str(args.details.expanduser().resolve())
    report["details_sha256"] = _sha256(args.details)
    _write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
