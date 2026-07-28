#!/usr/bin/env python3
"""Verify online Learned-CoWAM scores exactly reproduce one offline group."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cowam.learned.lewm_encoder import extract_visual_features
from cowam.learned.runtime import LearnedCoWAMEnsemble, SafeLearnedSelector
from cowam.schemas import JointActionCandidate, Observation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--group-id", required=True)
    parser.add_argument("--visual-encoder-dir", type=Path, required=True)
    parser.add_argument("--evaluation-reports", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    dataset_dir = args.dataset_dir.expanduser().resolve()
    group = next(
        row
        for row in (
            json.loads(line)
            for line in (dataset_dir / "groups.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if row["group_id"] == args.group_id
    )
    with np.load(dataset_dir / group["array_path"], allow_pickle=False) as payload:
        state = np.asarray(payload["observation_state"], dtype=np.float32)
        images = np.asarray(payload["images"], dtype=np.uint8)
        actions = np.asarray(payload["actions"], dtype=np.float32)
        candidate_ids = [str(value) for value in payload["candidate_ids"]]
    sensors = {
        name: {"rgb": image}
        for name, image in zip(
            ("front_camera", "head_camera", "left_camera", "right_camera"),
            images,
            strict=True,
        )
    }
    observation = Observation(
        episode_id=group["episode_id"],
        step=0,
        instruction=group["instruction"],
        state=tuple(float(value) for value in state),
        sensors=sensors,
    )
    candidates = tuple(
        JointActionCandidate.from_sequence(candidate_id, candidate_actions)
        for candidate_id, candidate_actions in zip(candidate_ids, actions, strict=True)
    )
    ensemble = LearnedCoWAMEnsemble(
        visual_encoder_dir=args.visual_encoder_dir,
        evaluation_reports=args.evaluation_reports,
        normalization_path=dataset_dir / "normalization.npz",
        device=device,
    )
    scores, diagnostics = ensemble.score(observation, candidates, task=group["task"])
    probability_max_abs = 0.0
    for seed_index, report_path in enumerate(args.evaluation_reports):
        source = json.loads(report_path.read_text(encoding="utf-8"))
        expected = {
            record["candidate_id"]: np.asarray(
                list(record["probabilities"]["learned_future"].values())
            )
            for record in source["prediction_records"]
            if record["group_id"] == args.group_id
        }
        if set(expected) != set(candidate_ids):
            raise ValueError(f"Evaluation report does not contain group {args.group_id}")
        for candidate_id in candidate_ids:
            actual = np.asarray(scores[candidate_id].per_seed_probabilities[seed_index])
            probability_max_abs = max(
                probability_max_abs,
                float(np.max(np.abs(actual - expected[candidate_id]))),
            )
    online_features = extract_visual_features(
        ensemble.visual_encoder, images, device=device
    )
    with np.load(
        args.feature_dir.expanduser().resolve() / f"{args.group_id}.npz",
        allow_pickle=False,
    ) as payload:
        cached_features = np.asarray(payload["features"], dtype=np.float32)
    feature_max_abs = float(np.max(np.abs(online_features - cached_features)))
    selection = SafeLearnedSelector().select(candidates, scores, current_state=state)
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "Learned-CoWAM-online-offline-parity",
        "group_id": args.group_id,
        "task": group["task"],
        "seed": group["seed"],
        "candidate_count": len(candidates),
        "ensemble_seeds": list(ensemble.seeds),
        "feature_max_abs": feature_max_abs,
        "calibrated_probability_max_abs": probability_max_abs,
        "online_latency_ms": diagnostics["latency_ms"],
        "selection": selection.to_dict(),
        "ok": bool(feature_max_abs == 0.0 and probability_max_abs <= 1e-7),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
