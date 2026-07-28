#!/usr/bin/env python3
"""Load released FastWAM weights and generate a small counterfactual pool."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastwam-root", type=Path, required=True)
    parser.add_argument("--cowam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=4)
    parser.add_argument("--num-inference-steps", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--actions-output", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(args.fastwam_root.resolve()))
    sys.path.insert(0, str(args.cowam_root.resolve()))

    from experiments.robotwin.fastwam_policy.deploy_policy import get_model

    from cowam.proposers import FastWAMProposer
    from cowam.schemas import Observation

    payload = np.load(args.observation, allow_pickle=False)
    state = tuple(float(value) for value in payload["state"])
    sensors = {}
    for name in ("head_camera", "left_camera", "right_camera"):
        key = f"{name}_rgb"
        if key not in payload:
            raise KeyError(f"Observation archive is missing {key}")
        sensors[name] = {"rgb": payload[key]}
    instruction = str(payload["instruction"].item())
    observation = Observation(
        episode_id="fastwam-smoke",
        step=0,
        instruction=instruction,
        state=state,
        sensors=sensors,
    )

    policy_args = {
        "sim_cfg_path": str(args.fastwam_root / "configs" / "sim_robotwin.yaml"),
        "sim_task": "robotwin_uncond_3cam_384_1e-4",
        "ckpt_setting": str(args.checkpoint.resolve()),
        "device": args.device,
        "mixed_precision": "bf16",
        "dataset_stats_path": str(args.dataset_stats.resolve()),
        "action_horizon": args.action_horizon,
        "replan_steps": 1,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.base_seed,
        "text_cfg_scale": 1.0,
        "negative_prompt": "",
        "rand_device": "cpu",
        "tiled": False,
        "timing_enabled": True,
    }

    load_start = time.perf_counter()
    policy = get_model(policy_args)
    load_seconds = time.perf_counter() - load_start
    infer_start = time.perf_counter()
    candidates = FastWAMProposer(policy, base_seed=args.base_seed).propose(
        observation,
        count=args.count,
    )
    inference_seconds = time.perf_counter() - infer_start

    arrays = [np.asarray(candidate.actions, dtype=np.float32) for candidate in candidates]
    stacked = np.stack(arrays)
    pairwise_mean_abs = []
    for left in range(len(arrays)):
        for right in range(left + 1, len(arrays)):
            pairwise_mean_abs.append(float(np.mean(np.abs(arrays[left] - arrays[right]))))
    report = {
        "schema_version": "0.1.0",
        "checkpoint": str(args.checkpoint.resolve()),
        "device": args.device,
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "candidate_count": len(candidates),
        "candidate_shape": list(stacked.shape),
        "finite": bool(np.isfinite(stacked).all()),
        "action_min": float(stacked.min()),
        "action_max": float(stacked.max()),
        "candidate_seeds": [candidate.generation_seed for candidate in candidates],
        "pairwise_mean_abs": pairwise_mean_abs,
        "distinct_candidates": bool(pairwise_mean_abs and min(pairwise_mean_abs) > 0.0),
    }
    report["ok"] = bool(
        report["finite"]
        and report["candidate_shape"] == [args.count, args.action_horizon, 14]
        and report["distinct_candidates"]
    )
    if args.actions_output:
        args.actions_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.actions_output,
            actions=stacked,
            seeds=np.asarray(report["candidate_seeds"], dtype=np.int64),
        )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
