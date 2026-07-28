#!/usr/bin/env python3
"""Run and package the official LeWorldModel PushT evaluation smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "UNKNOWN"


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to replace overlay path: {target}")
    target.symlink_to(source.resolve())


def parse_result_text(payload: str) -> dict[str, float | int]:
    success_match = re.search(r"'success_rate':\s*([0-9.]+)", payload)
    evaluation_match = re.search(r"evaluation_time:\s*([0-9.]+)\s*seconds", payload)
    if success_match is None or evaluation_match is None:
        raise ValueError("Official result file does not contain expected metrics")
    successes_match = re.search(r"episode_successes':\s*array\(\[([^]]*)]", payload)
    success_count = 0
    episode_count = 0
    if successes_match is not None:
        tokens = [token.strip() for token in successes_match.group(1).split(",")]
        episode_count = len(tokens)
        success_count = sum(token == "True" for token in tokens)
    return {
        "success_rate": float(success_match.group(1)),
        "evaluation_seconds": float(evaluation_match.group(1)),
        "episode_count": episode_count,
        "success_count": success_count,
    }


def _checkpoint_contract(
    checkpoint: Path,
    code_root: Path,
    *,
    action_block: int,
) -> dict[str, Any]:
    import torch

    sys.path.insert(0, str(code_root))
    module = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cost_model = next(
        (child for child in module.modules() if hasattr(child, "get_cost")),
        None,
    )
    if cost_model is None:
        raise ValueError("Checkpoint does not contain a get_cost model")
    action_encoder = getattr(cost_model, "action_encoder", None)
    patch_embed = getattr(action_encoder, "patch_embed", None)
    effective_action_dimension = getattr(patch_embed, "in_channels", None)
    per_step_action_dimension = None
    if (
        effective_action_dimension is not None
        and effective_action_dimension % action_block == 0
    ):
        per_step_action_dimension = effective_action_dimension // action_block
    return {
        "checkpoint_class": type(module).__name__,
        "cost_model_class": type(cost_model).__name__,
        "encoder_class": type(getattr(cost_model, "encoder", None)).__name__,
        "effective_action_input_dimension": (
            int(effective_action_dimension)
            if effective_action_dimension is not None
            else None
        ),
        "action_block": action_block,
        "per_step_action_dimension": per_step_action_dimension,
        "parameter_count": sum(parameter.numel() for parameter in cost_model.parameters()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lewm-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--num-eval", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    lewm_root = args.lewm_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    code_root = lewm_root / "code" / "le-wm"
    source_home = lewm_root / "stablewm_home"
    source_checkpoint_dir = source_home / "checkpoints" / "pusht"
    checkpoint = source_checkpoint_dir / "lewm_object.ckpt"
    weights = source_checkpoint_dir / "lewm_weights.ckpt"
    dataset = source_home / "datasets" / "pusht_expert_train.h5"
    for required in (code_root / "eval.py", checkpoint, weights, dataset):
        if not required.exists():
            raise FileNotFoundError(required)
    if args.num_eval <= 0:
        parser.error("--num-eval must be positive")

    overlay = output_dir / "stablewm_home"
    output_checkpoint_dir = overlay / "checkpoints" / "pusht"
    output_result_dir = overlay / "pusht"
    _link(dataset, overlay / "datasets" / dataset.name)
    _link(checkpoint, output_checkpoint_dir / checkpoint.name)
    _link(weights, output_checkpoint_dir / weights.name)
    result_name = "official_pusht_results.txt"
    command = [
        sys.executable,
        "eval.py",
        "policy=pusht/lewm",
        f"seed={args.seed}",
        f"eval.num_eval={args.num_eval}",
        "eval.goal_offset_steps=10",
        "eval.eval_budget=20",
        "plan_config.horizon=3",
        "plan_config.receding_horizon=3",
        "plan_config.action_block=5",
        f"output.filename={result_name}",
    ]
    environment = os.environ.copy()
    environment["STABLEWM_HOME"] = str(overlay)
    environment["MUJOCO_GL"] = "egl"
    completed = subprocess.run(command, cwd=code_root, env=environment, check=False)
    result_path = output_result_dir / result_name
    result_metrics: dict[str, float | int] = {}
    if result_path.is_file():
        result_metrics = parse_result_text(result_path.read_text(encoding="utf-8"))
    videos = sorted(output_result_dir.glob("rollout_*.mp4"))
    checkpoint_contract = _checkpoint_contract(checkpoint, code_root, action_block=5)
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "LeWorldModel-official-PushT-smoke",
        "command": command,
        "command_exit_code": completed.returncode,
        "lewm_revision": _git_revision(code_root),
        "stable_worldmodel_revision": _git_revision(
            lewm_root / "code" / "deps" / "stable-worldmodel"
        ),
        "stable_pretraining_revision": _git_revision(
            lewm_root / "code" / "deps" / "stable-pretraining"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_contract": checkpoint_contract,
        "dataset": str(dataset),
        "dataset_size_bytes": dataset.stat().st_size,
        "metrics": result_metrics,
        "video_paths": [str(video.relative_to(output_dir)) for video in videos],
        "video_count": len(videos),
        "compatibility_scope": (
            "Official 2-D PushT checkpoint smoke only; the observation encoder may be reused, "
            "but the action encoder and dynamics are not a 14-D RoboTwin model."
        ),
    }
    report["ok"] = bool(
        completed.returncode == 0
        and result_metrics.get("episode_count") == args.num_eval
        and len(videos) == args.num_eval
        and checkpoint_contract["per_step_action_dimension"] == 2
    )
    _write_json(report_path, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
