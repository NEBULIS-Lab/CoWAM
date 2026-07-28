#!/usr/bin/env python3
"""Package immutable A8 source-reliability fusion checkpoints."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from cowam.learned.dual_source import (
    DualSourceCoordinationVerifier,
    DualSourceVerifierConfig,
)

METHOD_PREFIXES = (
    "structured_actions",
    "xwam_actions",
    "structured",
    "xwam",
    "shared_head",
    "source_identity",
)
BASELINE_PREFIXES = (
    "current_state",
    "current_visual",
    "current_view_identity",
    "current_fuse",
    "current_head",
    "current_actions",
    "current_source_identity",
    "action_head",
    "action_only_actions",
    "action_source_identity",
)
DIMENSION_FIELDS = (
    "structured_dim",
    "state_dim",
    "action_dim",
    "agent_action_dim",
    "visual_dim",
    "xwam_view_count",
    "xwam_proprio_dim",
    "depth_geometry_dim",
    "label_dim",
    "hidden_dim",
    "max_action_horizon",
)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_recorded_path(value: object) -> Path:
    return Path(str(value)).expanduser().resolve()


def _matches_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return name in prefixes or any(name.startswith(f"{prefix}.") for prefix in prefixes)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != "0.3.1":
        raise ValueError(f"Checkpoint does not satisfy the v0.3.1 contract: {path}")
    if payload.get("data_contract", {}).get("heldout_used") is not False:
        raise ValueError(f"A8 packaging requires a heldout-free checkpoint: {path}")
    return payload


def _load_model(checkpoint: dict[str, Any]) -> DualSourceCoordinationVerifier:
    model = DualSourceCoordinationVerifier(
        DualSourceVerifierConfig(**checkpoint["verifier_config"])
    ).eval()
    model.load_state_dict(checkpoint["state_dicts"]["dual_source_verifier"], strict=True)
    return model


def _assert_compatible_dimensions(
    future_config: DualSourceVerifierConfig,
    baseline_config: DualSourceVerifierConfig,
) -> None:
    drift = {
        name: (getattr(future_config, name), getattr(baseline_config, name))
        for name in DIMENSION_FIELDS
        if getattr(future_config, name) != getattr(baseline_config, name)
    }
    if drift:
        raise ValueError(f"Future expert and baseline dimensions drifted: {drift}")


def _copy_partitioned_state(
    *,
    target: DualSourceCoordinationVerifier,
    future: DualSourceCoordinationVerifier,
    baseline: DualSourceCoordinationVerifier,
) -> dict[str, Any]:
    target_state = target.state_dict()
    future_state = future.state_dict()
    baseline_state = baseline.state_dict()
    method_names: list[str] = []
    baseline_names: list[str] = []
    for name, target_tensor in target_state.items():
        method = _matches_prefix(name, METHOD_PREFIXES)
        anchor = _matches_prefix(name, BASELINE_PREFIXES)
        if method == anchor:
            raise ValueError(f"A8 parameter has ambiguous or missing ownership: {name}")
        source_state = future_state if method else baseline_state
        if name not in source_state or source_state[name].shape != target_tensor.shape:
            raise ValueError(f"A8 source checkpoint lacks compatible parameter: {name}")
        target_state[name] = source_state[name].detach().clone()
        (method_names if method else baseline_names).append(name)
    target.load_state_dict(target_state, strict=True)
    packaged = target.state_dict()
    method_exact = all(torch.equal(packaged[name], future_state[name]) for name in method_names)
    baseline_exact = all(
        torch.equal(packaged[name], baseline_state[name]) for name in baseline_names
    )
    if not method_exact or not baseline_exact:
        raise RuntimeError("A8 tensor identity failed after state installation")
    return {
        "method_tensor_count": len(method_names),
        "baseline_tensor_count": len(baseline_names),
        "exact_method_tensor_identity": method_exact,
        "exact_baseline_tensor_identity": baseline_exact,
    }


@torch.inference_mode()
def _baseline_output_identity(
    baseline: DualSourceCoordinationVerifier,
    target: DualSourceCoordinationVerifier,
) -> bool:
    config = target.config
    generator = torch.Generator().manual_seed(20260723)
    batch, horizon = 5, 4
    state = torch.randn(batch, config.state_dim, generator=generator)
    visual = torch.randn(
        batch,
        config.xwam_view_count,
        config.visual_dim,
        generator=generator,
    )
    actions = torch.randn(batch, horizon, config.action_dim, generator=generator)
    mask = torch.ones(batch, horizon, dtype=torch.bool)
    for source in ("structured", "xwam"):
        expected_current = baseline.forward_current_action(
            state, visual, actions, mask, source=source
        )
        actual_current = target.forward_current_action(state, visual, actions, mask, source=source)
        expected_action = baseline.forward_action_only(actions, mask, source=source)
        actual_action = target.forward_action_only(actions, mask, source=source)
        if not all(
            torch.equal(expected_current[name], actual_current[name])
            and torch.equal(expected_action[name], actual_action[name])
            for name in expected_current
        ):
            return False
    return True


def _validate_config(config_path: Path, config: dict[str, Any]) -> None:
    for name in ("authority", "dataset_config", "a7_audit"):
        path = _resolve_recorded_path(config[name])
        if _sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"A8 {name} digest drifted")
    if config.get("frozen_before_a8_packaging_and_outcomes") is not True:
        raise ValueError("A8 was not frozen before packaging and outcomes")
    if config.get("claim_eligible") is not False or config.get("heldout_accessed") is not False:
        raise ValueError("A8 packaging must remain claim-ineligible and heldout-free")
    if _resolve_recorded_path(config["authority"]) == config_path:
        raise ValueError("A8 authority cannot point to the config itself")


def materialize_a8_fusion_bundles(
    *,
    config_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite A8 package root: {output_root}")
    config = _load_json(config_path)
    _validate_config(config_path, config)

    method_config = config["method"]
    fusion = method_config["fusion_weights"]
    expected_method = {
        "future_action_residual_weight": 0.0,
        "independent_baseline_action_adapters": True,
        "method_current_residual_fusion": True,
        "zero_initialize_future_correction_output": False,
    }
    if any(method_config.get(name) != value for name, value in expected_method.items()):
        raise ValueError("A8 method contract drifted")
    expected_weights = {
        "structured": {"current": 0.0, "future": 1.0},
        "xwam": {"current": 1.0, "future": 4.0},
    }
    if fusion != expected_weights:
        raise ValueError("A8 frozen 0/1/4 fusion weights drifted")

    baseline_record = config["baseline_anchor"]
    baseline_path = _resolve_recorded_path(baseline_record["checkpoint"])
    baseline_sha256 = _sha256(baseline_path)
    if baseline_sha256 != baseline_record["checkpoint_sha256"]:
        raise ValueError("A8 baseline checkpoint digest drifted")
    if tuple(baseline_record["frozen_prefixes"]) != BASELINE_PREFIXES:
        raise ValueError("A8 baseline prefix inventory drifted")
    baseline_checkpoint = _load_checkpoint(baseline_path)
    baseline_model = _load_model(baseline_checkpoint)
    if not baseline_model.config.independent_baseline_action_adapters:
        raise ValueError("A8 baseline anchor lacks independent baseline adapters")

    output_root.mkdir(parents=True, exist_ok=False)
    packages: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    for expert_record in config["future_experts"]:
        seed = int(expert_record["seed"])
        if seed in seen_seeds:
            raise ValueError(f"Duplicate A8 future-expert seed: {seed}")
        seen_seeds.add(seed)
        future_path = _resolve_recorded_path(expert_record["checkpoint"])
        future_sha256 = _sha256(future_path)
        if future_sha256 != expert_record["checkpoint_sha256"]:
            raise ValueError(f"A8 future-expert digest drifted for seed {seed}")
        future_checkpoint = _load_checkpoint(future_path)
        if int(future_checkpoint["training_config"]["seed"]) != seed:
            raise ValueError(f"A8 future-expert seed metadata drifted for seed {seed}")
        future_model = _load_model(future_checkpoint)
        if future_model.config.future_action_residual_weight != 0.0:
            raise ValueError("A8 source future expert retains a direct-action residual")
        if future_model.config.method_current_residual_fusion:
            raise ValueError("A8 source future expert must be unfused")
        _assert_compatible_dimensions(future_model.config, baseline_model.config)

        verifier_payload = future_model.config.to_dict()
        verifier_payload.update(
            {
                **expected_method,
                "structured_current_fusion_weight": fusion["structured"]["current"],
                "structured_future_fusion_weight": fusion["structured"]["future"],
                "xwam_current_fusion_weight": fusion["xwam"]["current"],
                "xwam_future_fusion_weight": fusion["xwam"]["future"],
            }
        )
        target_model = DualSourceCoordinationVerifier(
            DualSourceVerifierConfig(**verifier_payload)
        ).eval()
        identity = _copy_partitioned_state(
            target=target_model,
            future=future_model,
            baseline=baseline_model,
        )
        identity["exact_current_and_action_logit_identity"] = _baseline_output_identity(
            baseline_model, target_model
        )
        if not identity["exact_current_and_action_logit_identity"]:
            raise RuntimeError("A8 baseline logits changed during packaging")

        checkpoint = copy.deepcopy(future_checkpoint)
        checkpoint.update(
            {
                "experiment_id": "Learned-CoWAM-v0.3.1-A8-source-reliability-fusion",
                "verifier_config": target_model.config.to_dict(),
                "validation": None,
                "state_dicts": {
                    "world_model": copy.deepcopy(future_checkpoint["state_dicts"]["world_model"]),
                    "dual_source_verifier": copy.deepcopy(target_model.state_dict()),
                },
                "best_current_baseline_epoch": baseline_checkpoint.get(
                    "best_current_baseline_epoch"
                ),
                "best_current_baseline_score": baseline_checkpoint.get(
                    "best_current_baseline_score"
                ),
                "best_action_baseline_epoch": baseline_checkpoint.get("best_action_baseline_epoch"),
                "best_action_baseline_score": baseline_checkpoint.get("best_action_baseline_score"),
                "frozen_baseline_anchor": {
                    "checkpoint": str(baseline_path),
                    "checkpoint_sha256": baseline_sha256,
                    "frozen_prefixes": list(BASELINE_PREFIXES),
                    **identity,
                },
                "source_reliability_fusion": {
                    "config": str(config_path),
                    "config_sha256": _sha256(config_path),
                    "packaging_only_no_parameter_updates": True,
                    "claim_eligible": False,
                    "heldout_accessed": False,
                    "future_expert_checkpoint": str(future_path),
                    "future_expert_checkpoint_sha256": future_sha256,
                    "method_prefixes": list(METHOD_PREFIXES),
                    "baseline_prefixes": list(BASELINE_PREFIXES),
                    "fusion_weights": fusion,
                    "source_future_best_epoch": future_checkpoint.get("best_epoch"),
                    "source_future_best_score": future_checkpoint.get("best_score"),
                },
            }
        )
        checkpoint["input_contracts"] = {
            **checkpoint.get("input_contracts", {}),
            **expected_method,
            "structured_current_fusion_weight": fusion["structured"]["current"],
            "structured_future_fusion_weight": fusion["structured"]["future"],
            "xwam_current_fusion_weight": fusion["xwam"]["current"],
            "xwam_future_fusion_weight": fusion["xwam"]["future"],
        }

        seed_dir = output_root / f"seed-{seed}"
        seed_dir.mkdir()
        checkpoint_path = seed_dir / "learned_cowam_dual_source.pt"
        temporary = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        checkpoint_sha256 = _sha256(checkpoint_path)
        report = {
            "schema_version": "0.1.0",
            "package_id": f"Learned-CoWAM-v0.3.1-A8-seed-{seed}",
            "seed": seed,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "future_expert_checkpoint": str(future_path),
            "future_expert_checkpoint_sha256": future_sha256,
            "baseline_checkpoint": str(baseline_path),
            "baseline_checkpoint_sha256": baseline_sha256,
            "identity": identity,
            "claim_eligible": False,
            "heldout_accessed": False,
            "ok": True,
        }
        report_path = seed_dir / "packaging_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        packages.append({**report, "packaging_report": str(report_path)})

    manifest = {
        "schema_version": "0.1.0",
        "package_id": "Learned-CoWAM-v0.3.1-A8-source-reliability-fusion-packages-v0.1",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "baseline_checkpoint": str(baseline_path),
        "baseline_checkpoint_sha256": baseline_sha256,
        "packages": packages,
        "claim_eligible": False,
        "heldout_accessed": False,
        "ok": bool(packages) and len(packages) == len(config["future_experts"]),
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "manifest": str(manifest_path), "manifest_sha256": _sha256(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    payload = materialize_a8_fusion_bundles(
        config_path=args.config,
        output_root=args.output_root,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
