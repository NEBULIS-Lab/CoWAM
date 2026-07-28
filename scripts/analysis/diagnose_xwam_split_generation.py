#!/usr/bin/env python3
"""Locate the first non-finite stage in one fixed split-device X-WAM request."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.xwam import serve_cowam_xwam as server  # noqa: E402


def _tensor_summary(torch: Any, tensor: Any, *, magnitude: bool) -> dict[str, Any]:
    if not torch.is_tensor(tensor):
        return {"tensor": False, "type": type(tensor).__name__}
    finite = torch.isfinite(tensor)
    all_finite = bool(finite.all().item())
    summary = {
        "tensor": True,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "all_finite": all_finite,
    }
    if not all_finite:
        summary["finite_count"] = int(finite.sum().item())
        summary["element_count"] = int(tensor.numel())
    if magnitude and all_finite and tensor.numel():
        summary["maximum_absolute"] = float(tensor.float().abs().amax().item())
    return summary


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xwam-root", type=Path, required=True)
    parser.add_argument("--exp-path", type=Path, required=True)
    parser.add_argument("--wan-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--request-arrays", type=Path, required=True)
    parser.add_argument("--request-manifest", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-encoder-device", default="cuda:1")
    parser.add_argument("--generation-seed", type=int, default=20260723)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()
    for name in (
        "xwam_root",
        "exp_path",
        "wan_checkpoint_dir",
        "request_arrays",
        "request_manifest",
        "output",
        "status",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch

    manifest = json.loads(args.request_manifest.read_text(encoding="utf-8"))
    if manifest.get("scope") != "development_parity_input_no_generation_no_heldout":
        raise ValueError("The split diagnostic accepts only the fixed development request")
    with np.load(args.request_arrays, allow_pickle=False) as payload:
        video = np.ascontiguousarray(payload["video"], dtype=np.float32)
        proprio = np.ascontiguousarray(payload["proprio"], dtype=np.float64)

    load_args = Namespace(
        xwam_root=args.xwam_root,
        exp_path=args.exp_path,
        wan_checkpoint_dir=args.wan_checkpoint_dir,
        denoise_steps=50,
        action_denoise_steps=10,
        startup_reservation_mib=0,
        device=args.device,
        text_encoder_device=args.text_encoder_device,
        status=args.status,
        endpoint="inproc://a22-split-generation-diagnostic",
        steps="last",
        compile=False,
    )
    report: dict[str, Any] = {
        "schema_version": "cowam_xwam_split_generation_diagnostic_v0.1",
        "recorded_at_unix": time.time(),
        "scope": "one_development_request_instrumentation_no_heldout",
        "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": args.device,
        "text_encoder_device": args.text_encoder_device,
        "request_manifest": str(args.request_manifest),
        "generation_seed": args.generation_seed,
        "model_calls": [],
        "text_encoder_outputs": [],
        "runner_outputs": [],
    }

    try:
        loaded_at = time.perf_counter()
        model, config, statistics, reservation = server._load_model(load_args)
        torch.cuda.synchronize(args.device)
        torch.cuda.synchronize(args.text_encoder_device)
        report["load_seconds"] = time.perf_counter() - loaded_at
        report["startup_reservation"] = reservation
        report["cuda_memory_after_load"] = server._cuda_memory_snapshot(torch)

        def text_hook(_module: Any, _inputs: Any, output: Any) -> None:
            report["text_encoder_outputs"].append(
                _tensor_summary(torch, output, magnitude=True)
            )

        call_state = {"index": 0}

        def model_pre_hook(
            _module: Any,
            _args: Any,
            kwargs: dict[str, Any],
        ) -> None:
            row = {
                "call": call_state["index"],
                "inputs": {
                    name: _tensor_summary(
                        torch,
                        kwargs.get(name),
                        magnitude=name in {"context", "actions", "proprios"},
                    )
                    for name in ("x", "context", "actions", "proprios")
                },
            }
            report["model_calls"].append(row)

        def model_post_hook(
            _module: Any,
            _args: Any,
            _kwargs: dict[str, Any],
            output: Any,
        ) -> None:
            names = (
                "video_velocity",
                "action_velocity",
                "proprio_velocity",
                "depth_velocity",
            )
            values = output if isinstance(output, tuple) else (output,)
            report["model_calls"][-1]["outputs"] = {
                name: _tensor_summary(
                    torch,
                    value,
                    magnitude=name in {"action_velocity", "proprio_velocity"},
                )
                for name, value in zip(names, values, strict=False)
            }
            call_state["index"] += 1

        model.text_encoder.register_forward_hook(text_hook)
        model.model.register_forward_pre_hook(model_pre_hook, with_kwargs=True)
        model.model.register_forward_hook(model_post_hook, with_kwargs=True)

        original_forward = model.forward

        def audited_forward(*forward_args: Any, **forward_kwargs: Any) -> Any:
            output = original_forward(*forward_args, **forward_kwargs)
            names = ("video_latent", "actions", "proprios", "depth_latent")
            report["runner_outputs"].append(
                {
                    name: _tensor_summary(
                        torch,
                        value,
                        magnitude=name in {"actions", "proprios"},
                    )
                    for name, value in zip(names, output, strict=False)
                }
            )
            return output

        model.forward = audited_forward
        request = {
            "video": video,
            "proprio": proprio,
            "prompt": str(manifest["prompt"]),
            "seeds": (args.generation_seed,),
            "early_stop": False,
            "run_depth": True,
            "cfg": 0.0,
        }
        generated_at = time.perf_counter()
        samples = server._generate_samples(
            model,
            config,
            statistics,
            request,
            device=args.device,
        )
        report["generation_seconds"] = time.perf_counter() - generated_at
        report["sample_count"] = len(samples)
        report["generation_error"] = None
    except Exception as error:
        report["generation_error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    finally:
        first_nonfinite = None
        for row in report["model_calls"]:
            for direction in ("inputs", "outputs"):
                for name, summary in row.get(direction, {}).items():
                    if summary.get("tensor") and not summary.get("all_finite", True):
                        first_nonfinite = {
                            "call": row["call"],
                            "direction": direction,
                            "name": name,
                            "summary": summary,
                        }
                        break
                if first_nonfinite is not None:
                    break
            if first_nonfinite is not None:
                break
        report["first_nonfinite_model_stage"] = first_nonfinite
        report["model_call_count"] = len(report["model_calls"])
        report["heldout_accessed"] = False
        report["scientific_runtime_authorized"] = False
        report["a19_or_a20_modified"] = False
        report["diagnostic_completed"] = bool(
            report["text_encoder_outputs"] and report["model_calls"]
        )
        report["ok"] = report["diagnostic_completed"]
        _write_json(args.output, report)
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
