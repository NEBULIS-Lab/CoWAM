#!/usr/bin/env python3
"""Audit exact X-WAM T5 outputs without loading or changing the generation model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _tensor_summary(torch: Any, tensor: Any) -> dict[str, Any]:
    exact = tensor.detach().contiguous()
    as_float = exact.float().cpu()
    raw_uint16 = exact.view(torch.uint16).cpu().numpy()
    finite = torch.isfinite(as_float)
    finite_values = as_float[finite]
    return {
        "shape": list(exact.shape),
        "dtype": str(exact.dtype),
        "device": str(exact.device),
        "finite_count": int(finite.sum().item()),
        "element_count": int(exact.numel()),
        "all_finite": bool(finite.all().item()),
        "minimum": float(finite_values.min().item()) if finite_values.numel() else None,
        "maximum": float(finite_values.max().item()) if finite_values.numel() else None,
        "mean": float(finite_values.mean().item()) if finite_values.numel() else None,
        "bf16_uint16_sha256": _sha256_bytes(raw_uint16.tobytes()),
        "float32_sha256": _sha256_bytes(as_float.numpy().tobytes()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xwam-root", type=Path, required=True)
    parser.add_argument("--exp-path", type=Path, required=True)
    parser.add_argument("--wan-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("xwam_root", "exp_path", "wan_checkpoint_dir", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(args.xwam_root))

    import torch
    from modules.t5 import T5EncoderModel
    from omegaconf import OmegaConf

    config = OmegaConf.load(args.exp_path / "config.yaml")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("The A17 finiteness audit requires one CUDA device")

    started = time.perf_counter()
    encoder = T5EncoderModel(
        text_len=int(config.text_len),
        dtype=eval(str(config.t5_dtype), {"torch": torch}),
        device=torch.device("cpu"),
        checkpoint_path=str(args.wan_checkpoint_dir / str(config.t5_checkpoint)),
        tokenizer_path=str(args.wan_checkpoint_dir / str(config.t5_tokenizer)),
    )
    encoder.to(device=device, dtype=torch.bfloat16).eval()
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started

    summaries = []
    with torch.inference_mode():
        for _ in range(2):
            run_started = time.perf_counter()
            output = encoder([args.prompt])
            torch.cuda.synchronize(device)
            summary = _tensor_summary(torch, output)
            summary["latency_seconds"] = time.perf_counter() - run_started
            summaries.append(summary)

    report = {
        "schema_version": "cowam_xwam_t5_finiteness_v0.1",
        "recorded_at_unix": time.time(),
        "scope": "development_prompt_t5_only_no_generation_no_heldout",
        "xwam_root": str(args.xwam_root),
        "exp_path": str(args.exp_path),
        "wan_checkpoint_dir": str(args.wan_checkpoint_dir),
        "device": str(device),
        "load_path": "cpu_init_then_bfloat16_device_transfer_matching_a17",
        "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "prompt": args.prompt,
        "load_seconds": load_seconds,
        "runs": summaries,
        "cuda_memory_allocated": int(torch.cuda.memory_allocated(device)),
        "cuda_memory_reserved": int(torch.cuda.memory_reserved(device)),
        "checks": {
            "both_runs_finite": all(item["all_finite"] for item in summaries),
            "repeat_exact_bf16_hash": (
                summaries[0]["bf16_uint16_sha256"]
                == summaries[1]["bf16_uint16_sha256"]
            ),
            "repeat_exact_float32_hash": (
                summaries[0]["float32_sha256"] == summaries[1]["float32_sha256"]
            ),
        },
    }
    report["ok"] = all(report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
