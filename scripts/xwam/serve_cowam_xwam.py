#!/usr/bin/env python3
"""Serve full X-WAM action/RGB/depth futures from one persistent GPU process."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from cowam.xwam_runtime import (  # noqa: E402
    XWAM_RPC_SCHEMA_VERSION,
    XWAMGeneratedSample,
    split_tiled_rgbd,
)


def _write_status(path: Path, **payload: Any) -> None:
    body = {
        "schema_version": XWAM_RPC_SCHEMA_VERSION,
        "updated_unix": time.time(),
        **payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _reserve_cuda_memory(
    torch: Any,
    *,
    device: str,
    requested_mib: int,
    chunk_mib: int = 1024,
) -> tuple[list[Any], dict[str, Any]]:
    if requested_mib < 0 or chunk_mib <= 0:
        raise ValueError("CUDA reservation sizes must be non-negative/positive")
    reservation: list[Any] = []
    remaining_mib = requested_mib
    try:
        while remaining_mib > 0:
            current_mib = min(chunk_mib, remaining_mib)
            reservation.append(
                torch.empty(
                    current_mib * 1024 * 1024,
                    dtype=torch.uint8,
                    device=device,
                )
            )
            remaining_mib -= current_mib
    except Exception:
        reservation.clear()
        gc.collect()
        torch.cuda.empty_cache()
        raise
    allocated_bytes = sum(
        int(tensor.numel()) * int(tensor.element_size()) for tensor in reservation
    )
    return reservation, {
        "enabled": requested_mib > 0,
        "requested_mib": requested_mib,
        "chunk_mib": chunk_mib,
        "chunk_count": len(reservation),
        "allocated_bytes": allocated_bytes,
        "released_before_model_to": False,
    }


def _release_cuda_memory_reservation(
    torch: Any,
    reservation: list[Any],
    *,
    device: str,
    status: dict[str, Any],
) -> None:
    released_bytes = sum(
        int(tensor.numel()) * int(tensor.element_size()) for tensor in reservation
    )
    reservation.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    status.update(
        {
            "released_bytes": released_bytes,
            "released_before_model_to": True,
            "active_chunk_count_after_release": len(reservation),
        }
    )


def _load_model(
    args: argparse.Namespace,
) -> tuple[Any, Any, tuple[np.ndarray, ...], dict[str, Any]]:
    sys.path.insert(0, str(args.xwam_root))
    import torch
    from evaluation.policy_server import build_statistics
    from lightning import seed_everything
    from omegaconf import OmegaConf
    from runners.xwam_runner import XWAMRunner

    config = OmegaConf.load(args.exp_path / "config.yaml")
    config.sample_steps = args.denoise_steps
    config.use_decoupled_inference = args.action_denoise_steps > 0
    config.action_denoise_steps = args.action_denoise_steps
    config.action_num = config.dataset.frame_skip // config.dataset.action_skip
    config.wan_checkpoint_dir = str(args.wan_checkpoint_dir)
    seed_everything(int(config.seed), workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    reservation, reservation_status = _reserve_cuda_memory(
        torch,
        device=args.device,
        requested_mib=args.startup_reservation_mib,
    )
    args.startup_reservation_status = reservation_status
    if reservation:
        _write_status(
            args.status,
            state="loading_reserved",
            endpoint=args.endpoint,
            device=args.device,
            startup_reservation=reservation_status,
        )
    model = XWAMRunner(config=config, run_depth=True)
    if reservation:
        _release_cuda_memory_reservation(
            torch,
            reservation,
            device=args.device,
            status=reservation_status,
        )
    if args.text_encoder_device is None:
        model.to(device=args.device, dtype=torch.bfloat16)
    else:
        model.model.to(device=args.device, dtype=torch.bfloat16)
        model.vae.to(device=args.device, dtype=torch.bfloat16)
        model._device = torch.device(args.device)
        model._dtype = torch.bfloat16
    checkpoint_path = (
        args.exp_path
        / "checkpoints"
        / f"{args.steps}.ckpt"
        / "checkpoint"
        / "mp_rank_00_model_states.pt"
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["module"], strict=True)
    del checkpoint
    gc.collect()
    if args.text_encoder_device is not None:
        output_device = torch.device(args.device)
        encoder = model.text_encoder.to(
            device=args.text_encoder_device,
            dtype=torch.bfloat16,
        )

        class TextEncoderDeviceBridge(torch.nn.Module):
            def __init__(self, wrapped: torch.nn.Module) -> None:
                super().__init__()
                self.wrapped = wrapped

            def forward(self, texts: list[str]) -> Any:
                return self.wrapped(texts).to(device=output_device)

        model.text_encoder = TextEncoderDeviceBridge(encoder)
    model.eval()
    if args.compile:
        model.model = torch.compile(model.model)
    statistics = build_statistics(config)
    return model, config, statistics, reservation_status


def _cuda_memory_snapshot(torch: Any) -> list[dict[str, Any]]:
    return [
        {
            "visible_device_index": index,
            "name": torch.cuda.get_device_name(index),
            "allocated": int(torch.cuda.memory_allocated(index)),
            "reserved": int(torch.cuda.memory_reserved(index)),
            "peak_allocated": int(torch.cuda.max_memory_allocated(index)),
            "peak_reserved": int(torch.cuda.max_memory_reserved(index)),
        }
        for index in range(torch.cuda.device_count())
    ]


def _preprocess_video(video: np.ndarray, config: Any, device: str) -> Any:
    import torch
    from einops import rearrange
    from evaluation.policy_server import resize_and_center_crop_tensor

    tensor = torch.from_numpy(np.asarray(video, dtype=np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    tensor = rearrange(tensor.unsqueeze(0), "b v h w c -> b v c h w")
    return resize_and_center_crop_tensor(
        tensor, list(config.dataset.video_size), 0.95
    )


def _generate_samples(
    model: Any,
    config: Any,
    statistics: tuple[np.ndarray, ...],
    request: dict[str, Any],
    *,
    device: str,
) -> list[dict[str, Any]]:
    import torch

    if request.get("early_stop") is not False or request.get("run_depth") is not True:
        raise ValueError("CoWAM X-WAM requests require early_stop=False and run_depth=True")
    video = np.ascontiguousarray(request["video"], dtype=np.float32)
    proprio_raw = np.asarray(request["proprio"], dtype=np.float64)
    if video.ndim != 4 or video.shape[0] != 3 or video.shape[-1] != 3:
        raise ValueError("X-WAM request video must have shape [3,H,W,3]")
    if proprio_raw.shape != (16,):
        raise ValueError("X-WAM request proprio must have shape [16]")
    if not np.isfinite(video).all() or not np.isfinite(proprio_raw).all():
        raise ValueError("X-WAM request contains non-finite inputs")
    prompt = str(request["prompt"])
    if not prompt.strip():
        raise ValueError("X-WAM request prompt must not be empty")
    seeds = tuple(int(seed) for seed in request["seeds"])
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        raise ValueError("X-WAM request seeds must be unique and non-negative")

    state_q01, state_q99, action_q01, action_q99, has_right_arm = statistics
    if not has_right_arm:
        raise RuntimeError("CoWAM requires the released dual-arm RoboTwin statistics")
    proprio_norm = 2.0 * (proprio_raw - state_q01) / (state_q99 - state_q01) - 1.0
    proprio = torch.from_numpy(proprio_norm.astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )[None]
    rgb = _preprocess_video(video, config, device)
    samples = []
    for seed in seeds:
        with torch.inference_mode():
            tiled, actions, predicted_proprios, _ = model.generate(
                rgb,
                proprio,
                [prompt],
                seeds=[seed],
                early_stop=False,
                cfg=float(request.get("cfg", 0.0)),
                run_depth=True,
            )
        relative_actions = actions[0].float().cpu().numpy()
        predicted = predicted_proprios[0].float().cpu().numpy()
        relative_actions = (
            (relative_actions[:, : len(action_q01)] + 1.0)
            / 2.0
            * (action_q99 - action_q01)
            + action_q01
        ).astype(np.float32)
        predicted = (
            (predicted + 1.0) / 2.0 * (state_q99 - state_q01) + state_q01
        ).astype(np.float32)
        rgb_futures, depth_futures = split_tiled_rgbd(tiled)
        sample = XWAMGeneratedSample(
            generation_seed=seed,
            relative_actions=np.ascontiguousarray(relative_actions),
            predicted_proprios=np.ascontiguousarray(predicted),
            rgb_futures=rgb_futures,
            depth_futures=depth_futures,
        )
        samples.append(sample.to_payload())
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xwam-root", type=Path, required=True)
    parser.add_argument("--exp-path", type=Path, required=True)
    parser.add_argument("--wan-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:10091")
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--steps", default="last")
    parser.add_argument("--denoise-steps", type=int, default=50)
    parser.add_argument("--action-denoise-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--text-encoder-device",
        default=None,
        help="Optional second device for T5; BF16 embeddings are copied to --device.",
    )
    parser.add_argument(
        "--startup-reservation-mib",
        type=int,
        default=0,
        help=(
            "Temporarily reserve CUDA memory while the CPU model is constructed, "
            "then release it immediately before model.to()."
        ),
    )
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    for name in ("xwam_root", "exp_path", "wan_checkpoint_dir", "status"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.denoise_steps <= 0 or args.action_denoise_steps < 0:
        raise ValueError("Denoising step counts must be positive/non-negative")
    if args.startup_reservation_mib < 0:
        raise ValueError("Startup reservation must be non-negative")
    if args.startup_reservation_mib and args.text_encoder_device is not None:
        raise ValueError("Startup reservation is supported only for full-device runtime")
    if args.startup_reservation_mib and not str(args.device).startswith("cuda"):
        raise ValueError("Startup reservation requires a CUDA device")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    _write_status(args.status, state="loading", endpoint=args.endpoint)
    try:
        model, config, statistics, startup_reservation = _load_model(args)
    except Exception as error:
        _write_status(
            args.status,
            state="load_failed",
            endpoint=args.endpoint,
            startup_reservation=getattr(
                args, "startup_reservation_status", None
            ),
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise

    import torch
    import zmq

    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(args.endpoint)
    runtime_status = {
        "endpoint": args.endpoint,
        "device": args.device,
        "text_encoder_device": args.text_encoder_device or args.device,
        "split_device_runtime": args.text_encoder_device is not None,
        "denoise_steps": args.denoise_steps,
        "action_denoise_steps": args.action_denoise_steps,
        "frame_num": int(config.frame_num),
        "action_num": int(config.action_num),
        "startup_reservation": startup_reservation,
    }
    _write_status(
        args.status,
        state="ready",
        request_count=0,
        **runtime_status,
        cuda_memory_allocated=int(torch.cuda.memory_allocated()),
        cuda_memory_by_visible_device=_cuda_memory_snapshot(torch),
    )
    request_count = 0
    while True:
        request = pickle.loads(socket.recv())
        started = time.perf_counter()
        try:
            if request.get("schema_version") != XWAM_RPC_SCHEMA_VERSION:
                raise ValueError("Incompatible X-WAM RPC schema")
            operation = request.get("operation")
            if operation == "health":
                response = {
                    "schema_version": XWAM_RPC_SCHEMA_VERSION,
                    "ok": True,
                    "state": "ready",
                    "request_count": request_count,
                }
            elif operation == "generate":
                samples = _generate_samples(
                    model, config, statistics, request, device=args.device
                )
                request_count += 1
                response = {
                    "schema_version": XWAM_RPC_SCHEMA_VERSION,
                    "ok": True,
                    "samples": samples,
                    "latency_seconds": time.perf_counter() - started,
                }
                _write_status(
                    args.status,
                    state="ready",
                    request_count=request_count,
                    last_request_seconds=response["latency_seconds"],
                    **runtime_status,
                    cuda_memory_allocated=int(torch.cuda.memory_allocated()),
                    cuda_memory_reserved=int(torch.cuda.memory_reserved()),
                    cuda_memory_by_visible_device=_cuda_memory_snapshot(torch),
                )
            else:
                raise ValueError(f"Unsupported X-WAM operation: {operation!r}")
        except Exception as error:
            response = {
                "schema_version": XWAM_RPC_SCHEMA_VERSION,
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            _write_status(
                args.status,
                state="request_failed",
                request_count=request_count,
                **runtime_status,
                error=response["error"],
            )
        socket.send(pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL))


if __name__ == "__main__":
    raise SystemExit(main())
