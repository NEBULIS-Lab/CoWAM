#!/usr/bin/env python3
"""Export the audited official LeWorldModel visual encoder as a clean artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModel

from cowam.learned.lewm_encoder import load_official_visual_encoder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lewm-code-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite visual encoder: {output_dir}")
    device = torch.device(args.device)
    encoder = load_official_visual_encoder(
        checkpoint,
        lewm_code_root=args.lewm_code_root,
        device=device,
    )
    output_dir.mkdir(parents=True)
    encoder.save_pretrained(output_dir, safe_serialization=True)
    reloaded = AutoModel.from_pretrained(output_dir).to(device).eval()
    reloaded.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in reloaded.parameters())
    artifacts = {
        path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(output_dir.iterdir())
        if path.is_file()
    }
    report = {
        "schema_version": "0.1.0",
        "experiment_id": "LeWorldModel-clean-visual-encoder-export",
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": _sha256(checkpoint),
        "source_scope": "official_visual_encoder_only",
        "encoder_class": type(reloaded).__name__,
        "hidden_size": int(reloaded.config.hidden_size),
        "parameter_count": parameter_count,
        "requires_grad": any(parameter.requires_grad for parameter in reloaded.parameters()),
        "output_dir": str(output_dir),
        "artifacts": artifacts,
        "ok": bool(
            type(reloaded).__name__ == "ViTModel"
            and int(reloaded.config.hidden_size) == 192
            and parameter_count > 0
        ),
    }
    (output_dir / "cowam_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
