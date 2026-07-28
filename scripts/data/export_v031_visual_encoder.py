#!/usr/bin/env python3
"""Export the exact LeWM visual encoder as an immutable HF model directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from cowam.learned.lewm_encoder import load_official_visual_encoder

EXPORT_SCHEMA_VERSION = "0.3.1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_v031_visual_encoder_export(
    output_dir: Path, *, checkpoint: Path
) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()
    manifest_path = output_dir / "cowam_visual_encoder_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = {
        "schema": manifest.get("schema_version") == EXPORT_SCHEMA_VERSION,
        "source_checkpoint": manifest.get("source_checkpoint") == str(checkpoint),
        "source_checkpoint_sha256": manifest.get("source_checkpoint_sha256")
        == _sha256(checkpoint),
        "encoder_frozen": manifest.get("encoder_frozen") is True,
        "files": bool(manifest.get("files")),
    }
    for relative, expected in manifest.get("files", {}).items():
        path = output_dir / relative
        checks[f"file:{relative}"] = path.is_file() and _sha256(path) == expected
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"Visual encoder export failed validation: {failed}")
    return {**manifest, "validation_checks": checks, "ok": True}


def export_v031_visual_encoder(
    *, checkpoint: Path, lewm_code_root: Path, output_dir: Path
) -> dict[str, Any]:
    checkpoint = checkpoint.expanduser().resolve()
    lewm_code_root = lewm_code_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        return validate_v031_visual_encoder_export(output_dir, checkpoint=checkpoint)
    output_dir.mkdir(parents=True)
    try:
        encoder = load_official_visual_encoder(
            checkpoint,
            lewm_code_root=lewm_code_root,
            device=torch.device("cpu"),
        )
        if not hasattr(encoder, "save_pretrained"):
            raise TypeError("Official LeWM encoder does not implement save_pretrained")
        encoder.save_pretrained(output_dir, safe_serialization=True)
        files = {
            path.relative_to(output_dir).as_posix(): _sha256(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file()
        }
        if "config.json" not in files or not any(
            name.endswith((".safetensors", ".bin")) for name in files
        ):
            raise ValueError("Exported encoder lacks config or model weights")
        payload = {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "export_id": "Learned-CoWAM-v031-frozen-visual-encoder",
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": _sha256(checkpoint),
            "lewm_code_root": str(lewm_code_root),
            "encoder_class": type(encoder).__name__,
            "encoder_name_or_path": str(
                getattr(getattr(encoder, "config", None), "_name_or_path", "")
            ),
            "encoder_frozen": True,
            "files": files,
            "ok": True,
        }
        (output_dir / "cowam_visual_encoder_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        if output_dir.exists() and not any(output_dir.iterdir()):
            output_dir.rmdir()
        raise
    return validate_v031_visual_encoder_export(output_dir, checkpoint=checkpoint)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lewm-code-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    payload = export_v031_visual_encoder(
        checkpoint=args.checkpoint,
        lewm_code_root=args.lewm_code_root,
        output_dir=args.output_dir,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
