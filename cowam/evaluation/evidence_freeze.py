"""Integrity helpers for the final evidence-freeze manifest."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

_CHECKSUM_LINE = re.compile(r"^(?P<sha>[0-9a-f]{64})  (?P<name>[^/]+)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path, *, root: Path | None = None) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": (
            str(resolved.relative_to(root.expanduser().resolve()))
            if root is not None
            else str(resolved)
        ),
        "sha256": sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }

def tree_artifacts(root: Path) -> list[dict[str, Any]]:
    resolved = root.expanduser().resolve()
    if not resolved.is_dir():
        raise NotADirectoryError(resolved)
    return [
        artifact_record(path, root=resolved)
        for path in sorted(candidate for candidate in resolved.rglob("*") if candidate.is_file())
    ]


def verify_flat_checksum_manifest(path: Path) -> dict[str, Any]:
    """Verify a checksum file covers every peer file in one flat directory."""
    manifest = path.expanduser().resolve()
    directory = manifest.parent
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = _CHECKSUM_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"Malformed checksum line: {line!r}")
        name = match.group("name")
        target = directory / name
        if not target.is_file():
            raise FileNotFoundError(target)
        observed = sha256_file(target)
        if observed != match.group("sha"):
            raise ValueError(f"Checksum mismatch: {target}")
        rows.append(
            {
                "name": name,
                "sha256": observed,
                "size_bytes": target.stat().st_size,
            }
        )
    names = [row["name"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("Checksum manifest contains duplicate names")
    expected = sorted(
        target.name
        for target in directory.iterdir()
        if target.is_file() and target != manifest
    )
    if sorted(names) != expected:
        raise ValueError("Checksum manifest does not cover the flat directory")
    return {
        "directory": str(directory),
        "file_count": len(rows),
        "files": rows,
        "manifest_sha256": sha256_file(manifest),
        "flat": all("/" not in name for name in names),
        "ok": True,
    }
