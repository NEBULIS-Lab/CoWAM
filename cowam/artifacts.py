"""Machine-checkable contract for immutable CoWAM experiment run directories."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FORMAL_RUN_CONTRACT_VERSION = "1.0.0"
MEDIA_SUFFIXES = frozenset({".avi", ".gif", ".jpeg", ".jpg", ".mp4", ".png", ".svg", ".webm"})


@dataclass(frozen=True, slots=True)
class ArtifactIssue:
    severity: str
    code: str
    path: str
    message: str


@dataclass(frozen=True, slots=True)
class RunArtifactValidation:
    run_dir: str
    contract_version: str
    status: str
    exit_code: int | None
    metric_file: str | None
    config_files: tuple[str, ...]
    payload_file_count: int
    media_files: tuple[str, ...]
    issues: tuple[ArtifactIssue, ...]

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ok"] = self.ok
        payload["error_count"] = sum(
            issue.severity == "error" for issue in self.issues
        )
        payload["warning_count"] = sum(
            issue.severity == "warning" for issue in self.issues
        )
        return payload


def _read_json(path: Path, issues: list[ArtifactIssue]) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        issues.append(
            ArtifactIssue(
                severity="error",
                code="invalid_json",
                path=str(path),
                message=str(error),
            )
        )
        return None


def _require_file(
    run_dir: Path,
    relative_path: str,
    issues: list[ArtifactIssue],
) -> Path | None:
    path = run_dir / relative_path
    if not path.is_file():
        issues.append(
            ArtifactIssue(
                severity="error",
                code="missing_required_file",
                path=str(path),
                message=f"Formal run requires {relative_path}",
            )
        )
        return None
    if path.stat().st_size == 0:
        issues.append(
            ArtifactIssue(
                severity="error",
                code="empty_required_file",
                path=str(path),
                message=f"Required artifact {relative_path} is empty",
            )
        )
    return path


def _parse_exit_code(path: Path | None, issues: list[ArtifactIssue]) -> int | None:
    if path is None:
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeDecodeError, ValueError) as error:
        issues.append(
            ArtifactIssue(
                severity="error",
                code="invalid_exit_code",
                path=str(path),
                message=str(error),
            )
        )
        return None


def _validate_meta(path: Path | None, issues: list[ArtifactIssue]) -> None:
    if path is None:
        return
    payload = _read_json(path, issues)
    if not isinstance(payload, dict):
        return
    for field in ("run_id", "name", "created_utc", "command", "seeds", "git"):
        if field not in payload:
            issues.append(
                ArtifactIssue(
                    severity="error",
                    code="missing_meta_field",
                    path=str(path),
                    message=f"meta.json is missing {field!r}",
                )
            )
    git = payload.get("git")
    if isinstance(git, dict) and git.get("commit") in {None, "", "HEAD"}:
        issues.append(
            ArtifactIssue(
                severity="warning",
                code="unresolved_git_revision",
                path=str(path),
                message="Run metadata does not contain a resolved CoWAM commit hash",
            )
        )


def _relative_files(root: Path, paths: list[Path]) -> tuple[str, ...]:
    return tuple(sorted(str(path.relative_to(root)) for path in paths))


def validate_formal_run(
    run_dir: Path | str,
    *,
    require_payload: bool = False,
    require_media: bool = False,
) -> RunArtifactValidation:
    """Validate one runpack against the CoWAM formal-run contract."""
    root = Path(run_dir).expanduser().resolve()
    issues: list[ArtifactIssue] = []
    if not root.is_dir():
        issues.append(
            ArtifactIssue(
                severity="error",
                code="missing_run_directory",
                path=str(root),
                message="Run directory does not exist",
            )
        )
        return RunArtifactValidation(
            run_dir=str(root),
            contract_version=FORMAL_RUN_CONTRACT_VERSION,
            status="missing",
            exit_code=None,
            metric_file=None,
            config_files=(),
            payload_file_count=0,
            media_files=(),
            issues=tuple(issues),
        )

    meta_path = _require_file(root, "meta.json", issues)
    _validate_meta(meta_path, issues)
    _require_file(root, "run.sh", issues)
    _require_file(root, "notes.md", issues)
    exit_code = _parse_exit_code(_require_file(root, "exit_code", issues), issues)

    config_paths = sorted(
        path
        for path in root.glob("config.*")
        if path.is_file() and not path.name.endswith(".tmp")
    )
    if not config_paths:
        issues.append(
            ArtifactIssue(
                severity="error",
                code="missing_config",
                path=str(root),
                message="Formal run requires an immutable config.* copy",
            )
        )

    metric_paths = [
        path for name in ("metrics.json", "results.json") if (path := root / name).is_file()
    ]
    metric_file = str(metric_paths[0].relative_to(root)) if metric_paths else None
    if exit_code == 0:
        if not metric_paths:
            issues.append(
                ArtifactIssue(
                    severity="error",
                    code="missing_metrics",
                    path=str(root),
                    message="Successful formal run requires metrics.json or results.json",
                )
            )
        for path in metric_paths:
            _read_json(path, issues)
        for name in ("env_meta.json", "env_pip_freeze.txt", "env_nvidia_smi.txt"):
            _require_file(root, name, issues)
    elif exit_code is not None and not metric_paths:
        issues.append(
            ArtifactIssue(
                severity="warning",
                code="failed_run_without_metrics",
                path=str(root),
                message="Failed or interrupted run has no machine-readable partial metrics",
            )
        )

    artifact_root = root / "artifacts"
    payload_files = sorted(path for path in artifact_root.rglob("*") if path.is_file())
    if require_payload and not payload_files:
        issues.append(
            ArtifactIssue(
                severity="error",
                code="missing_evidence_payload",
                path=str(artifact_root),
                message="This run profile requires a non-empty artifacts/ payload",
            )
        )
    elif exit_code == 0 and not payload_files:
        issues.append(
            ArtifactIssue(
                severity="warning",
                code="missing_evidence_payload",
                path=str(artifact_root),
                message="Successful run has metrics but no artifacts/ payload",
            )
        )

    media_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES
    )
    if require_media and not media_paths:
        issues.append(
            ArtifactIssue(
                severity="error",
                code="missing_media",
                path=str(root),
                message="This run profile requires at least one image, SVG, or video",
            )
        )

    if not (root / "run.log").is_file():
        issues.append(
            ArtifactIssue(
                severity="warning",
                code="missing_run_log",
                path=str(root / "run.log"),
                message="No combined stdout/stderr log was retained",
            )
        )

    status = "success" if exit_code == 0 else "failed" if exit_code is not None else "unknown"
    return RunArtifactValidation(
        run_dir=str(root),
        contract_version=FORMAL_RUN_CONTRACT_VERSION,
        status=status,
        exit_code=exit_code,
        metric_file=metric_file,
        config_files=_relative_files(root, config_paths),
        payload_file_count=len(payload_files),
        media_files=_relative_files(root, media_paths),
        issues=tuple(issues),
    )
