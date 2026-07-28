import json
from pathlib import Path

from cowam.artifacts import validate_formal_run


def _write_complete_run(path: Path) -> None:
    path.mkdir()
    (path / "meta.json").write_text(
        json.dumps(
            {
                "run_id": "20260722_000000",
                "name": "test",
                "created_utc": "2026-07-22 00:00:00 UTC",
                "command": "python test.py",
                "seeds": [1],
                "git": {"commit": "abc123"},
            }
        )
    )
    (path / "config.json").write_text("{}\n")
    (path / "run.sh").write_text("#!/bin/sh\nexit 0\n")
    (path / "notes.md").write_text("# Notes\n")
    (path / "exit_code").write_text("0\n")
    (path / "metrics.json").write_text('{"ok": true}\n')
    (path / "env_meta.json").write_text("{}\n")
    (path / "env_pip_freeze.txt").write_text("numpy==2.0\n")
    (path / "env_nvidia_smi.txt").write_text("GPU\n")
    (path / "run.log").write_text("done\n")
    (path / "artifacts").mkdir()
    (path / "artifacts" / "summary.json").write_text("{}\n")


def test_complete_successful_run_passes_contract(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_complete_run(run_dir)

    result = validate_formal_run(run_dir, require_payload=True)

    assert result.ok
    assert result.status == "success"
    assert result.payload_file_count == 1
    assert result.to_dict()["error_count"] == 0


def test_successful_run_without_metrics_fails(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_complete_run(run_dir)
    (run_dir / "metrics.json").unlink()

    result = validate_formal_run(run_dir)

    assert not result.ok
    assert any(issue.code == "missing_metrics" for issue in result.issues)


def test_media_requirement_is_explicit(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_complete_run(run_dir)
    assert validate_formal_run(run_dir).ok

    strict = validate_formal_run(run_dir, require_media=True)
    assert not strict.ok
    assert any(issue.code == "missing_media" for issue in strict.issues)

    (run_dir / "artifacts" / "preview.svg").write_text("<svg/>\n")
    assert validate_formal_run(run_dir, require_media=True).ok


def test_failed_run_retains_minimal_contract(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_complete_run(run_dir)
    (run_dir / "exit_code").write_text("1\n")
    (run_dir / "metrics.json").unlink()

    result = validate_formal_run(run_dir)

    assert result.ok
    assert result.status == "failed"
    assert any(issue.code == "failed_run_without_metrics" for issue in result.issues)
