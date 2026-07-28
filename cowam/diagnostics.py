"""Static resource and action-contract diagnostics for a CoWAM workstation."""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class CheckResult:
    check_id: str
    ok: bool
    required: bool
    detail: str
    path: str | None = None


def _expanded_path(value: str) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(value)))


def _check_resource(spec: Mapping[str, Any]) -> CheckResult:
    check_id = str(spec["id"])
    required = bool(spec.get("required", True))
    path = _expanded_path(str(spec["path"]))
    kind = str(spec.get("kind", "file"))
    unresolved = "$" in str(path)
    if unresolved:
        return CheckResult(
            check_id,
            False,
            required,
            "path contains an unresolved environment variable",
            str(path),
        )

    if kind == "file":
        ok = path.is_file()
        detail = "file exists" if ok else "file is missing"
    elif kind == "directory":
        ok = path.is_dir()
        detail = "directory exists" if ok else "directory is missing"
    elif kind == "executable":
        ok = path.is_file() and bool(path.stat().st_mode & stat.S_IXUSR)
        detail = "executable exists" if ok else "executable is missing or not executable"
    else:
        return CheckResult(check_id, False, required, f"unknown resource kind {kind!r}", str(path))

    minimum = int(spec.get("min_size_bytes", 0))
    if ok and minimum:
        size = path.stat().st_size
        ok = size >= minimum
        detail = f"size={size} bytes; required>={minimum}"
    return CheckResult(check_id, ok, required, detail, str(path))


def _check_action_stats(spec: Mapping[str, Any]) -> CheckResult:
    path = _expanded_path(str(spec["path"]))
    expected = int(spec["expected_action_dim"])
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        action_default = payload["action"]["default"]
        state_default = payload["state"]["default"]
        action_dim = len(action_default["global_min"])
        state_dim = len(state_default["global_min"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return CheckResult(
            "fastwam_action_stats",
            False,
            True,
            f"cannot parse stats: {exc}",
            str(path),
        )
    ok = action_dim == expected and state_dim == expected
    return CheckResult(
        "fastwam_action_stats",
        ok,
        True,
        f"action_dim={action_dim}, state_dim={state_dim}, expected={expected}",
        str(path),
    )


def _check_pilot_tasks(spec: Mapping[str, Any]) -> CheckResult:
    root = _expanded_path(str(spec["root"]))
    names = [str(name) for name in spec.get("names", ())]
    missing = [name for name in names if not (root / f"{name}.py").is_file()]
    ok = not missing
    detail = f"{len(names) - len(missing)}/{len(names)} task modules found"
    if missing:
        detail += f"; missing={','.join(missing)}"
    return CheckResult("pilot_task_modules", ok, True, detail, str(root))


def _check_python_environment(spec: Mapping[str, Any]) -> CheckResult:
    check_id = str(spec["id"])
    required = bool(spec.get("required", True))
    python = _expanded_path(str(spec["python"]))
    modules = [str(module) for module in spec.get("modules", ())]
    if not python.is_file():
        return CheckResult(check_id, False, required, "Python executable is missing", str(python))
    probe = (
        "import importlib.util,json,sys; "
        "missing=[m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]; "
        "print(json.dumps(missing)); raise SystemExit(bool(missing))"
    )
    try:
        completed = subprocess.run(
            [str(python), "-c", probe, *modules],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CheckResult(check_id, False, required, f"module probe failed: {exc}", str(python))
    try:
        missing = json.loads(completed.stdout.strip() or "[]")
    except json.JSONDecodeError:
        missing = modules
    ok = completed.returncode == 0 and not missing
    detail = f"{len(modules) - len(missing)}/{len(modules)} modules found"
    if missing:
        detail += f"; missing={','.join(missing)}"
    return CheckResult(check_id, ok, required, detail, str(python))


def run_diagnostics(config: Mapping[str, Any]) -> list[CheckResult]:
    results = [_check_resource(spec) for spec in config.get("resources", ())]
    if "action_stats" in config:
        results.append(_check_action_stats(config["action_stats"]))
    if "pilot_tasks" in config:
        results.append(_check_pilot_tasks(config["pilot_tasks"]))
    results.extend(
        _check_python_environment(spec) for spec in config.get("python_environments", ())
    )
    return results


def _render_text(results: Sequence[CheckResult]) -> str:
    lines = []
    for result in results:
        status = "OK" if result.ok else ("MISSING" if result.required else "OPTIONAL-MISSING")
        lines.append(f"[{status:16}] {result.check_id}: {result.detail}")
    required = [result for result in results if result.required]
    passed = sum(result.ok for result in required)
    lines.append(f"Required checks: {passed}/{len(required)} passed")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--write-report", type=Path)
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results = run_diagnostics(config)
    payload = {
        "schema_version": str(config.get("schema_version", "unknown")),
        "ok": all(result.ok for result in results if result.required),
        "checks": [asdict(result) for result in results],
    }
    if args.write_report:
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2) if args.as_json else _render_text(results))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
