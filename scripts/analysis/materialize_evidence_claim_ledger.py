#!/usr/bin/env python3
"""Materialize the final evidence-bounded Learned-CoWAM claim ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cowam.evaluation.claim_ledger import derive_claim_ledger
from cowam.evidence_consolidation import validate_finite_report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Evidence Consolidation Claim Ledger",
        "",
        "| Claim | Final status |",
        "|---|---|",
    ]
    for claim_id in ("EC1", "EC2", "EC3", "EC4", "EC5"):
        lines.append(
            f"| {claim_id} | `{payload['claims'][claim_id]['status']}` |"
        )
    lines.extend(
        [
            "",
            "## Freeze decision",
            "",
            f"- Framework can freeze: "
            f"**{payload['freeze_decision']['framework_can_freeze']}**",
            f"- EC-R3/R4 authorized: "
            f"**{payload['freeze_decision']['ec_r3_r4_authorized']}**",
            "- Broad scale experiments authorized: **False**",
            "- Task-transfer, natural-success superiority, and cross-pool "
            "FastWAM/X-WAM quality claims remain excluded.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--runtime-report", type=Path, required=True)
    parser.add_argument("--funnel-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.report.expanduser().resolve()
    markdown_path = args.markdown.expanduser().resolve()
    if report_path.exists() or markdown_path.exists():
        raise FileExistsError("Refusing to overwrite the final claim ledger")
    input_paths = {
        "ranking": args.ranking_report.expanduser().resolve(),
        "runtime": args.runtime_report.expanduser().resolve(),
        "funnel": args.funnel_report.expanduser().resolve(),
    }
    inputs = {name: _load_json(path) for name, path in input_paths.items()}
    payload = {
        "schema_version": "0.1.0",
        "ledger_id": "Learned-CoWAM-evidence-consolidation-final-claims",
        "authority": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in input_paths.items()
        },
        **derive_claim_ledger(
            ranking=inputs["ranking"],
            runtime=inputs["runtime"],
            funnel=inputs["funnel"],
        ),
    }
    validate_finite_report(payload)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["freeze_decision"]["framework_can_freeze"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
