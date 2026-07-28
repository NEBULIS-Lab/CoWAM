#!/usr/bin/env python3
"""Export viewable PNG, SVG, and HTML assets from one persisted CoWAM run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cowam.visualization import export_run_visuals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    manifest = export_run_visuals(args.run_dir, args.output_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
