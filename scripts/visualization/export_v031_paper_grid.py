#!/usr/bin/env python3
"""Export a preregistered CoWAM paper grid and its lossless source panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


@dataclass(frozen=True)
class GridLayout:
    columns: int
    rows: int
    use: str


LAYOUTS = {
    "3x2": GridLayout(3, 2, "single-column compact process"),
    "3x3": GridLayout(3, 3, "single-column main process"),
    "7x2": GridLayout(7, 2, "double-column compact comparison"),
    "8x2": GridLayout(8, 2, "double-column main matched comparison"),
    "8x3": GridLayout(8, 3, "double-column appendix comparison"),
    "9x2": GridLayout(9, 2, "double-column appendix transfer comparison"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _font(size: int) -> ImageFont.ImageFont:
    candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _panel_name(prefix: str, index: int, source: Path) -> str:
    suffix = source.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError(f"Unsupported panel image: {source}")
    return f"{prefix}_panel-{index + 1:02d}{suffix}"


def export_paper_grid(
    sources: list[Path],
    *,
    labels: list[str],
    layout_name: str,
    output: Path,
    flat_package_dir: Path,
    prefix: str,
    cell_width: int = 320,
    cell_height: int = 240,
    label_height: int = 34,
) -> dict[str, Any]:
    """Compose a fixed grid without stretching and copy every source panel."""
    if layout_name not in LAYOUTS:
        raise ValueError(f"Unsupported layout {layout_name!r}; choose from {sorted(LAYOUTS)}")
    layout = LAYOUTS[layout_name]
    expected = layout.columns * layout.rows
    if len(sources) != expected:
        raise ValueError(f"Layout {layout_name} requires exactly {expected} sources")
    if len(labels) != expected:
        raise ValueError("labels must match sources exactly")
    if min(cell_width, cell_height, label_height) <= 0:
        raise ValueError("Cell and label dimensions must be positive")
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("prefix must be one non-empty filename component")

    resolved_sources = [path.expanduser().resolve() for path in sources]
    missing = [str(path) for path in resolved_sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source panels: {missing}")

    output = output.expanduser().resolve()
    flat_package_dir = flat_package_dir.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    flat_package_dir.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite paper grid: {output}")

    panel_height = label_height + cell_height
    canvas = Image.new(
        "RGB",
        (layout.columns * cell_width, layout.rows * panel_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(max(12, min(20, label_height - 10)))
    panel_rows: list[dict[str, Any]] = []

    for index, (source, label) in enumerate(zip(resolved_sources, labels, strict=True)):
        column = index % layout.columns
        row = index // layout.columns
        x = column * cell_width
        y = row * panel_height
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        original_width, original_height = image.size
        contained = ImageOps.contain(
            image,
            (cell_width, cell_height),
            method=Image.Resampling.LANCZOS,
        )
        offset_x = x + (cell_width - contained.width) // 2
        offset_y = y + label_height + (cell_height - contained.height) // 2
        canvas.paste(contained, (offset_x, offset_y))
        draw.rectangle((x, y, x + cell_width - 1, y + label_height - 1), fill="#f4f4f4")
        draw.rectangle((x, y, x + cell_width - 1, y + panel_height - 1), outline="#707070")
        panel_letter = chr(ord("A") + index)
        visible_label = f"{panel_letter}  {label}"
        draw.text((x + 8, y + 7), visible_label, fill="#111111", font=font)

        copied_name = _panel_name(prefix, index, source)
        copied_path = flat_package_dir / copied_name
        if copied_path.exists():
            raise FileExistsError(f"Refusing to overwrite source panel: {copied_path}")
        shutil.copy2(source, copied_path)
        panel_rows.append(
            {
                "index": index,
                "panel": panel_letter,
                "label": label,
                "source": str(source),
                "source_sha256": _sha256(source),
                "copied_source": str(copied_path),
                "copied_source_sha256": _sha256(copied_path),
                "original_size": [original_width, original_height],
                "rendered_size": [contained.width, contained.height],
                "rendered_offset": [offset_x, offset_y],
                "aspect_ratio_preserved": (
                    original_width * contained.height == original_height * contained.width
                ),
            }
        )

    canvas.save(output, format="PNG", optimize=True)
    report = {
        "schema_version": "0.3.1",
        "layout": layout_name,
        "intended_use": layout.use,
        "columns": layout.columns,
        "rows": layout.rows,
        "cell_size": [cell_width, cell_height],
        "label_height": label_height,
        "output": str(output),
        "output_size": list(canvas.size),
        "output_sha256": _sha256(output),
        "flat_package_dir": str(flat_package_dir),
        "all_sources_copied_losslessly": all(
            row["source_sha256"] == row["copied_source_sha256"] for row in panel_rows
        ),
        "all_aspect_ratios_preserved": all(
            row["aspect_ratio_preserved"] for row in panel_rows
        ),
        "panels": panel_rows,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--layout", choices=sorted(LAYOUTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--flat-package-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--cell-width", type=int, default=320)
    parser.add_argument("--cell-height", type=int, default=240)
    args = parser.parse_args()
    report = export_paper_grid(
        args.sources,
        labels=args.labels,
        layout_name=args.layout,
        output=args.output,
        flat_package_dir=args.flat_package_dir,
        prefix=args.prefix,
        cell_width=args.cell_width,
        cell_height=args.cell_height,
    )
    manifest = args.manifest.expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {manifest}")
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
