#!/usr/bin/env python3
"""Per-photograph registration diagnostics for a completed COLMAP run (program phase 2).

  python scripts/registration_diagnostics.py --model datasets/south_building/sparse \
      [--images datasets/south_building/images] [--database <run>/database.db] [--out report.json]

Prints and (with --out) writes one JSON document: for every photograph, whether it was placed, its triangulated
support, its reprojection residual, its strongest covisibility partner, and a classification. Photography that was
offered but never placed is listed with the reason that could be measured. No ground truth is used.

Exit code 0 when the report was produced, whatever the registration rate: this is a diagnostic, not a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP text model directory (cameras.txt, images.txt, points3D.txt)")
    ap.add_argument("--images", help="directory of input photographs (to report the ones never placed)")
    ap.add_argument("--database", help="COLMAP database.db of the same run (for verified two-view matches)")
    ap.add_argument("--out", help="write the JSON report here")
    a = ap.parse_args()

    from reconstruction.registration_diagnostics import ColmapModel, measure

    model_dir = Path(a.model)
    if not (model_dir / "images.txt").exists():
        print(f"not a COLMAP text model: {model_dir}", file=sys.stderr)
        return 2
    model = ColmapModel.read(model_dir)
    names = None
    if a.images:
        p = Path(a.images)
        if not p.is_dir():
            print(f"image directory does not exist: {p}", file=sys.stderr)
            return 2
        names = sorted(f.name for f in p.iterdir() if f.suffix in IMAGE_SUFFIXES)
        if not names:
            print(f"no photographs found in {p}", file=sys.stderr)
            return 2

    report = measure(model, names, database=a.database)
    report["model"] = str(model_dir)
    report["input_directory"] = str(a.images) if a.images else None
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
