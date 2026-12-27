#!/usr/bin/env python3
"""Reproducible camera-registration audit of a real capture (program phase 2).

Runs the PRODUCTION reconstruction backend (``ColmapReconstructionBackend``) on a directory of photographs in a
PERSISTENT COLMAP session, keeps the workspace (``database.db`` and the sparse model stay on disk), then reports:

  * how many photographs registered, and which did not (the backend's own record)
  * per photograph: triangulated support, reprojection residual, strongest covisibility partner, classification
  * for each unregistered photograph: its verified two-view match partners and inlier counts from COLMAP's database
  * if ``--reference`` is given: pose error of the registered cameras against that reference after a least-squares
    gauge alignment (``reconstruction.evaluation``), with outlier cameras named
  * wall-clock time per step and total

The reference is a second reconstruction, not a survey: it measures agreement between two solutions, not accuracy
in metres. Nothing here invents a metric scale.

    python scripts/registration_audit.py --images datasets/south_building/images \
        --reference datasets/south_building/sparse --workspace <dir> --out <report.json> \
        [--robust-sift/--no-robust-sift] [--guided-matching] [--reuse]

``--reuse`` analyses the sparse model already in ``--workspace`` (no COLMAP run), which is how a report is
regenerated from a stored run without paying for the reconstruction again.

Exit code 0 when the report was written. A partial registration is a MEASURED RESULT here, not an error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SUFFIXES = {".jpg", ".jpeg", ".png"}


def _reference_images(model_dir: Path) -> dict:
    """{file stem: (qw, qx, qy, qz, tx, ty, tz)} from a COLMAP images.txt (world->camera rows)."""
    from reconstruction.image_names import evidence_id_of

    out = {}
    lines = [ln for ln in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    for i in range(0, len(lines), 2):
        f = lines[i].split()
        out[evidence_id_of(f[9])] = tuple(float(x) for x in f[1:8])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory of photographs")
    ap.add_argument("--workspace", required=True, help="persistent COLMAP session root (must stay short on Windows)")
    ap.add_argument("--out", required=True, help="JSON report path")
    ap.add_argument("--reference", help="COLMAP text model to compare poses with (NOT ground truth; agreement only)")
    ap.add_argument("--colmap", default="colmap")
    ap.add_argument("--robust-sift", dest="robust_sift", action="store_true", default=None)
    ap.add_argument("--no-robust-sift", dest="robust_sift", action="store_false")
    ap.add_argument("--guided-matching", dest="guided", action="store_true", default=False)
    ap.add_argument("--reuse", action="store_true",
                    help="analyse the sparse model already in --workspace instead of running COLMAP again")
    a = ap.parse_args()

    from evidence.session import EvidenceItem, EvidenceKind
    from reconstruction.backend.colmap_backend import _parse_images_txt
    from reconstruction.colmap_session import ColmapSession
    from reconstruction.image_names import evidence_id_of
    from reconstruction.registration_diagnostics import ColmapModel, measure

    img_dir = Path(a.images)
    if not img_dir.is_dir():
        print(f"no such image directory: {img_dir}", file=sys.stderr)
        return 2
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        print(f"no photographs in {img_dir}", file=sys.stderr)
        return 2

    session = ColmapSession(Path(a.workspace))
    # A run leaves its model in staging until the caller commits it; analyse whichever holds the model.
    staging = session.staging if (session.staging / "sparse" / "0" / "images.txt").exists() else session.current
    model_dir = staging / "sparse" / "0"
    report: dict = {"images": str(img_dir), "n_images": len(files)}

    if a.reuse:
        if not (model_dir / "images.txt").exists():
            print(f"no text model at {model_dir} to reuse", file=sys.stderr)
            return 2
        from dataclasses import replace as _replace

        poses = [_replace(p, evidence_id=evidence_id_of(p.evidence_id))      # evidence ids are file stems
                 for p in _parse_images_txt((model_dir / "images.txt").read_text(encoding="utf-8"), {})]
        placed = sorted(p.evidence_id for p in poses)
        report["backend"] = {"mode": "reused", "poses": len(poses),
                             "unregistered_from_backend": sorted(p.stem for p in files
                                                                 if p.stem not in set(placed))}
        elapsed = 0.0
    else:
        from reconstruction.backend.colmap_backend import ColmapReconstructionBackend

        items = [EvidenceItem(id=p.stem, kind=EvidenceKind.PHOTO, source_uri=p.resolve().as_uri()) for p in files]
        backend = ColmapReconstructionBackend(colmap_binary=a.colmap, session=session,
                                              robust_sift=a.robust_sift, guided_matching=a.guided)
        t0 = time.time()
        result = backend.reconstruct(items)
        elapsed = time.time() - t0
        info = dict(backend.last_run_info)
        poses = list(result.camera_poses)
        staging = session.staging
        model_dir = staging / "sparse" / "0"
        report["backend"] = {
            "status": result.registration_status, "poses": len(result.camera_poses),
            "points": len(result.points), "seconds": round(elapsed, 2),
            "mode": info.get("mode"), "reason": info.get("reason"), "steps_s": info.get("seconds"),
            "gpu": info.get("gpu"), "registered_total": info.get("registered_total"),
            "unregistered_from_backend": info.get("unregistered"),
        }
        if not (model_dir / "images.txt").exists():
            print(f"the backend left no text model at {model_dir}", file=sys.stderr)
            return 1

    db = staging / "database.db"
    diag = measure(ColmapModel.read(model_dir), [p.name for p in files], database=db if db.is_file() else None)
    report["workspace"] = str(staging)
    report["diagnostics"] = diag

    if a.reference:
        from reconstruction.evaluation import evaluate_absolute_poses

        ref = Path(a.reference)
        ev = evaluate_absolute_poses(poses, _reference_images(ref))
        report["reference_model"] = str(ref)
        report["pose_agreement"] = ev
        report["pose_agreement"]["note"] = (
            "agreement with a second reconstruction of the same photographs after least-squares gauge alignment; "
            "NOT accuracy in metres, and not independent ground truth")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    s = diag["summary"]
    print(f"registered {s['registered']}/{s['input']}  points {s['points']}  "
          f"median reprojection {s['median_reprojection_px']} px  {elapsed:.1f} s")
    print(f"weak {s['cameras_weak']}  thin {s['cameras_thin_evidence']}  "
          f"bridged groups {s['weakly_bridged_groups']}")
    for u in diag["unregistered"]:
        print(f"  unregistered {u['image']}: {u.get('reason')}")
    if "pose_agreement" in report:
        ev = report["pose_agreement"]
        print(f"pose agreement: {ev.get('common_cameras')} common cameras, rotation median "
              f"{ev.get('rotation_deg_median')} deg, outliers {ev.get('outliers')}")
    print(f"report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
