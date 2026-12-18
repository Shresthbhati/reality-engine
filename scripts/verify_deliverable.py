#!/usr/bin/env python3
"""Verify a persisted reconstruction deliverable in a fresh process.

The measurement reports record what a run produced. This script asks the
opposite question: can the artifacts on disk still be RELOADED by the
project's own loaders, and do they still match the recorded numbers?

It does not re-run the reconstruction and it does not invent a verdict:

  - every artifact is hashed (sha256) into a manifest, so a later run can
    detect that a file changed;
  - the mesh is reloaded through ``MeshData.from_ply_bytes`` (the pipeline's
    path) and its counts and bounds are compared with the quality report;
  - the fused point cloud is reloaded and its point count compared with the
    dense report;
  - the sparse model is reloaded through pycolmap and its camera / point
    counts compared with the report;
  - the depth-consistency record is reloaded and checked for internal
    consistency (aligned + skipped views == registered images, counts add up).

Any mismatch is a FAIL. A file that is missing is reported as missing, never
as verified.

    python scripts/verify_deliverable.py --workspace C:/tmp/re_reg/ws_default/staging
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_WORKSPACE = "C:/tmp/re_reg/ws_default/staging"
DEFAULT_MESH_REPORT = "docs/benchmarks/mesh_quality_south_building_dense.json"
DEFAULT_DENSE_REPORT = "docs/benchmarks/dense_mvs_south_building_25cam.json"
DEFAULT_DEPTH_REPORT = "docs/benchmarks/depth_consistency_south_building_25cam.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def verify_mesh(ply: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Reload the mesh through the pipeline loader; compare with the recorded measurements."""
    if not ply.is_file():
        return {"status": "missing", "path": str(ply)}
    from reconstruction.meshing.mesh import MeshData

    t0 = time.time()
    mesh = MeshData.from_ply_bytes(ply.read_bytes())
    had = (report.get("mesh") or {}) if report else {}
    problems = []
    for label, got, want in (("vertices", len(mesh.vertices), had.get("vertices")),
                             ("faces", len(mesh.faces), had.get("faces"))):
        if want is None:
            problems.append(f"{label}: no recorded value to compare")
        elif got != want:
            problems.append(f"{label}: reloaded {got} != recorded {want}")
    (mnx, mny, mnz), (mxx, mxy, mxz) = mesh.bounds()
    extent = [round(mxx - mnx, 4), round(mxy - mny, 4), round(mxz - mnz, 4)]
    recorded_extent = had.get("extent")
    if recorded_extent is None:
        problems.append("extent: no recorded value to compare")
    elif any(abs(a - b) > 1e-3 for a, b in zip(extent, recorded_extent)):
        problems.append(f"extent: reloaded {extent} != recorded {recorded_extent}")
    return {
        "status": "verified" if not problems else "mismatch",
        "path": str(ply), "sha256": sha256(ply), "reload_seconds": round(time.time() - t0, 2),
        "vertices": len(mesh.vertices), "faces": len(mesh.faces), "extent": extent,
        "units": had.get("units"), "frame": had.get("frame"),
        "problems": problems,
        "note": "the mesh is reloaded through the pipeline's own PLY loader; a clean reload is persistence, not accuracy",
    }


def verify_cloud(ply: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Reload the fused point cloud and compare the point count with the dense report."""
    if not ply.is_file():
        return {"status": "missing", "path": str(ply)}
    try:
        import trimesh

        cloud = trimesh.load(str(ply), process=False)
    except Exception as exc:  # noqa: BLE001 -- an unreadable cloud is a failed check, not a crash
        return {"status": "unreadable", "path": str(ply), "reason": f"{type(exc).__name__}: {exc}"}
    vertices = getattr(cloud, "vertices", None)
    n = int(len(vertices)) if vertices is not None else 0
    recorded = None
    for key in ("n_points", "points", "n_fused_points"):
        if report.get(key) is not None:
            recorded = report.get(key)
            break
    problems = []
    if recorded is None:
        problems.append("no recorded point count to compare")
    elif n != recorded:
        problems.append(f"points: reloaded {n} != recorded {recorded}")
    return {"status": "verified" if not problems else "mismatch", "path": str(ply),
            "sha256": sha256(ply), "points": n, "problems": problems}


def verify_sparse(sparse: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Reload the sparse model through pycolmap; compare camera and point counts with the report."""
    if not sparse.is_dir():
        return {"status": "missing", "path": str(sparse)}
    try:
        import pycolmap

        rec = pycolmap.Reconstruction(str(sparse))
    except Exception as exc:  # noqa: BLE001
        return {"status": "unreadable", "path": str(sparse), "reason": f"{type(exc).__name__}: {exc}"}
    n_images, n_points = len(rec.images), len(rec.points3D)
    problems = []
    want_images, want_points = report.get("registered_images"), report.get("sparse_points")
    if want_images is None or want_points is None:
        problems.append("no recorded sparse counts to compare")
    else:
        if n_images != want_images:
            problems.append(f"images: reloaded {n_images} != recorded {want_images}")
        if n_points != want_points:
            problems.append(f"points: reloaded {n_points} != recorded {want_points}")
    return {"status": "verified" if not problems else "mismatch", "path": str(sparse),
            "images": n_images, "points3d": n_points, "problems": problems}


def verify_depth_record(report: dict[str, Any]) -> dict[str, Any]:
    """Check the depth-consistency record against itself: every view accounted for, counts consistent."""
    problems = []
    views = report.get("views") or []
    aligned = report.get("aligned_views")
    n_aligned = sum(1 for v in views if v.get("status") == "aligned")
    if aligned != n_aligned:
        problems.append(f"aligned_views {aligned} != {n_aligned} rows marked aligned")
    if aligned is not None and aligned + 0 and report.get("registered_images") is not None:
        unaligned = len(views) - n_aligned
        if n_aligned + unaligned != report["registered_images"]:
            problems.append(f"aligned {n_aligned} + unaligned {unaligned} != registered {report['registered_images']}")
    for key in ("consistency", "consistency_pixel_space"):
        block = report.get(key) or {}
        status, count = block.get("status"), block.get("contradiction_count")
        if status is None:
            problems.append(f"{key}: no status recorded")
        elif status == "contradictions" and not count:
            problems.append(f"{key}: status contradictions with count {count}")
        elif status in ("consistent", "insufficient_evidence") and count:
            problems.append(f"{key}: status {status} with {count} contradictions")
        if not block.get("units"):
            problems.append(f"{key}: no unit recorded")
    return {"status": "verified" if not problems else "mismatch", "problems": problems,
            "aligned_views": aligned, "views_listed": len(views)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    ap.add_argument("--sparse", default="sparse/0")
    ap.add_argument("--mesh", default="dense_run/dense/meshed-poisson.ply")
    ap.add_argument("--cloud", default="dense_run/dense/fused.ply")
    ap.add_argument("--mesh-report", default=DEFAULT_MESH_REPORT)
    ap.add_argument("--dense-report", default=DEFAULT_DENSE_REPORT)
    ap.add_argument("--depth-report", default=DEFAULT_DEPTH_REPORT)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ws = Path(args.workspace)
    mesh_report = _load_json(REPO / args.mesh_report) or {}
    dense_report = _load_json(REPO / args.dense_report) or {}
    depth_report = _load_json(REPO / args.depth_report) or {}

    checks = {
        "mesh": verify_mesh(ws / args.mesh, mesh_report),
        "cloud": verify_cloud(ws / args.cloud, dense_report),
        "sparse_model": verify_sparse(ws / args.sparse, depth_report),
        "depth_consistency_record": verify_depth_record(depth_report) if depth_report else
                                   {"status": "missing", "problems": [f"no readable {args.depth_report}"]},
    }
    manifest = {}
    for name, rel in (("database", "database.db"),):
        p = ws / rel
        if p.is_file():
            manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    statuses = {k: v["status"] for k, v in checks.items()}
    ok = all(s == "verified" for s in statuses.values())
    out = {
        "workspace": str(ws),
        "status": "verified" if ok else "failed",
        "checks": checks,
        "statuses": statuses,
        "input_manifest": manifest,
        "reports_used": [args.mesh_report, args.dense_report, args.depth_report],
        "limits": [
            "this verifies PERSISTENCE and internal consistency, not geometric accuracy",
            "the reports are compared as recorded; this script does not re-measure the geometry",
        ],
    }
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
