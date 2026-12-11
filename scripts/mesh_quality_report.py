#!/usr/bin/env python3
"""Structural quality report for a mesh artifact (program phase 4).

    python scripts/mesh_quality_report.py --ply meshed-poisson.ply --units sfm_gauge --out report.json

Loads the PLY through the canonical ``MeshData.from_ply_bytes`` (the same path the pipeline uses) and reports what
``reconstruction.meshing.validation.validate_mesh`` measures: triangle/vertex counts, degenerate triangles,
non-manifold edges, boundary edges (holes), bad normals, connected components and candidate self-intersections, plus
the mesh's bounding extent.

The units are DECLARED by the caller and copied into the report. A gauge mesh is never reported in metres: pass
``--units sfm_gauge`` for a pose-only reconstruction, ``--units meter`` only when the geometry is actually metric.
No expected extent is declared unless one is known, so no scale check is invented.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", default="sfm_gauge", choices=["sfm_gauge", "meter"])
    args = ap.parse_args()

    from reconstruction.meshing.mesh import MeshData
    from reconstruction.meshing.validation import validate_mesh

    ply = Path(args.ply)
    t0 = time.time()
    loaded_mesh = MeshData.from_ply_bytes(ply.read_bytes())
    loaded = time.time() - t0
    # A PLY has no units field: the loader's default ("meter") is an assumption, not a measurement. Re-label the mesh
    # with the units the caller declares, so no downstream reader can treat a gauge extent as metres.
    mesh = type(loaded_mesh)(vertices=loaded_mesh.vertices, faces=loaded_mesh.faces,
                             normals=loaded_mesh.normals, uvs=loaded_mesh.uvs,
                             units=args.units, frame=loaded_mesh.frame)
    t1 = time.time()
    report = validate_mesh(mesh).to_dict()
    validated = time.time() - t1

    (mnx, mny, mnz), (mxx, mxy, mxz) = mesh.bounds()
    extent = [round(mxx - mnx, 4), round(mxy - mny, 4), round(mxz - mnz, 4)]
    out = {
        "ply": str(ply),
        "declared_units": args.units,
        "declared_frame": mesh.frame,
        "loader_default_units_overridden": "meter",
        "load_seconds": round(loaded, 2),
        "validation_seconds": round(validated, 2),
        "mesh": {
            "vertices": len(mesh.vertices), "faces": len(mesh.faces),
            "bounds_min": [round(v, 4) for v in (mnx, mny, mnz)],
            "bounds_max": [round(v, 4) for v in (mxx, mxy, mxz)],
            "extent": extent, "units": args.units, "frame": mesh.frame,
            "watertight": mesh.is_watertight_ish(),
            "has_normals": mesh.normals is not None, "has_uvs": mesh.uvs is not None,
        },
        "quality": report,
        "notes": [
            f"units are DECLARED as {args.units} by the caller; the file itself cannot prove its scale"
            " (the PLY carries no units, and the loader's 'meter' default was overridden, not measured)",
            "boundary edges are holes, reported not repaired (trimmed Poisson output is typically open)",
            "no expected extent was supplied, so no scale check is claimed",
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"vertices {out['mesh']['vertices']} faces {out['mesh']['faces']} "
          f"degenerate {report['n_degenerate_triangles']} non-manifold {report['n_non_manifold_edges']} "
          f"boundary {report['n_boundary_edges']} components {report['n_connected_components']}")
    print(f"units {args.units} extent {extent}  ({loaded:.1f}s load, {validated:.1f}s validate)")
    print(f"report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
