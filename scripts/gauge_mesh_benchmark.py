#!/usr/bin/env python3
"""Gauge-aware surface reconstruction on the REAL South Building sparse model.

The production mesh stage refuses to mesh unless the world is METRIC, so a capture with no survey -- the common
case -- produces no surface at all. This script exercises the new gauge path (`mesh_allow_relative_scale=True`)
on the committed COLMAP sparse model of the real South Building photographs and records what it produced.

Honesty rules:
  * the input points are COLMAP sparse points in the unanchored SfM gauge; every length below is in GAUGE UNITS,
    never metres (`is_physically_metric` is False in the output);
  * the mesh is a surface over the sparse cloud (61k points), not a dense MVS surface -- the numbers say which;
  * nothing is repaired or smoothed to look better; mesh validity is measured as produced.

Usage:
    python scripts/gauge_mesh_benchmark.py [--out docs/benchmarks/gauge_mesh_south_building.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPARSE = ROOT / "datasets" / "south_building" / "sparse"
COLMAP = r"C:/Users/shres/tools/colmap-extracted/bin/colmap.exe"


def quat_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    t = float(np.trace(R))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return tuple((q / np.linalg.norm(q)).tolist())


def rotation_from_quat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_sparse(sparse: Path):
    from reconstruction.backend.interface import ReconstructedCameraPose, ReconstructedPoint, ReconstructionResult

    lines = sparse.joinpath("images.txt").read_text(encoding="utf-8").splitlines()
    poses = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:          # the 2D-observation line of each image record
            continue
        q = tuple(float(v) for v in parts[1:5])
        t = np.array([float(v) for v in parts[5:8]])
        R_wc = rotation_from_quat(q)
        center = -(R_wc.T @ t)       # world-to-camera -> camera centre
        poses.append(ReconstructedCameraPose(evidence_id=parts[9], position=tuple(center.tolist()),
                                             rotation=quat_from_matrix(R_wc.T)))

    points = []
    for line in sparse.joinpath("points3D.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        points.append(ReconstructedPoint(position=(float(parts[1]), float(parts[2]), float(parts[3])),
                                         track_id=parts[0], source_evidence_ids=[]))
    return ReconstructionResult(points=points, camera_poses=poses, registration_status="partial")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "benchmarks" / "gauge_mesh_south_building.json"))
    a = ap.parse_args()

    import engine.pipeline.vertical_slice as vs
    from engine.pipeline.vertical_slice import VerticalSliceOptions
    from world_ir.artifact_store import FileArtifactStore

    result = load_sparse(SPARSE)
    workdir = Path(tempfile.mkdtemp(prefix="gauge_mesh_"))
    options = VerticalSliceOptions(
        artifact_store=FileArtifactStore(workdir / "artifacts"),
        mesh_enabled=True, mesh_allow_relative_scale=True, mesh_poisson_depth=10,
        colmap_binary=COLMAP,
    )
    world = _empty_world()

    started = time.perf_counter()
    facts = vs._mesh_stage(result, world, options, "relative")
    wall = time.perf_counter() - started

    out = {
        "dataset": "datasets/south_building (COLMAP sparse: 32 posed photographs, 61,514 points)",
        "stage": "engine.pipeline.vertical_slice._mesh_stage",
        "scale_state": "relative",
        "length_units": "sfm_gauge",
        "is_physically_metric": False,
        "units_note": "every length is in the unanchored COLMAP SfM gauge; NOT metres",
        "wall_s": round(wall, 2),
        "mesh_facts": facts,
        "geometry_metadata": None,
        "input_points": len(result.points),
    }
    geom = world.geometries.get("geom-mesh-room")
    if geom is not None:
        out["geometry_metadata"] = geom.observations[0].metadata if geom.observations else None
        out["bounds"] = {"min": geom.bounds_min.to_dict(), "max": geom.bounds_max.to_dict()}
        out["quality_metrics"] = geom.quality_metrics

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "geometry_metadata"}, indent=1)[:3000])
    print("wrote", a.out)
    return 0 if facts.get("status") == "ran" else 1


def _empty_world():
    from world_ir.world_v1 import WorldIR
    return WorldIR(id="wld_gauge_mesh", name="Gauge mesh probe")


if __name__ == "__main__":
    raise SystemExit(main())
