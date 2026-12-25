#!/usr/bin/env python3
"""Compare a SPARSE and a DENSE reconstruction of the same capture, independently (program phase 4).

    python scripts/sparse_vs_dense.py --model <sparse/0> --dense <fused.ply> --out report.json

Both clouds come from the same COLMAP model, so they are already in one frame: no alignment is applied and none is
allowed (a fitted transform would hide a frame error). The report states the number of points in each, their spatial
extent, and two one-way nearest-neighbour measures:

  * coverage: the share of SPARSE points that have a dense point within 1 % and 2 % of the scene diagonal
  * agreement: the distance from each DENSE point to the nearest sparse point (median, p90, p99)

The second number is a proxy, not a surface error: a dense cloud fills surfaces the sparse cloud never triangulated,
so a large distance there is expected and is printed next to the coverage number instead of being called "error".

The sparse cloud is triangulated POINTS; the dense cloud is a fused SURFACE sample. They are not equivalent results
and this script never merges them into one score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _sparse_points(model_dir: Path) -> list[tuple[float, float, float]]:
    pts = []
    for line in (model_dir / "points3D.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        pts.append((float(f[1]), float(f[2]), float(f[3])))
    return pts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="COLMAP text model directory of the sparse reconstruction")
    ap.add_argument("--dense", required=True, help="fused.ply from the dense MVS chain")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import numpy as np
    from scipy.spatial import cKDTree

    from reconstruction.backend.dense_output import parse_fused_ply

    model_dir, dense_path = Path(a.model), Path(a.dense)
    sparse = np.asarray(_sparse_points(model_dir), float)
    dense_pts, facts = parse_fused_ply(dense_path.read_bytes(), return_facts=True)
    dense = np.asarray([p.position for p in dense_pts], float)
    if len(sparse) == 0 or len(dense) == 0:
        print("one cloud is empty; nothing to compare", file=sys.stderr)
        return 1

    def extent(p: np.ndarray) -> float:
        lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
        return float(np.linalg.norm(hi - lo))

    diag = extent(sparse)
    d_sparse_to_dense, _ = cKDTree(dense).query(sparse)
    d_dense_to_sparse, _ = cKDTree(sparse).query(dense)
    report = {
        "model": str(model_dir), "dense_ply": str(dense_path),
        "frame": "shared (both clouds come from the same COLMAP model; no alignment applied)",
        "sparse": {"points": int(len(sparse)), "extent_diagonal": round(diag, 4)},
        "dense": {"points": int(len(dense)), "extent_diagonal": round(extent(dense), 4),
                  "density_ratio_vs_sparse": round(len(dense) / len(sparse), 2),
                  "had_colors": facts["had_colors"], "had_normals": facts["had_normals"]},
        "coverage_of_sparse_by_dense": {
            "within_1pct_diagonal": round(float((d_sparse_to_dense < 0.01 * diag).mean()), 4),
            "within_2pct_diagonal": round(float((d_sparse_to_dense < 0.02 * diag).mean()), 4),
            "sparse_points_median_distance": round(float(np.median(d_sparse_to_dense)), 5),
        },
        "dense_distance_to_nearest_sparse_point": {
            "median": round(float(np.median(d_dense_to_sparse)), 5),
            "p90": round(float(np.percentile(d_dense_to_sparse, 90)), 5),
            "p99": round(float(np.percentile(d_dense_to_sparse, 99)), 5),
            "note": ("a PROXY, not a surface error: the dense cloud fills surfaces the sparse cloud never "
                     "triangulated, so a large value here is expected"),
        },
        "notes": [
            "sparse = triangulated feature points; dense = fused surface samples. Different objects; the numbers are "
            "reported side by side, never combined into one accuracy score.",
            "no metric scale is claimed: the capture has no survey anchor, so distances are in the model's own units.",
        ],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("sparse", "dense", "coverage_of_sparse_by_dense")}, indent=1))
    print(f"report -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
