#!/usr/bin/env python3
"""Measure what a pixel / source-view cap costs the dense MVS chain (program phase 6).

    python scripts/dense_cap_experiment.py \
        --images <dir> --model <sparse/0> --colmap <colmap.exe> \
        --workspace <empty dir> --max-image-size 512 --num-src-images 3 --out report.json

Runs the real COLMAP dense chain once with the cap and measures the result the
same way the baseline was measured (``scripts/sparse_vs_dense.py``): fused point
count, the share of sparse SfM points with a dense point within 1 % / 2 % of the
scene diagonal, and the dense-to-sparse distance distribution.

This is a measurement, not a verdict. It does not claim the capped cloud is as
good as the full one: the script prints both numbers and the caller decides.
Comparison is to the committed baseline JSON paths given by --baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--colmap", default="colmap")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--max-image-size", type=int, default=0)
    ap.add_argument("--num-src-images", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="docs/benchmarks/dense_mvs_south_building_25cam.json")
    ap.add_argument("--baseline-compare", default="docs/benchmarks/sparse_vs_dense_south_building_25cam.json")
    a = ap.parse_args()

    import numpy as np
    from scipy.spatial import cKDTree

    from reconstruction.backend.dense_output import parse_fused_ply
    from reconstruction.dense_pipeline import run_dense_mvs

    model_dir = Path(a.model)
    workspace = Path(a.workspace)
    t0 = time.perf_counter()
    run = run_dense_mvs(
        image_dir=Path(a.images),
        sparse_model_dir=model_dir,
        workspace=workspace,
        binary=a.colmap,
        max_image_size=a.max_image_size or None,
        num_src_images=a.num_src_images or None,
    )
    wall = time.perf_counter() - t0
    facts = run.to_dict() if hasattr(run, "to_dict") else {k: v for k, v in vars(run).items() if not k.startswith("_")}
    dense_ply = workspace / "dense" / "fused.ply"

    sparse_raw = np.asarray(_sparse_points(model_dir), float)
    dense_pts, ply_facts = parse_fused_ply(dense_ply.read_bytes(), return_facts=True)
    dense_raw = np.asarray([p.position for p in dense_pts], float)
    # Drop non-finite rows (NaN/inf) that occasionally leak out of COLMAP's
    # fused output; cKDTree and the percentile-based extent cannot handle them
    # and would abort the whole coverage step.
    if sparse_raw.ndim == 2 and sparse_raw.size:
        sparse = sparse_raw[np.isfinite(sparse_raw).all(axis=1)]
    else:
        sparse = sparse_raw
    if dense_raw.ndim == 2 and dense_raw.size:
        dense = dense_raw[np.isfinite(dense_raw).all(axis=1)]
    else:
        dense = dense_raw

    def extent(p: np.ndarray) -> float:
        lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
        return float(np.linalg.norm(hi - lo))

    diag = extent(sparse)
    d_s2d, _ = cKDTree(dense).query(sparse)
    d_d2s, _ = cKDTree(sparse).query(dense)
    coverage = {
        "sparse_points": int(len(sparse)),
        "dense_points": int(len(dense)),
        "scene_diagonal": round(diag, 6),
        "sparse_covered_1pct": round(float((d_s2d <= 0.01 * diag).mean()), 4),
        "sparse_covered_2pct": round(float((d_s2d <= 0.02 * diag).mean()), 4),
        "dense_to_sparse_median_gauge": round(float(np.median(d_d2s)), 6),
        "dense_to_sparse_p90_gauge": round(float(np.percentile(d_d2s, 90)), 6),
        "ratio_dense_over_sparse": round(len(dense) / max(1, len(sparse)), 2),
        "ply": ply_facts,
    }
    baseline = {}
    for key, path in (("dense_run", a.baseline), ("comparison", a.baseline_compare)):
        p = REPO / path
        if p.is_file():
            baseline[key] = json.loads(p.read_text(encoding="utf-8"))

    out = {
        "images": str(a.images), "model": str(model_dir), "workspace": str(workspace),
        "cap": {"max_image_size": a.max_image_size or None, "num_src_images": a.num_src_images or None},
        "wall_s": round(wall, 1),
        "dense_run": facts,
        "coverage": coverage,
        "baseline": baseline,
        "note": ("measured against the same sparse model and the same coverage definitions as the baseline; "
                 "a lower point count or coverage is the MEASURED cost of the cap, not an error"),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"cap": out["cap"], "wall_s": out["wall_s"],
                      "dense_points": coverage["dense_points"],
                      "sparse_covered_1pct": coverage["sparse_covered_1pct"],
                      "dense_to_sparse_median": coverage["dense_to_sparse_median_gauge"],
                      "stage_s": (facts.get("stage_durations_s") or {})}, indent=1, default=str))
    print(f"report -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
