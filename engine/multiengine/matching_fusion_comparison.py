"""Reproducible fusion comparison for South Building correspondences.

Uses only cached immutable hypotheses from ``ensemble_matching.py`` -- no model is rerun here.
Compares every commercial-OK matcher and two pre-registered, unsupervised combinations against
the best individual engine, each participant, and the L3 all-matchers combinations.

    python -m engine.multiengine.matching_fusion_comparison --store <hypothesis-store>

Reference poses are COLMAP / SIFT multi-view geometry, NOT surveyed ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from engine.multiengine import ensemble as ens
from engine.multiengine import ensemble_matching as em
from engine.multiengine import hub_models as hub

REPORT = ens.ROOT / "benchmarks" / "agent3" / "matching_fusion_report.json"
COMMERCIAL = ("efficientloftr", "lightglue_disk")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", type=Path, required=True)
    args = ap.parse_args(argv)
    store = ens.HypothesisStore(args.store)
    images, cameras = em.references()
    photos = sorted((ens.DATASET / "images").glob("*.[Jj][Pp][Gg]"))
    pairs = [(a, b) for gap in em._GAPS for a, b in zip(photos, photos[gap:])
             if len(images[a.name][3] & images[b.name][3]) >= em._MIN_SHARED]
    shas = {p: hashlib.sha256(p.read_bytes()).hexdigest() for pair in pairs for p in pair}
    keys = list(em.MATCHERS)
    found: list[dict[str, np.ndarray]] = []
    for a, b in pairs:
        row: dict[str, np.ndarray] = {}
        sha = f"{shas[a]}+{shas[b]}"
        for key in keys:
            rec = store.find(key, hub.BY_KEY[key].revision, sha)
            if rec is None:
                raise SystemExit(f"missing cached hypothesis for {key} on {a.name}+{b.name} in {args.store}")
            row[key] = store.depth(rec).astype(float).reshape(-1, 4)
        row["commercial_pooled"] = np.concatenate([row[k] for k in COMMERCIAL])
        row["commercial_most_inliers"] = None  # chosen by own RANSAC inliers, below
        row["all_pooled"] = np.concatenate([row[k] for k in keys])
        found.append(row)

    def score(matches: np.ndarray, ref0: tuple, ref1: tuple, camera: tuple, width: int) -> dict:
        rotation = ref1[0] @ ref0[0].T
        t = ref1[1] - rotation @ ref0[1]
        x0, focal = em.normalise(matches[:, :2], camera, width)
        x1, _ = em.normalise(matches[:, 2:4], camera, width)
        pose = em.estimate_pose(x0, x1, focal)
        distance = em.sampson(x0, x1, rotation, t) * focal
        rot, trans = em.pose_errors(pose, rotation, t)
        return {"matches": len(matches), "rotation_error_deg": rot, "translation_error_deg": trans,
                "inlier_ratio": float((distance < em._INLIER_PX).mean()) if len(matches) else 0.0,
                "median_residual_px": float(np.median(distance)) if len(matches) else None}

    rows: list[dict] = []
    for (a, b), row in zip(pairs, found):
        ref0, ref1 = images[a.name], images[b.name]
        cam, width = cameras[ref0[2]], Image.open(a).width
        own = {}
        # choose per-pair among commercial matchers using ONLY the correspondences' own essential-matrix inliers
        for k in COMMERCIAL:
            m = row[k]
            x0, focal = em.normalise(m[:, :2], cam, width)
            x1, _ = em.normalise(m[:, 2:4], cam, width)
            pose = em.estimate_pose(x0, x1, focal)
            own[k] = pose[2] if pose else 0
        row["commercial_most_inliers"] = row[max(COMMERCIAL, key=own.get)]
        rows.append({k: score(v, ref0, ref1, cam, width) for k, v in row.items() if v is not None})

    summary = em.summarise(rows)

    # Paired comparisons on the same 24 pairs (max rotation/translation error; lower is better).
    def worst(src: str) -> np.ndarray:
        return np.array([max(rows[i][src]["rotation_error_deg"], rows[i][src]["translation_error_deg"])
                         for i in range(len(rows))])

    def inliers(src: str) -> np.ndarray:
        return np.array([rows[i][src]["inlier_ratio"] for i in range(len(rows))])

    best_single = np.minimum(worst("efficientloftr"), worst("lightglue_disk"))
    comparisons = {
        "commercial_best_single_vs_efficientloftr": int((worst("efficientloftr") < worst("lightglue_disk")).sum()),
        "commercial_best_single_vs_lightglue_disk": int((worst("lightglue_disk") < worst("efficientloftr")).sum()),
        "commercial_pooled_beats_best_single_pairs": int((worst("commercial_pooled") < best_single).sum()),
        "commercial_most_inliers_beats_best_single_pairs": int((worst("commercial_most_inliers") < best_single).sum()),
        "commercial_most_inliers_equals_per_pair_oracle_best_pairs": int(
            (worst("commercial_most_inliers") <= best_single + 1e-9).sum()),
        "commercial_most_inliers_beats_all_pooled_pairs": int((worst("commercial_most_inliers") < worst("all_pooled")).sum()),
        "all_pooled_beats_best_single_pairs": int((worst("all_pooled") < np.minimum.reduce(
            [worst(k) for k in keys])).sum()),
    }
    report = {
        "reference": "COLMAP camera poses (SIFT multi-view geometry, not surveyed truth)",
        "store": str(args.store),
        "pairs": len(pairs),
        "commercial_ok_matchers": list(COMMERCIAL),
        "settings": {"gaps": list(em._GAPS), "min_shared_points": em._MIN_SHARED,
                     "inlier_px": em._INLIER_PX, "ransac_px": em._RANSAC_PX},
        "sources": summary,
        "comparisons": comparisons,
        "median_inlier_ratio_gain_commercial_most_inliers_over_best_single":
            round(float(np.median(inliers("commercial_most_inliers") - np.maximum(inliers("efficientloftr"),
                                                                               inliers("lightglue_disk")))), 4),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
