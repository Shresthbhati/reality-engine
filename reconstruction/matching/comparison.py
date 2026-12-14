"""Local-feature matcher comparison (SIFT vs LightGlue DISK/ALIKED).

Moved verbatim from ``perception.evidence_enrichment``: benchmarking
reconstruction matchers is a reconstruction concern, and perception must
not import reconstruction internals. The comparison itself, its lazy
imports and its behaviour are unchanged.
"""

from __future__ import annotations

from typing import Any, Dict


def compare_local_feature_matchers(
    image_a_path: str,
    image_b_path: str,
    *,
    max_side: int = 640,
) -> Dict[str, Any]:
    """Compare classical SIFT against LightGlue (DISK & ALIKED) on an image pair."""
    from pathlib import Path
    import time
    import torch
    from reconstruction.matching.lightglue import LightGlueMatcher
    from reconstruction.matching.sift import SiftMatcher

    paths = {"a": Path(image_a_path), "b": Path(image_b_path)}
    out: Dict[str, Any] = {}

    t0 = time.perf_counter()
    r_sift = SiftMatcher(paths, max_side=max_side).match("a", "b")
    out["sift"] = {
        "matches": r_sift.matches,
        "inliers": r_sift.inliers,
        "inlier_ratio": round(float(r_sift.inlier_ratio), 4),
        "time_s": round(time.perf_counter() - t0, 3),
    }

    for feat in ("disk", "aliked"):
        t1 = time.perf_counter()
        matcher = LightGlueMatcher(paths, max_side=max_side, features=feat)
        try:
            r_lg = matcher.match("a", "b")
            out[f"lightglue_{feat}"] = {
                "matches": r_lg.matches,
                "inliers": r_lg.inliers,
                "inlier_ratio": round(float(r_lg.inlier_ratio), 4),
                "time_s": round(time.perf_counter() - t1, 3),
            }
        finally:
            if hasattr(matcher, "unload"):
                matcher.unload()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return out
