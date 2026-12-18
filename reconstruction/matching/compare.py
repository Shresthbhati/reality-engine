"""Local-feature matcher comparison (SIFT vs LightGlue DISK/ALIKED).

Lives in ``reconstruction`` because it directly instantiates reconstruction
matchers; perception must not reach into reconstruction's internals (see the
layer table in docs/blueprint/10_SYSTEM_ARCHITECTURE.md).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from reconstruction.matching.lightglue import LightGlueMatcher
from reconstruction.matching.sift import SiftMatcher


def _free_cuda() -> None:
    """Release cached CUDA memory if torch is installed; torch is an optional dependency, so import it lazily."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compare_local_feature_matchers(
    image_a_path: str,
    image_b_path: str,
    *,
    max_side: int = 640,
) -> dict[str, Any]:
    """Compare classical SIFT against LightGlue (DISK & ALIKED) on an image pair."""
    paths = {"a": Path(image_a_path), "b": Path(image_b_path)}
    out: dict[str, Any] = {}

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
            _free_cuda()

    return out
