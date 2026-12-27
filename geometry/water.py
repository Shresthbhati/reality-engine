"""Water level from reconstructed 3D points (W1: still water, so the surface is one horizontal plane).

Photogrammetry sees water badly (reflections triangulate BELOW the surface), so a level is returned only when the
points agree with each other; otherwise it is unknown, with the reason. The thresholds below are chosen, not
calibrated against any measured water level.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

MIN_POINTS = 20
MIN_INLIER_FRACTION = 0.5
TOLERANCE_OF_SPREAD = 0.01  # height tolerance as a fraction of the points' horizontal spread (SfM scale is arbitrary)
MIN_WIDTH_RATIO = 0.1  # inliers must cover an area: a single line (a reflected roof edge) is not a surface


def support_points(views: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], band_px: int = 5) -> dict[str, np.ndarray]:
    """3D points seen inside the water and just outside its outline.

    ``views`` is ``(water mask, xy, xyz)`` per photo, ``xy`` being the pixels (in the mask's grid) where the points
    ``xyz`` were observed, e.g. from ``reconstruction.colmap_observations``.
    """
    found: dict[str, list[np.ndarray]] = {"surface": [], "shoreline": []}
    for mask, xy, xyz in views:
        xy, xyz = np.asarray(xy, float).reshape(-1, 2), np.asarray(xyz, float).reshape(-1, 3)
        if not mask.any():
            continue
        grown = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * band_px + 1))) > 0
        col, row = np.floor(xy).astype(int).T
        ok = (col >= 0) & (row >= 0) & (col < mask.shape[1]) & (row < mask.shape[0])
        col, row, xyz = col[ok], row[ok], xyz[ok]
        found["surface"].append(xyz[mask[row, col]])
        found["shoreline"].append(xyz[grown[row, col] & ~mask[row, col]])
    # one 3D point seen by several photos is one piece of support
    return {k: np.unique(np.concatenate(v), axis=0) if v else np.empty((0, 3)) for k, v in found.items()}


def _fit(points: np.ndarray, up: np.ndarray) -> dict[str, Any]:
    n = len(points)
    if n < MIN_POINTS:
        return {"level": None, "reason": f"{n} points, need {MIN_POINTS}", "points": n}
    height = points @ up
    flat = points - height[:, None] * up
    spread = float(np.sqrt(((flat - np.median(flat, axis=0)) ** 2).sum(axis=1).mean()))
    tol = TOLERANCE_OF_SPREAD * spread
    order = np.sort(height)
    ends = np.searchsorted(order, order + 2 * tol, side="right")
    start = int(np.argmax(ends - np.arange(n)))
    level = float(np.median(order[start:ends[start]]))
    inside = np.abs(height - level) <= tol
    fraction = float(inside.mean())
    if spread <= 0 or fraction < MIN_INLIER_FRACTION:
        return {"level": None, "reason": f"heights disagree: {fraction:.0%} within tolerance", "points": n}
    width = np.linalg.svd(flat[inside] - flat[inside].mean(axis=0), compute_uv=False)
    if width[1] < MIN_WIDTH_RATIO * width[0]:
        return {"level": None, "reason": "agreeing points lie on a line, not an area", "points": n}
    on_plane = flat[inside] + level * up
    return {"level": level, "reason": "", "points": n, "inliers": int(inside.sum()), "tolerance": tol,
            "std": float(height[inside].std()), "bounds_min": on_plane.min(axis=0).tolist(),
            "bounds_max": on_plane.max(axis=0).tolist()}


def water_level(support: dict[str, np.ndarray], up: Sequence[float] | None) -> dict[str, Any]:
    """Height of the water surface along ``up``, in the points' own units.

    ``level`` is None when unknown. ``basis`` says which points support it: ``surface`` (seen inside the water) or
    ``shoreline`` (land at its edge, which can sit above the water, e.g. a quay). The bounds are the extent of the
    supporting points, not the size of the water body.
    """
    if up is None or not np.linalg.norm(up):
        return {"level": None, "basis": None, "reason": "up direction unknown"}
    u = np.asarray(up, float) / np.linalg.norm(up)
    empty = np.empty((0, 3))
    fits = {}
    for k in ("surface", "shoreline"):
        pts = support.get(k)
        fits[k] = _fit(empty if pts is None else np.asarray(pts, float).reshape(-1, 3), u)
    good = [k for k in fits if fits[k]["level"] is not None]
    if not good:
        return {"level": None, "basis": None, "reason": "; ".join(f"{k}: {f['reason']}" for k, f in fits.items())}
    best = fits[good[0]]
    if len(good) == 2:
        gap = abs(best["level"] - fits["shoreline"]["level"])
        if gap > best["tolerance"] + fits["shoreline"]["tolerance"]:
            return {"level": None, "basis": None, "reason": f"surface and shoreline points disagree by {gap:.4g}",
                    "candidates": {k: fits[k]["level"] for k in good}}
    return {**best, "basis": good[0], "up": u.tolist()}
