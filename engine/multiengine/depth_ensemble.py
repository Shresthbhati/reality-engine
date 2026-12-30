"""Fuse several depth maps of ONE view that are already in the same gauge (each metricized on its own against SfM).

Relative model outputs carry an unknown scale (and shift) per model, so they must never be combined raw: align first, fuse second.
Holes (NaN / non-positive) stay holes. Members of one model family are one vote. Agreement is not accuracy.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np

from engine.multiengine.ensemble import family

#: pixels where the families' median relative distance from the fused depth exceeds this are dropped, not averaged.
#: Not benchmark-established. With two families this means they differ by more than about 50% of their mean.
MAX_DISAGREEMENT = 0.25


def fuse_metric(maps: Mapping[str, np.ndarray], max_disagreement: float = MAX_DISAGREEMENT) -> tuple[np.ndarray, dict]:
    """``(fused float32 depth with NaN holes, stats)``. ``maps`` is ``{model key: depth}``, all one shape and one gauge.

    Per pixel: median within a family, then median across the families that measured it (the mean of the two middle values
    when their number is even; ``ensemble.fuse`` takes the lower one, which with two families is simply the minimum).
    """
    if not maps:
        raise ValueError("no depth maps to fuse")
    shapes = {np.shape(v) for v in maps.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"depth maps must be 2D and share one shape, got {sorted(shapes)}")
    groups: dict[str, list[np.ndarray]] = {}
    for key in sorted(maps):
        d = np.asarray(maps[key], np.float32)
        groups.setdefault(family(key), []).append(np.where(np.isfinite(d) & (d > 0), d, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels are expected: they stay NaN
        stack = np.stack([np.nanmedian(np.stack(g), axis=0) for g in groups.values()])
        fused = np.nanmedian(stack, axis=0)
        disagreement = np.nanmedian(np.abs(stack - fused) / fused, axis=0)
    rejected = np.isfinite(fused) & (disagreement > max_disagreement)
    fused = np.where(rejected, np.nan, fused).astype(np.float32)
    support = np.isfinite(stack).sum(axis=0)
    return fused, {"families": sorted(groups), "pixels": int(fused.size), "valid_pixels": int(np.isfinite(fused).sum()),
                   "rejected_disagreement": int(rejected.sum()),
                   "single_family_pixels": int(((support == 1) & np.isfinite(fused)).sum())}
