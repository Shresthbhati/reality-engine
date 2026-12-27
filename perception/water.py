"""Water detection (W1): the water region and shoreline a semantic segmenter PREDICTS in one photo.

The segmenters live in ``engine.multiengine.hub_models`` and are only called here. Nothing in this file is a
measurement: the mask is a model prediction and no confidence is reported because the model gives none.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

#: ADE20K class names that are a water surface, matched as whole terms ("pool table" is not water).
WATER_TERMS = frozenset({"water", "sea", "river", "lake", "swimming pool", "waterfall"})
DEFAULT_MODEL = "oneformer_ade"  # MIT weights; mask2former_ade and segformer_ade need REALITY_DEV_MODE=1


def water_from_segmentation(out: dict) -> tuple[np.ndarray, list[str]]:
    """(water mask, class names found) from a ``semantic``/``oneformer`` result of ``hub_models.infer``."""
    seg = out["segmentation"]
    ids, names = np.unique(seg), out["labels"]  # hub_models lists one name per id, in np.unique order
    if len(ids) != len(names):
        raise ValueError("labels do not match the segmentation ids (instance output is not supported)")
    hit = [(i, n) for i, n in zip(ids, names) if WATER_TERMS & {t.strip().lower() for t in n.split(",")}]
    return np.isin(seg, [i for i, _ in hit]), [n for _, n in hit]


def shoreline(mask: np.ndarray) -> np.ndarray:
    """Outline of the region, without the photo's own frame edge.

    It is the outline of what is VISIBLE as water, so it also runs around anything standing in front of the water.
    """
    p = np.pad(mask, 1, mode="edge")  # edge padding: the frame never counts as a shore
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inner


def detect_water(image: Image.Image, key: str = DEFAULT_MODEL, loaded: Any = None) -> dict:
    """Run a hub segmenter on one photo. Pass ``loaded`` (``hub_models.load(key)``) to reuse a model."""
    from engine.multiengine import hub_models

    if key not in hub_models.BY_KEY:
        choices = sorted(k for k, m in hub_models.BY_KEY.items() if m.task in ("semantic", "oneformer"))
        raise ValueError(f"unknown model {key!r}; water segmenters: {choices}")
    spec = hub_models.BY_KEY[key]
    if spec.task not in ("semantic", "oneformer"):
        raise ValueError(f"{key}: task {spec.task!r} has no water classes; use a semantic ADE20K segmenter")
    mask, names = water_from_segmentation(hub_models.infer(key, loaded or hub_models.load(key), [image]))
    return {
        "mask": mask,
        "shoreline": shoreline(mask),
        "labels": names,
        "area_fraction": float(mask.mean()),  # of this photo, not of the water body
        # a segmenter's output is a prediction (INFERRED in world_ir terms), never an OBSERVED measurement
        "prediction": {"model": key, "repo": spec.repo, "revision": spec.revision, "confidence": None,
                       "provenance": "INFERRED"},
    }
