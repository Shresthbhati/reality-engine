"""World records the job runner builds from its photos (apps.api may not import perception). Never fails the job."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from engine.core.gpu_lock import gpu_lock
from perception.lighting_record import attach_lighting_record
from world_ir.world_v1 import WorldIR

#: environment variable naming the water segmenter the pipeline runs; unset = no model is loaded
ENV_WATER_SEGMENTER = "REALITY_WATER_SEGMENTER"
# ponytail: uncalibrated floor on a photo's predicted water area, so a few stray pixels are not a water body;
# tune against labelled captures (small or distant water below it is missed)
MIN_WATER_FRACTION = 0.005


def record_water(world: WorldIR, photos: Mapping[str, Path], observations: Mapping[str, dict], *, model_key: str,
                 up: Sequence[float] | None, units: str, metric_status: str) -> None:
    """Detect water in the photos and, where any is predicted, add a water body to ``world``.

    ``observations`` maps ``str(photo path)`` to that photo's ``{xy, xyz}``; without them (or ``up``) the level is unknown.
    """
    try:
        from engine.multiengine import hub_models
        from geometry.water import support_points, water_level
        from perception.water import detect_water
        from world_ir.water import captured_appearance, record_water_body

        detections, ids, supports, colours = [], [], [], []
        with gpu_lock():
            loaded = hub_models.load(model_key) if photos else None
            for photo_id, path in photos.items():
                with Image.open(path) as opened:
                    image = opened.convert("RGB")  # not EXIF-rotated: COLMAP's pixel coordinates are not either
                found = detect_water(image, model_key, loaded)
                mask = found["mask"]
                if found["area_fraction"] < MIN_WATER_FRACTION:
                    continue
                detections.append(found)
                ids.append(photo_id)
                colours.append((np.asarray(image), mask))
                if obs := observations.get(str(path)):
                    supports.append((mask, obs["xy"], obs["xyz"]))
            del loaded  # the lock frees cached VRAM on the way out
        if detections:
            record_water_body(world, water_level(support_points(supports), up), detections=detections,
                              appearance=captured_appearance(colours), units=units, metric_status=metric_status,
                              evidence_ids=ids)
        world.metadata["water"] = {"available": True, "model": model_key, "photos": len(photos),
                                   "photos_with_water": len(ids)}
    except Exception as exc:  # noqa: BLE001 -- unknown stays unknown; the failure is on the record
        world.metadata["water"] = {"available": False, "model": model_key, "reason": f"{type(exc).__name__}: {exc}"}


def record_lighting(world: WorldIR, photos: Mapping[str, Path]) -> None:
    """``photos`` maps evidence id to the stored original file."""
    try:
        # ponytail: all originals in memory at once; hand over a lazy mapping if captures reach gigabytes
        attach_lighting_record(world, {photo_id: path.read_bytes() for photo_id, path in photos.items()})
    except Exception as exc:  # noqa: BLE001 -- the world stands; the failure is on the record
        world.metadata["lighting_record_error"] = f"{type(exc).__name__}: {exc}"
