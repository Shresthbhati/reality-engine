"""The water-body record in a world (W1: static surface and appearance).

A water body is an ``EntityType.WATER`` entity -- a new one, or one already there (an OSM polygon). The record lives in
``custom_properties["water"]``. Depth, volume and surface area need a measurement that no photo gives, so they are
recorded as unknown; there is no parameter to fill them with.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from provenance import Provenance

from .schema_v1 import Entity, EntityType, Geometry, GeometryType, Material, Vector3
from .statement_state import StatementState
from .world_v1 import WorldIR


def captured_appearance(views: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict | None:
    """Median colour of the water pixels in ``(RGB array, water mask)`` photos.

    Arrays are 8-bit integers (0-255, as decoded photos are) or floats already in 0-1; anything else is refused
    rather than rescaled by a guess. This is what the camera saw, reflections and sky included -- not the colour
    of the water itself.
    """
    chunks: list[np.ndarray] = []
    photos = 0
    for rgb, mask in views:
        if not mask.any():
            continue
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[:2] != mask.shape:
            raise ValueError(f"photo {arr.shape} does not match its mask {mask.shape}")
        vals = arr[mask][:, :3].astype(float)
        if np.issubdtype(arr.dtype, np.floating):
            if not np.isfinite(vals).all() or vals.min() < 0.0 or vals.max() > 1.0:
                raise ValueError("float photos must already be in 0-1; refusing to guess a scale")
        elif np.issubdtype(arr.dtype, np.integer):
            if vals.size and vals.max() > 255:
                raise ValueError("integer photos must be 8-bit (0-255); refusing to guess a scale")
            vals = vals / 255.0
        else:
            raise ValueError(f"photo dtype {arr.dtype} has no defined colour scale")
        chunks.append(vals)
        photos += 1
    if not chunks:
        return None
    every = np.concatenate(chunks)
    return {"color_rgb": np.median(every, axis=0).tolist(), "pixels": int(len(every)), "photos": photos}


def record_water_body(
    world: WorldIR,
    level: dict,
    *,
    detections: Sequence[dict] = (),
    appearance: dict | None = None,
    entity: Entity | None = None,
    units: str = "",
    metric_status: str = "",
    evidence_ids: Sequence[str] = (),
) -> Entity:
    """Put a water body in ``world``: ``level`` from ``geometry.water.water_level``, ``detections`` from
    ``perception.water.detect_water``. ``units``/``metric_status`` are those of the reconstruction, never assumed."""
    created = entity is None
    if created:
        if not detections:
            raise ValueError("a new water body needs a detection to say it is there")
        entity = Entity(type=EntityType.WATER, name="water body", provenance=Provenance.INFERRED,
                        statement_state=StatementState.INFERRED, semantic_labels=["water"])
    elif entity.type != EntityType.WATER:
        raise ValueError(f"{entity.id} is {entity.type}, not water")

    known = level.get("level") is not None
    if known and ("bounds_min" not in level or "bounds_max" not in level):
        raise ValueError("a known level needs the supporting points' bounds (bounds_min/bounds_max)")
    record = {
        "water_level": {k: level.get(k) for k in ("level", "basis", "reason", "up", "std", "tolerance", "points", "inliers")},
        "units": units,
        "metric_status": metric_status,
        "depth": None,
        "volume": None,
        "surface_area": None,
        "unknown_because": "no depth, volume or area measurement; the supporting points do not bound the water body",
        "predictions": [{**d["prediction"], "labels": d["labels"], "area_fraction": d["area_fraction"]} for d in detections],
        "captured_appearance": appearance,
        "simulation_level": "W1 static surface",
    }
    entity.custom_properties = {**entity.custom_properties, "water": record}

    if known:
        lo, hi = level["bounds_min"], level["bounds_max"]
        geometry = Geometry(
            id=f"geom-{entity.id}-water", type=GeometryType.PLANE, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
            provenance=Provenance.ESTIMATED, units=units, metric_status=metric_status, evidence_ids=list(evidence_ids),
        )
        world.geometries[geometry.id] = geometry
        if geometry.id not in entity.geometry_ids:
            # A pre-existing body's outline (e.g. an OSM footprint, in its own frame) stays first -- exporters use
            # the first BOX/PLANE geometry as the extent. The plane from supporting points is appended, and only a
            # body created here (no prior frame to clobber) gets a transform position from those points.
            entity.geometry_ids = ([geometry.id, *entity.geometry_ids] if created
                                   else [*entity.geometry_ids, geometry.id])
        if created:
            centre = (np.add(lo, hi) / 2.0).tolist()
            entity.transform = {**(entity.transform or {}), "position": dict(zip("xyz", centre))}

    if appearance:
        material = Material(
            id=f"mat-{entity.id}-water", name="water surface as photographed", class_name="water",
            color_rgb=tuple(appearance["color_rgb"]), provenance=Provenance.ESTIMATED,
        )
        world.materials[material.id] = material  # roughness, refraction, density: unknown, left unset
        if material.id not in entity.material_ids:
            entity.material_ids = [*entity.material_ids, material.id]

    world.entities[entity.id] = entity
    return entity
