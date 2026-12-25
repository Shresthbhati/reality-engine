"""Shared by the assemblies (switchboard, ceiling fan): sized oriented boxes and the user-specified label."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from provenance import Provenance
from world_ir.schema_v1 import Geometry, GeometryType, Vector3

#: drawn thickness of a plate whose protrusion was not measured, as a share of its shorter side. Never a dimension.
_DISPLAY_THICKNESS = 0.05


def dim(value: Optional[float], metric: bool, basis: str = "photo measurement") -> dict:
    unit = "m" if metric else "model_units"
    if value is None:
        return {"value": None, "unit": unit, "state": "UNKNOWN", "basis": "not measured"}
    return {"value": float(value), "unit": unit, "state": "RECONSTRUCTED", "basis": basis}


def attach_box(build, entity, back_center, right, up, normal, width, height, depth) -> float:
    """Give ``entity`` a ``width x height x depth`` box whose back face is centred on ``back_center``; returns how far
    its front face stands off it. ``depth=None`` draws a thin slab centred ON ``back_center`` (no protrusion is claimed)
    and records that the thickness is for display only."""
    t = float(depth) if depth is not None else _DISPLAY_THICKNESS * min(width, height)
    if depth is None:
        entity.custom_properties["display_thickness"] = {"value": t, "basis": "display only, not measured"}
    axes = np.column_stack([right, up, normal]).astype(float)
    size = np.array([width, height, t], dtype=float)
    centre = np.asarray(back_center, dtype=float) + axes[:, 2] * (t / 2.0 if depth is not None else 0.0)
    half = np.abs(axes) @ size / 2.0                                   # world AABB of the oriented box
    geom = Geometry(id=f"geom-{entity.id}", type=GeometryType.BOX, bounds_min=Vector3(*(float(v) for v in centre - half)),
                    bounds_max=Vector3(*(float(v) for v in centre + half)), provenance=Provenance.RECONSTRUCTED,
                    confidence=entity.confidence)
    entity.geometry_ids = [geom.id]
    entity.transform = {"position": dict(zip("xyz", (float(v) for v in centre))), "rotation": dict(zip("xyzw", (float(v) for v in Rotation.from_matrix(axes).as_quat()))),
                        "scale": dict(zip("xyz", (float(v) for v in size)))}
    build.geometries.append(geom)
    return t if depth is not None else t / 2.0


def label_user(build) -> None:
    """A user-placed assembly is never passed off as observed."""
    for e in build.entities:
        e.provenance = Provenance.GENERATED
        e.observations = []
        e.name = f"{e.name} (user-specified)"
        e.custom_properties["source"] = "user-specified"
        for d in e.custom_properties.get("dimensions", {}).values():
            if d["value"] is not None:
                d.update(state="USER_SPECIFIED", basis="user-specified, not measured")
    for g in build.geometries:
        g.provenance = Provenance.GENERATED
