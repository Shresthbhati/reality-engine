"""Promote B1 plane detection results into WorldIR entities.

Every promoted entity carries:
- Provenance=ESTIMATED (lifted/fitted, never OBSERVED truth)
- GeometryType.PLANE
- units="" / metric_status="relative" (SfM gauge, never metres)
- confidence=None (unmeasured)
Planes with zero inliers are rejected.
"""

from __future__ import annotations

from reconstruction.plane_detection import WORLD_UP, classify_orientations
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Provenance,
    Vector3,
)
from world_ir.world_v1 import WorldIR

_ETYPE_BY_LABEL = {
    "wall": EntityType.WALL,
    "floor": EntityType.FLOOR,
    "ceiling": EntityType.CEILING,
    "support_surface": EntityType.SUPPORT_SURFACE,
    "unknown": EntityType.UNKNOWN,
}


def validate_planes(result) -> list[str]:
    """Return rejection reasons for invalid planes (zero inliers, degenerate).

    Does not raise; callers decide whether to skip or abort.
    """
    reasons: list[str] = []
    for p in result.planes:
        if p.face_inlier_count == 0:
            reasons.append(f"plane {p.plane_id}: zero inlier faces")
        if p.vertex_inlier_count < 3:
            reasons.append(f"plane {p.plane_id}: degenerate vertex count {p.vertex_inlier_count}")
    return reasons


def promote_planes_to_worldir(
    world: WorldIR,
    result,
    vertices,
    faces,
    *,
    up: tuple[float, float, float] = WORLD_UP,
) -> list[str]:
    """Promote fitted planes into canonical WorldIR entities.

    Rejects planes with zero inliers. Every promoted entity carries
    Provenance=ESTIMATED, GeometryType.PLANE, SfM gauge units, confidence=None.
    Returns the list of promoted entity ids.
    """
    import numpy as np

    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    labels = classify_orientations(planes=result.planes, up=up)
    entity_ids: list[str] = []

    for p, label in zip(result.planes, labels):
        if p.face_inlier_count == 0:
            continue
        etype = _ETYPE_BY_LABEL[label]
        geometry = Geometry(
            id=f"geom-{p.plane_id}",
            type=GeometryType.PLANE,
            bounds_min=Vector3(*p.bounds_min),
            bounds_max=Vector3(*p.bounds_max),
            vertex_count=p.vertex_inlier_count,
            triangle_count=p.face_inlier_count,
            provenance=Provenance.ESTIMATED,
            units="",
            metric_status="relative",
            evidence_ids=[],
        )
        world.geometries[geometry.id] = geometry
        entity = Entity(
            id=p.plane_id,
            type=etype,
            name=f"{label} {p.plane_id}",
            geometry_ids=[geometry.id],
            custom_properties={
                "plane_normal": list(p.normal),
                "plane_d": p.d,
                "face_inlier_count": p.face_inlier_count,
                "vertex_inlier_count": p.vertex_inlier_count,
                "coverage_fraction": p.coverage_fraction,
                "rms_distance_gauge": p.rms_distance,
                "area_estimate_gauge2": p.area_estimate_gauge2,
                "centroid": list(p.centroid),
                "orientation_label": label,
                "fitted_from": "fused_mesh_ransac",
                "scale_state": "SFM_GAUGE",
                "units": "sfm_gauge",
            },
            confidence=None,
            provenance=Provenance.ESTIMATED,
        )
        world.entities[entity.id] = entity
        entity_ids.append(entity.id)
    return entity_ids
