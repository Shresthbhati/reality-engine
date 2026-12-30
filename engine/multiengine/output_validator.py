"""Output validation for reconstruction completeness and consistency.

Checks that every entity has valid geometry, coordinates are finite,
and references resolve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from world_ir.world_v1 import WorldIR


@dataclass(frozen=True)
class OutputReport:
    """Result of validating reconstruction output completeness."""

    valid: bool
    missing_entities: list[str] = field(default_factory=list)
    invalid_geometries: list[str] = field(default_factory=list)
    inconsistent_coordinates: list[str] = field(default_factory=list)
    validation_stats: dict[str, int] = field(default_factory=dict)


def validate_reconstruction_output(world_ir: WorldIR) -> OutputReport:
    """Validate reconstruction output completeness and consistency.

    Checks:
    - Every entity has valid geometry
    - Coordinates are finite
    - References resolve

    Raises ValueError if world_ir is malformed.
    """
    if not isinstance(world_ir, WorldIR):
        raise ValueError("world_ir must be a WorldIR instance")

    missing_entities: list[str] = []
    invalid_geometries: list[str] = []
    inconsistent_coordinates: list[str] = []
    validation_stats: dict[str, int] = {
        "total_entities": len(world_ir.entities),
        "total_geometries": len(world_ir.geometries),
        "total_materials": len(world_ir.materials),
        "entities_with_geometry": 0,
        "entities_with_valid_coordinates": 0,
    }

    # Check entities have geometry references that resolve
    for entity_id in sorted(world_ir.entities):
        entity = world_ir.entities[entity_id]

        if not entity.geometry_ids:
            missing_entities.append(entity_id)
            continue

        validation_stats["entities_with_geometry"] += 1

        for geom_id in entity.geometry_ids:
            if geom_id not in world_ir.geometries:
                missing_entities.append(f"{entity_id}:geometry:{geom_id}")
                continue

            geometry = world_ir.geometries[geom_id]

            # Geometry must have bounds
            if geometry.bounds_min is None or geometry.bounds_max is None:
                invalid_geometries.append(geom_id)
                continue

            # Check coordinates are finite
            coords_ok = True
            for vector, label in (
                (geometry.bounds_min, "bounds_min"),
                (geometry.bounds_max, "bounds_max"),
            ):
                coords = (vector.x, vector.y, vector.z)
                if any(not math.isfinite(c) for c in coords):
                    inconsistent_coordinates.append(f"{geom_id}:{label}")
                    coords_ok = False
                    break

            if coords_ok:
                validation_stats["entities_with_valid_coordinates"] += 1

            # Check bounds are not inverted
            lo = (geometry.bounds_min.x, geometry.bounds_min.y, geometry.bounds_min.z)
            hi = (geometry.bounds_max.x, geometry.bounds_max.y, geometry.bounds_max.z)
            if any(h < low for h, low in zip(hi, lo)):
                invalid_geometries.append(geom_id)

    # Check material references resolve
    for entity_id in sorted(world_ir.entities):
        entity = world_ir.entities[entity_id]
        for mat_id in entity.material_ids:
            if mat_id not in world_ir.materials:
                missing_entities.append(f"{entity_id}:material:{mat_id}")

    # Check surface references resolve
    for entity_id in sorted(world_ir.entities):
        entity = world_ir.entities[entity_id]
        for surf_id in entity.surface_ids:
            if surf_id not in world_ir.surfaces:
                missing_entities.append(f"{entity_id}:surface:{surf_id}")

    valid = (
        len(missing_entities) == 0
        and len(invalid_geometries) == 0
        and len(inconsistent_coordinates) == 0
    )

    return OutputReport(
        valid=valid,
        missing_entities=missing_entities,
        invalid_geometries=invalid_geometries,
        inconsistent_coordinates=inconsistent_coordinates,
        validation_stats=validation_stats,
    )
