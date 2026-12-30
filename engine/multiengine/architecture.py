"""Architectural geometry reconstruction: detect roofs, columns, beams,
stairs, facades and openings from fused geometry, validate structural
consistency, and export detected architecture as WorldIR entities.

CPU-only, deterministic, raises :class:`ValueError` on malformed input.
No neural inference, no model downloads, no GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from engine.math import Vec3
from provenance import Provenance
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Material,
)

if False:  # TYPE_CHECKING only, avoids any import cycle
    from world_ir.world_v1 import WorldIR  # noqa: F401

UP = Vec3(0.0, 1.0, 0.0)

#: A plane whose normal is within 15 deg of up is treated as horizontal.
_HORIZ_COS = math.cos(math.radians(15.0))
#: A plane whose normal is within 15 deg of the horizontal is treated as vertical.
_VERT_SIN = math.sin(math.radians(15.0))
#: Two planes are the same direction when their normals are within 5 deg.
_SAME_DIR_DEG = 5.0
#: Two coplanar planes merge when their offsets differ by under 2 cm.
_COPLANAR_D_M = 0.02
#: An opening sits "on" a facade plane when within 5 cm.
_ON_PLANE_D_M = 0.05
#: Minimum face area (m^2) for a fitted plane to count as roof/facade.
_MIN_PLANE_AREA_M2 = 0.1

#: Column: vertical thin extrusion (x and z under this, y over this).
_COLUMN_MAX_WIDTH_M = 0.6
_COLUMN_MIN_HEIGHT_M = 1.0
#: Beam: horizontal extrusion (y under this, one horizontal extent over this).
_BEAM_MAX_HEIGHT_M = 0.6
_BEAM_MIN_LENGTH_M = 1.0
#: Stair tread: thin vertically, extends horizontally.
_STAIR_MAX_TREAD_HEIGHT_M = 0.35
_STAIR_MIN_RISE_M = 0.15


@dataclass(frozen=True)
class PlaneCandidate:
    """One detected architectural element.

    ``candidate_type`` is one of ``roof``, ``facade``, ``column``,
    ``beam``, ``stair``, ``opening``, ``structural``.  Bounds are the
    axis-aligned box of the element's support in world coordinates.
    ``provenance`` defaults to ESTIMATED because fitted elements are
    hypotheses fitted to fused geometry, never direct observations.
    """

    id: str
    normal: Vec3  # unit normal / primary axis
    d: float  # plane equation: normal · x + d = 0
    centroid: Vec3
    bounds_min: Vec3
    bounds_max: Vec3
    inlier_count: int
    rms_distance: float
    coverage_fraction: float
    candidate_type: str
    provenance: Provenance = Provenance.ESTIMATED
    confidence: float | None = None


@dataclass(frozen=True)
class ArchitectureResult:
    """Detected architectural elements from fused geometry."""

    roof_planes: list[PlaneCandidate]
    facade_planes: list[PlaneCandidate]
    columns: list[PlaneCandidate]
    beams: list[PlaneCandidate]
    stairs: list[PlaneCandidate]
    openings: list[PlaneCandidate]
    structural_elements: list[PlaneCandidate]  # columns + beams
    confidence: float | None
    provenance: Provenance = Provenance.ESTIMATED


def _resolve_geometries(world_ir, geometry_list) -> list[Geometry]:
    """Resolve ``geometry_list`` (Geometry objects or geometry-id strings) to Geometry instances."""
    geometries: list[Geometry] = []
    seen: set[str] = set()
    for item in geometry_list:
        geom: Geometry | None = None
        if isinstance(geom := item, Geometry):
            pass
        elif isinstance(item, str):
            if world_ir is None:
                continue
            geom = world_ir.geometries.get(item)
        else:
            continue
        if geom is None or geom.id in seen:
            continue
        seen.add(geom.id)
        geometries.append(geom)
    return geometries


def _face_planes(geom: Geometry, plane_index: int) -> tuple[list[PlaneCandidate], int]:
    """The six axis-aligned face planes of a geometry's bounds."""
    if geom.bounds_min is None or geom.bounds_max is None:
        return [], plane_index
    lo = (geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z)
    hi = (geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z)
    if not all(math.isfinite(v) for v in lo + hi):
        return [], plane_index
    faces: list[tuple[Vec3, float, Vec3, Vec3]] = []
    faces.append((Vec3(-1.0, 0.0, 0.0), lo[0], Vec3(lo[0], lo[1], lo[2]), Vec3(lo[0], hi[1], hi[2])))
    faces.append((Vec3(1.0, 0.0, 0.0), -hi[0], Vec3(hi[0], lo[1], lo[2]), Vec3(hi[0], hi[1], hi[2])))
    faces.append((Vec3(0.0, -1.0, 0.0), lo[1], Vec3(lo[0], lo[1], lo[2]), Vec3(hi[0], lo[1], hi[2])))
    faces.append((Vec3(0.0, 1.0, 0.0), -hi[1], Vec3(lo[0], hi[1], lo[2]), Vec3(hi[0], hi[1], hi[2])))
    faces.append((Vec3(0.0, 0.0, -1.0), lo[2], Vec3(lo[0], lo[1], lo[2]), Vec3(hi[0], hi[1], lo[2])))
    faces.append((Vec3(0.0, 0.0, 1.0), -hi[2], Vec3(lo[0], lo[1], hi[2]), Vec3(hi[0], hi[1], hi[2])))
    out: list[PlaneCandidate] = []
    for normal, d, fmin, fmax in faces:
        nx, ny = abs(normal.x), abs(normal.y)
        if nx > 0.5:
            area = (fmax.y - fmin.y) * (fmax.z - fmin.z)
        elif ny > 0.5:
            area = (fmax.x - fmin.x) * (fmax.z - fmin.z)
        else:
            area = (fmax.x - fmin.x) * (fmax.y - fmin.y)
        if area <= 0.0:
            continue
        centroid = Vec3((fmin.x + fmax.x) / 2.0, (fmin.y + fmax.y) / 2.0, (fmin.z + fmax.z) / 2.0)
        out.append(
            PlaneCandidate(
                id=f"plane-{plane_index}",
                normal=normal,
                d=float(d),
                centroid=centroid,
                bounds_min=fmin,
                bounds_max=fmax,
                inlier_count=0,
                rms_distance=0.0,
                coverage_fraction=float(area),
                candidate_type="wall",
            )
        )
        plane_index += 1
    return out, plane_index


def _collect_face_planes(geometries: list[Geometry]) -> list[PlaneCandidate]:
    """Collect every face plane from every geometry, deduplicated by geometry id."""
    planes: list[PlaneCandidate] = []
    plane_index = 0
    seen: set[str] = set()
    for geom in geometries:
        if geom.id in seen:
            continue
        seen.add(geom.id)
        new_planes, plane_index = _face_planes(geom, plane_index)
        planes.extend(new_planes)
    return planes


def _canonical_axis(n: np.ndarray) -> np.ndarray:
    """Unit normal with its largest component forced positive (sign-invariant axis)."""
    n = n / float(np.linalg.norm(n))
    axis = int(np.argmax(np.abs(n)))
    if n[axis] < 0.0:
        n = -n
    return n


def _angle_between_deg(n1: np.ndarray, n2: np.ndarray) -> float:
    dot = float(np.clip(n1.dot(n2), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def _sign_align_normal(n: np.ndarray, d: float, ref: np.ndarray) -> tuple[np.ndarray, float]:
    """Orient normal so its dot with ``ref`` is positive (canonical plane sign)."""
    if float(n.dot(ref)) < 0.0:
        return -n, -d
    return n, d


def _offset_of(p: PlaneCandidate, ref: np.ndarray) -> float:
    return float(p.d)


def _merge_coplanar(planes: list[PlaneCandidate]) -> list[PlaneCandidate]:
    """Merge coplanar face planes; keep distinct parallel planes (opposite walls)."""
    if not planes:
        return []
    arrs = [np.array([p.normal.x, p.normal.y, p.normal.z]) for p in planes]
    canons = [_canonical_axis(a) for a in arrs]
    groups: list[list[int]] = []
    group_refs: list[np.ndarray] = []
    for idx in range(len(planes)):
        placed = False
        for gi, group in enumerate(groups):
            if _angle_between_deg(canons[idx], group_refs[gi]) < _SAME_DIR_DEG:
                group.append(idx)
                placed = True
                break
        if not placed:
            groups.append([idx])
            group_refs.append(canons[idx])
    merged: list[PlaneCandidate] = []
    for gi, group in enumerate(groups):
        ref = group_refs[gi]
        aligned: list[tuple[float, PlaneCandidate]] = []
        for j in group:
            p = planes[j]
            n = np.array([p.normal.x, p.normal.y, p.normal.z])
            _, dd = _sign_align_normal(n, p.d, ref)
            aligned.append((dd, p))
        aligned.sort(key=lambda t: t[0])
        kept: list[PlaneCandidate] = []
        for dd, p in aligned:
            if kept and abs(dd - _offset_of(kept[-1], ref)) < _COPLANAR_D_M:
                if p.coverage_fraction > kept[-1].coverage_fraction:
                    kept[-1] = p
            else:
                kept.append(p)
        merged.extend(kept)
    return merged


def _wall_basis(normal: Vec3) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes; the second axis is world-up projected out."""
    n = np.array([normal.x, normal.y, normal.z])
    n = n / float(np.linalg.norm(n))
    up = np.array([0.0, 1.0, 0.0])
    h = np.cross(up, n)
    h_len = float(np.linalg.norm(h))
    if h_len < 1e-9:
        h = np.array([1.0, 0.0, 0.0])
    else:
        h = h / h_len
    v = np.cross(n, h)
    return h, v


def _detect_extrusions(
    geometries: list[Geometry],
    global_max_y: float = float("inf"),
) -> tuple[
    list[PlaneCandidate],
    list[PlaneCandidate],
    list[PlaneCandidate],
    set[str],
]:
    """Detect columns, beams, and stairs from geometry bounds (extrusions).

    Returns ``(columns, beams, stairs, used_ids)`` where ``used_ids`` is the set of
    geometry ids already classified as an extrusion (so they are excluded from
    face-plane collection). Geometries whose top sits at the global maximum height
    are treated as roof candidates, not beams.
    """
    columns: list[PlaneCandidate] = []
    beams: list[PlaneCandidate] = []
    used_ids: set[str] = set()

    for geom in geometries:
        if geom.bounds_min is None or geom.bounds_max is None:
            continue
        lo = (geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z)
        hi = (geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z)
        dx = hi[0] - lo[0]
        dy = hi[1] - lo[1]
        dz = hi[2] - lo[2]
        centroid = Vec3((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0)

        # Column: vertical thin extrusion.
        if dx < _COLUMN_MAX_WIDTH_M and dz < _COLUMN_MAX_WIDTH_M and dy > _COLUMN_MIN_HEIGHT_M:
            columns.append(
                PlaneCandidate(
                    id=f"col-{geom.id}",
                    normal=UP,
                    d=-centroid.y,
                    centroid=centroid,
                    bounds_min=geom.bounds_min,
                    bounds_max=geom.bounds_max,
                    inlier_count=0,
                    rms_distance=0.0,
                    coverage_fraction=float(dx * dz),
                    candidate_type="column",
                )
            )
            used_ids.add(geom.id)
            continue

        # Beam: horizontal extrusion (thin vertically, long horizontally).
        # Skip geometries at the global max height: they are roof candidates, not beams.
        if hi[1] < global_max_y - 0.05 and dy < _BEAM_MAX_HEIGHT_M and max(dx, dz) > _BEAM_MIN_LENGTH_M:
            normal = Vec3(1.0, 0.0, 0.0) if dx >= dz else Vec3(0.0, 0.0, 1.0)
            beams.append(
                PlaneCandidate(
                    id=f"beam-{geom.id}",
                    normal=normal,
                    d=-(normal.x * centroid.x + normal.y * centroid.y + normal.z * centroid.z),
                    centroid=centroid,
                    bounds_min=geom.bounds_min,
                    bounds_max=geom.bounds_max,
                    inlier_count=0,
                    rms_distance=0.0,
                    coverage_fraction=float(max(dx, dz) * dy),
                    candidate_type="beam",
                )
            )
            used_ids.add(geom.id)
            continue

    # Stairs: thin horizontal treads at ascending heights.
    treads: list[Geometry] = []
    for geom in geometries:
        if geom.id in used_ids or geom.bounds_min is None or geom.bounds_max is None:
            continue
        lo = (geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z)
        hi = (geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z)
        dy = hi[1] - lo[1]
        dx = hi[0] - lo[0]
        dz = hi[2] - lo[2]
        if dy < _STAIR_MAX_TREAD_HEIGHT_M and max(dx, dz) > 0.3:
            treads.append(geom)

    stairs: list[PlaneCandidate] = []
    if len(treads) >= 2:
        treads.sort(key=lambda g: g.bounds_min.y)
        is_stair = all(
            treads[i + 1].bounds_min.y > treads[i].bounds_min.y + _STAIR_MIN_RISE_M
            for i in range(len(treads) - 1)
        )
        if is_stair:
            for geom in treads:
                lo = (geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z)
                hi = (geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z)
                centroid = Vec3(
                    (lo[0] + hi[0]) / 2.0,
                    (lo[1] + hi[1]) / 2.0,
                    (lo[2] + hi[2]) / 2.0,
                )
                stairs.append(
                    PlaneCandidate(
                        id=f"stair-{geom.id}",
                        normal=UP,
                        d=-centroid.y,
                        centroid=centroid,
                        bounds_min=geom.bounds_min,
                        bounds_max=geom.bounds_max,
                        inlier_count=0,
                        rms_distance=0.0,
                        coverage_fraction=float((hi[0] - lo[0]) * (hi[2] - lo[2])),
                        candidate_type="stair",
                    )
                )

    return columns, beams, stairs, used_ids


def _classify_architecture_planes(
    planes: list[PlaneCandidate],
    columns: list[PlaneCandidate],
    beams: list[PlaneCandidate],
) -> tuple[list[PlaneCandidate], list[PlaneCandidate]]:
    """Split face planes into roofs and facades by orientation and height."""
    highest_extrusion = max(
        [c.centroid.y for c in (*columns, *beams)], default=float("-inf")
    )

    roof_planes: list[PlaneCandidate] = []
    facade_planes: list[PlaneCandidate] = []

    for p in planes:
        if abs(p.normal.y) > _HORIZ_COS and p.coverage_fraction >= _MIN_PLANE_AREA_M2:
            # Horizontal plane: roof if above all extrusions.
            if p.centroid.y > highest_extrusion + 0.1:
                roof_planes.append(replace(p, candidate_type="roof"))
        elif abs(p.normal.y) < _VERT_SIN and p.coverage_fraction >= _MIN_PLANE_AREA_M2:
            # Vertical plane: facade.
            facade_planes.append(replace(p, candidate_type="facade"))

    return roof_planes, facade_planes


def _detect_openings(
    facade_planes: list[PlaneCandidate], geometries: list[Geometry]
) -> list[PlaneCandidate]:
    """Find door/window openings: small boxes sitting on a facade plane."""
    openings: list[PlaneCandidate] = []
    opening_index = 0
    for facade in facade_planes:
        n_arr = np.array([facade.normal.x, facade.normal.y, facade.normal.z])
        h_axis, v_axis = _wall_basis(facade.normal)
        f_cent = np.array([facade.centroid.x, facade.centroid.y, facade.centroid.z])
        f_lo = np.array([facade.bounds_min.x, facade.bounds_min.y, facade.bounds_min.z])
        f_hi = np.array([facade.bounds_max.x, facade.bounds_max.y, facade.bounds_max.z])
        w_hmin = float(np.dot(f_lo - f_cent, h_axis))
        w_hmax = float(np.dot(f_hi - f_cent, h_axis))
        w_vmin = float(np.dot(f_lo - f_cent, v_axis))
        w_vmax = float(np.dot(f_hi - f_cent, v_axis))
        w_h_extent = w_hmax - w_hmin
        w_v_extent = w_vmax - w_vmin
        for geom in geometries:
            if geom.bounds_min is None or geom.bounds_max is None:
                continue
            g_min = np.array([geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z])
            g_max = np.array([geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z])
            g_cent = (g_min + g_max) / 2.0
            if abs(float(n_arr.dot(g_cent) + facade.d)) > _ON_PLANE_D_M:
                continue
            g_h = float(np.dot(g_max - g_min, h_axis))
            g_v = float(np.dot(g_max - g_min, v_axis))
            if g_h <= 0.01 or g_v <= 0.01:
                continue
            g_hmin = float(np.dot(g_min - f_cent, h_axis))
            g_hmax = float(np.dot(g_max - f_cent, h_axis))
            g_vmin = float(np.dot(g_min - f_cent, v_axis))
            g_vmax = float(np.dot(g_max - f_cent, v_axis))
            if not (g_h < w_h_extent - 0.05 and g_v < w_v_extent - 0.05):
                continue
            if not (g_hmax > w_hmin + 0.02 and g_hmin < w_hmax - 0.02):
                continue
            if not (g_vmax > w_vmin + 0.02 and g_vmin < w_vmax - 0.02):
                continue
            o_min = Vec3(float(g_min[0]), float(g_min[1]), float(g_min[2]))
            o_max = Vec3(float(g_max[0]), float(g_max[1]), float(g_max[2]))
            o_cent = Vec3(float(g_cent[0]), float(g_cent[1]), float(g_cent[2]))
            openings.append(
                PlaneCandidate(
                    id=f"opening-{opening_index}",
                    normal=Vec3(float(n_arr[0]), float(n_arr[1]), float(n_arr[2])),
                    d=float(facade.d),
                    centroid=o_cent,
                    bounds_min=o_min,
                    bounds_max=o_max,
                    inlier_count=0,
                    rms_distance=0.0,
                    coverage_fraction=0.0,
                    candidate_type="opening",
                )
            )
            opening_index += 1
    return openings


def detect_architecture(world_ir, geometry_list) -> ArchitectureResult:
    """Detect roofs, columns, beams, stairs, facades and openings from fused geometry.

    ``world_ir`` is a :class:`WorldIR` (used to resolve geometry-id strings).
    ``geometry_list`` is a list of :class:`Geometry` objects or geometry-id strings.
    Raises :class:`ValueError` on malformed input. With no usable geometry returns
    an empty result with ``confidence=None``.
    """
    if world_ir is None:
        raise ValueError("world_ir is required")
    if geometry_list is None or not isinstance(geometry_list, (list, tuple)):
        raise ValueError("geometry_list must be a list of Geometry objects or geometry ids")

    geometries = _resolve_geometries(world_ir, list(geometry_list))

    empty = ArchitectureResult(
        roof_planes=[],
        facade_planes=[],
        columns=[],
        beams=[],
        stairs=[],
        openings=[],
        structural_elements=[],
        confidence=None,
    )

    if not geometries:
        return empty

    global_max_y = max(
        (g.bounds_max.y for g in geometries if g.bounds_max), default=float("-inf")
    )

    # Detect extrusions first so their geometries are excluded from face-plane
    # collection (a thin roof slab must not also be classified as a beam).
    columns, beams, stairs, used_ids = _detect_extrusions(geometries, global_max_y)
    structural_elements = [*columns, *beams]

    # Collect face planes only from geometries not already classified as extrusions.
    non_extrusion_geoms = [g for g in geometries if g.id not in used_ids]
    planes = _merge_coplanar(_collect_face_planes(non_extrusion_geoms))
    roof_planes, facade_planes = _classify_architecture_planes(planes, columns, beams)
    openings = _detect_openings(facade_planes, geometries)

    confidences = [
        p.confidence
        for p in (*roof_planes, *facade_planes, *columns, *beams, *stairs)
        if p.confidence is not None
    ]
    confidence = float(sum(confidences) / len(confidences)) if confidences else None

    return ArchitectureResult(
        roof_planes=roof_planes,
        facade_planes=facade_planes,
        columns=columns,
        beams=beams,
        stairs=stairs,
        openings=openings,
        structural_elements=structural_elements,
        confidence=confidence,
    )


def validate_architecture(architecture: ArchitectureResult) -> tuple[bool, list[str], float]:
    """Validate structural consistency of detected architecture.

    Checks: columns are vertical, beams are horizontal, roofs are above walls,
    stairs connect two floors.

    Returns ``(valid, issues, consistency_score)`` where ``consistency_score`` is in [0, 1].
    """
    if architecture is None:
        raise ValueError("architecture is required")

    issues: list[str] = []
    score = 1.0

    # Columns must be vertical.
    for col in architecture.columns:
        if abs(col.normal.y) <= _HORIZ_COS:
            issues.append(
                f"column {col.id} is not vertical (normal.y={col.normal.y:.2f})"
            )
            score -= 0.2

    # Beams must be horizontal.
    for beam in architecture.beams:
        if abs(beam.normal.y) > _VERT_SIN:
            issues.append(
                f"beam {beam.id} is not horizontal (normal.y={beam.normal.y:.2f})"
            )
            score -= 0.2

    # Roofs must be above facades/walls.
    if architecture.roof_planes and architecture.facade_planes:
        highest_facade = max(f.centroid.y for f in architecture.facade_planes)
        for roof in architecture.roof_planes:
            if roof.centroid.y <= highest_facade:
                issues.append(
                    f"roof {roof.id} is not above facades "
                    f"(roof.y={roof.centroid.y:.2f}, highest facade.y={highest_facade:.2f})"
                )
                score -= 0.2

    # Stairs must span enough height to connect two floors.
    for stair in architecture.stairs:
        dy = stair.bounds_max.y - stair.bounds_min.y
        if dy < _STAIR_MIN_RISE_M:
            issues.append(
                f"stair {stair.id} does not span enough height to connect floors"
            )
            score -= 0.15

    score = max(0.0, min(1.0, score))
    valid = len(issues) == 0
    return valid, issues, score


def export_architecture_to_worldir(architecture: ArchitectureResult, world_ir):
    """Export a :class:`ArchitectureResult` as WorldIR entities.

    Creates one Entity per element with ``EntityType.ROOF/COLUMN/BEAM/STAIRS/WALL/OPENING``,
    ``GeometryType.PLANE`` geometry, a default ``Material``, ``Provenance=ESTIMATED``.
    Mutates and returns ``world_ir``. Raises :class:`ValueError` on malformed input.
    """
    if architecture is None:
        raise ValueError("architecture is required")
    if world_ir is None:
        raise ValueError("world_ir is required")

    def _material(name: str, confidence: float | None) -> Material:
        return Material(
            id=f"mat-arch-{name}",
            name=f"{name} material",
            class_name="generic",
            provenance=Provenance.ESTIMATED,
            confidence=confidence,
        )

    def _add_plane_entity(plane: PlaneCandidate, entity_type: EntityType) -> None:
        geometry = Geometry(
            id=f"geom-arch-{plane.id}",
            type=GeometryType.PLANE,
            bounds_min=plane.bounds_min,
            bounds_max=plane.bounds_max,
            provenance=plane.provenance,
            confidence=plane.confidence,
            units="",
            metric_status="relative",
        )
        world_ir.geometries[geometry.id] = geometry
        material = _material(entity_type.value, plane.confidence)
        world_ir.materials[material.id] = material
        entity = Entity(
            id=plane.id,
            type=entity_type,
            geometry_ids=[geometry.id],
            material_ids=[material.id],
            provenance=Provenance.ESTIMATED,
            confidence=plane.confidence,
            confidence_basis="plane_fit_and_extrusion_detection",
        )
        world_ir.entities[entity.id] = entity

    type_map = {
        "roof": EntityType.ROOF,
        "facade": EntityType.WALL,
        "column": EntityType.COLUMN,
        "beam": EntityType.BEAM,
        "stair": EntityType.STAIRS,
        "opening": EntityType.OPENING,
        "structural": EntityType.STRUCTURE,
    }

    for plane in architecture.roof_planes:
        _add_plane_entity(plane, type_map[plane.candidate_type])
    for plane in architecture.facade_planes:
        _add_plane_entity(plane, type_map[plane.candidate_type])
    for plane in architecture.columns:
        _add_plane_entity(plane, type_map[plane.candidate_type])
    for plane in architecture.beams:
        _add_plane_entity(plane, type_map[plane.candidate_type])
    for plane in architecture.stairs:
        _add_plane_entity(plane, type_map[plane.candidate_type])
    for plane in architecture.openings:
        _add_plane_entity(plane, type_map[plane.candidate_type])

    return world_ir
