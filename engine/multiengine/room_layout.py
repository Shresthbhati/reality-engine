"""Room and interior reconstruction: detect floor/ceiling/wall planes from fused geometry,
validate room topology, and export detected rooms as WorldIR entities.

Everything is CPU-only, deterministic, and raises :class:`ValueError` on malformed input.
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
    Relationship,
    RelationshipKind,
)

if False:  # TYPE_CHECKING only, avoids any import cycle
    from world_ir.world_v1 import WorldIR  # noqa: F401


#: Canonical "up" axis after frame canonicalization (vertical_slice stage 2.5: dominant plane -> +Y).
UP = Vec3(0.0, 1.0, 0.0)

#: A plane whose normal is within 15 deg of up is treated as horizontal (floor/ceiling).
_HORIZ_COS = math.cos(math.radians(15.0))
#: A plane whose normal is within 15 deg of the horizontal is treated as vertical (wall).
_VERT_SIN = math.sin(math.radians(15.0))

#: Two planes are the same direction when their normals are within 5 deg.
_SAME_DIR_DEG = 5.0
#: Two coplanar planes merge when their offsets differ by under 2 cm (sign-aligned).
_COPLANAR_D_M = 0.02
#: A wall and an opening are "on the same plane" when within 5 cm.
_ON_PLANE_D_M = 0.05
#: Two wall bounds are "meeting at a corner" when within 10 cm.
_CORNER_D_M = 0.10
#: Minimum face area (m^2) for a fitted plane to count as a floor/ceiling/wall.
#: Removes thin edge-strips that box face extraction emits on wall thickness.
_MIN_PLANE_AREA_M2 = 0.1
#: A wall bottom within 40 cm of the floor level reads as a door rather than a window.
_DOOR_FLOOR_D_M = 0.40


@dataclass(frozen=True)
class PlaneCandidate:
    """One fitted plane with its classification and measured support.

    ``plane_type`` is one of ``floor``, ``ceiling``, ``wall``, ``door``,
    ``window``.  Bounds are the axis-aligned box of the plane's face
    support in world coordinates.  ``provenance`` defaults to ESTIMATED
    because fitted face planes are hypotheses fitted to fused geometry,
    never direct observations.
    """

    id: str
    normal: Vec3  # unit normal
    d: float  # plane equation: normal · x + d = 0
    centroid: Vec3
    bounds_min: Vec3
    bounds_max: Vec3
    inlier_count: int
    rms_distance: float
    coverage_fraction: float
    plane_type: str
    provenance: Provenance = Provenance.ESTIMATED
    confidence: float | None = None


@dataclass(frozen=True)
class RoomLayout:
    """Detected room interior: planes, openings, boundaries, and an overall confidence."""

    floor_planes: list[PlaneCandidate]
    ceiling_planes: list[PlaneCandidate]
    wall_planes: list[PlaneCandidate]
    door_openings: list[PlaneCandidate]
    window_openings: list[PlaneCandidate]
    room_boundaries: list[list[Vec3]]  # one 2D floor polygon per room (XZ corners)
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


def _face_planes(geom: Geometry, plane_index: int) -> list[PlaneCandidate]:
    """The six axis-aligned face planes of a geometry's bounds.

    Each face is a real planar surface of the geometry; fitting a plane to it is
    deterministic and avoids the spurious diagonal planes that RANSAC-on-corner
    sampling produces for box-bounded geometry. Returns one PlaneCandidate per face.
    """
    if geom.bounds_min is None or geom.bounds_max is None:
        return []
    lo = (geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z)
    hi = (geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z)
    if not all(math.isfinite(v) for v in lo + hi):
        return []
    faces: list[tuple[Vec3, float, Vec3, Vec3]] = []  # normal, d, face bounds min/max
    # x = lo / x = hi
    faces.append((Vec3(-1.0, 0.0, 0.0), lo[0], Vec3(lo[0], lo[1], lo[2]), Vec3(lo[0], hi[1], hi[2])))
    faces.append((Vec3(1.0, 0.0, 0.0), -hi[0], Vec3(hi[0], lo[1], lo[2]), Vec3(hi[0], hi[1], hi[2])))
    # y = lo / y = hi
    faces.append((Vec3(0.0, -1.0, 0.0), lo[1], Vec3(lo[0], lo[1], lo[2]), Vec3(hi[0], lo[1], hi[2])))
    faces.append((Vec3(0.0, 1.0, 0.0), -hi[1], Vec3(lo[0], hi[1], lo[2]), Vec3(hi[0], hi[1], hi[2])))
    # z = lo / z = hi
    faces.append((Vec3(0.0, 0.0, -1.0), lo[2], Vec3(lo[0], lo[1], lo[2]), Vec3(hi[0], hi[1], lo[2])))
    faces.append((Vec3(0.0, 0.0, 1.0), -hi[2], Vec3(lo[0], lo[1], hi[2]), Vec3(hi[0], hi[1], hi[2])))
    out: list[PlaneCandidate] = []
    for normal, d, fmin, fmax in faces:
        # True area of this face: product of its two in-plane extents.
        nx, ny = abs(normal.x), abs(normal.y)
        if nx > 0.5:
            area = (fmax.y - fmin.y) * (fmax.z - fmin.z)
        elif ny > 0.5:
            area = (fmax.x - fmin.x) * (fmax.z - fmin.z)
        else:
            area = (fmax.x - fmin.x) * (fmax.y - fmin.y)
        # skip degenerate (zero-area) faces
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
                plane_type="wall",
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


def _merge_coplanar(planes: list[PlaneCandidate]) -> list[PlaneCandidate]:
    """Merge coplanar face planes; keep distinct parallel planes (opposite walls).

    Grouping is by sign-invariant axis so the two opposite faces of a thin slab
    (e.g. a wall's front and back) fall in one group and are merged when within
    ``_COPLANAR_D_M``.
    """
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
                # Coplanar duplicate (opposite faces of a thin slab): keep larger face.
                if p.coverage_fraction > kept[-1].coverage_fraction:
                    kept[-1] = p
            else:
                kept.append(p)
        merged.extend(kept)
    return merged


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


def _classify_planes(
    planes: list[PlaneCandidate],
) -> tuple[list[PlaneCandidate], list[PlaneCandidate], list[PlaneCandidate]]:
    """Split planes into floors, ceilings, and walls by orientation and height."""
    # Only planes with real surface area count; drops thin edge-strips from wall thickness.
    horiz = [p for p in planes
             if abs(p.normal.y) > _HORIZ_COS and p.coverage_fraction >= _MIN_PLANE_AREA_M2]
    vert = [p for p in planes
            if abs(p.normal.y) < _VERT_SIN and p.coverage_fraction >= _MIN_PLANE_AREA_M2]

    floor_planes: list[PlaneCandidate] = []
    ceiling_planes: list[PlaneCandidate] = []
    if len(horiz) >= 2:
        by_y = sorted(horiz, key=lambda p: p.centroid.y)
        floor_planes = [replace(by_y[0], plane_type="floor")]
        ceiling_planes = [replace(by_y[-1], plane_type="ceiling")]
    elif len(horiz) == 1:
        p = horiz[0]
        n_above = sum(1 for q in planes if q.centroid.y > p.centroid.y + 0.01)
        n_below = sum(1 for q in planes if q.centroid.y < p.centroid.y - 0.01)
        if n_above > n_below:
            floor_planes = [replace(p, plane_type="floor")]  # below most planes -> floor
        else:
            ceiling_planes = [replace(p, plane_type="ceiling")]

    walls = [replace(p, plane_type="wall") for p in vert]
    return floor_planes, ceiling_planes, walls


def _wall_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes; the second axis is world-up projected out."""
    n = normal / float(np.linalg.norm(normal))
    up = np.array([0.0, 1.0, 0.0])
    # Horizontal axis in the wall plane (perp to normal and up).
    h = np.cross(up, n)
    h_len = float(np.linalg.norm(h))
    if h_len < 1e-9:
        # Wall normal parallel to up: pick an arbitrary horizontal axis.
        h = np.array([1.0, 0.0, 0.0])
    else:
        h = h / h_len
    v = np.cross(n, h)  # vertical axis in the wall plane
    return h, v


def _detect_openings(
    walls: list[PlaneCandidate],
    geometries: list[Geometry],
    floor_y: float | None,
) -> tuple[list[PlaneCandidate], list[PlaneCandidate]]:
    """Find rectangular cutouts: small boxes sitting on a wall plane.

    Classified as door when taller than wide and close to the floor, window otherwise.
    """
    doors: list[PlaneCandidate] = []
    windows: list[PlaneCandidate] = []
    opening_index = 0
    for wall in walls:
        n = np.array([wall.normal.x, wall.normal.y, wall.normal.z])
        h_axis, v_axis = _wall_basis(n)
        wall_centroid = np.array([wall.centroid.x, wall.centroid.y, wall.centroid.z])
        # Wall extent in its 2D basis.
        w_hmin = float(np.dot(np.array([wall.bounds_min.x, wall.bounds_min.y, wall.bounds_min.z]) - wall_centroid, h_axis))
        w_hmax = float(np.dot(np.array([wall.bounds_max.x, wall.bounds_max.y, wall.bounds_max.z]) - wall_centroid, h_axis))
        w_vmin = float(np.dot(np.array([wall.bounds_min.x, wall.bounds_min.y, wall.bounds_min.z]) - wall_centroid, v_axis))
        w_vmax = float(np.dot(np.array([wall.bounds_max.x, wall.bounds_max.y, wall.bounds_max.z]) - wall_centroid, v_axis))
        for geom in geometries:
            if geom.bounds_min is None or geom.bounds_max is None:
                continue
            g_min = np.array([geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z])
            g_max = np.array([geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z])
            g_cent = (g_min + g_max) / 2.0
            # Must sit on the wall plane.
            if abs(float(n.dot(g_cent) + wall.d)) > _ON_PLANE_D_M:
                continue
            # Must be smaller than the wall (a cutout, not the wall itself) and overlap its 2D extent.
            g_h = float(np.dot(g_max - g_min, h_axis))
            g_v = float(np.dot(g_max - g_min, v_axis))
            g_hmin = float(np.dot(g_min - wall_centroid, h_axis))
            g_hmax = float(np.dot(g_max - wall_centroid, h_axis))
            g_vmin = float(np.dot(g_min - wall_centroid, v_axis))
            g_vmax = float(np.dot(g_max - wall_centroid, v_axis))
            w_h_extent = w_hmax - w_hmin
            w_v_extent = w_vmax - w_vmin
            if g_h <= 0.01 or g_v <= 0.01:
                continue
            # Must be strictly smaller than the wall: a wall must not detect itself as an opening.
            if not (g_h < w_h_extent - 0.05 and g_v < w_v_extent - 0.05):
                continue
            if not (g_hmax > w_hmin + 0.02 and g_hmin < w_hmax - 0.02):
                continue
            if not (g_vmax > w_vmin + 0.02 and g_vmin < w_vmax - 0.02):
                continue
            # Classify: tall rectangle near floor -> door, else window.
            is_tall = g_v > 1.5 * g_h
            near_floor = floor_y is not None and abs(float(g_min[1]) - floor_y) < _DOOR_FLOOR_D_M
            is_door = is_tall and near_floor
            o_min = Vec3(float(g_min[0]), float(g_min[1]), float(g_min[2]))
            o_max = Vec3(float(g_max[0]), float(g_max[1]), float(g_max[2]))
            o_cent = Vec3(float(g_cent[0]), float(g_cent[1]), float(g_cent[2]))
            candidate = PlaneCandidate(
                id=f"opening-{opening_index}",
                normal=Vec3(float(n[0]), float(n[1]), float(n[2])),
                d=float(wall.d),
                centroid=o_cent,
                bounds_min=o_min,
                bounds_max=o_max,
                inlier_count=0,
                rms_distance=0.0,
                coverage_fraction=0.0,
                plane_type="door" if is_door else "window",
            )
            opening_index += 1
            if is_door:
                doors.append(candidate)
            else:
                windows.append(candidate)
    return doors, windows


def detect_room_layout(world_ir, geometry_list) -> RoomLayout:
    """Detect floor, ceiling, wall planes and door/window openings from fused geometry.

    ``world_ir`` is a :class:`WorldIR` (used to resolve geometry-id strings). ``geometry_list`` is
    a list of :class:`Geometry` objects or geometry-id strings. Raises :class:`ValueError` on
    malformed input. With no usable geometry returns an empty layout with ``confidence=None``.
    """
    if world_ir is None:
        raise ValueError("world_ir is required")
    if geometry_list is None or not isinstance(geometry_list, (list, tuple)):
        raise ValueError("geometry_list must be a list of Geometry objects or geometry ids")

    geometries = _resolve_geometries(world_ir, list(geometry_list))

    empty_layout = RoomLayout(
        floor_planes=[],
        ceiling_planes=[],
        wall_planes=[],
        door_openings=[],
        window_openings=[],
        room_boundaries=[],
        confidence=None,
    )

    if not geometries:
        return empty_layout

    planes = _merge_coplanar(_collect_face_planes(geometries))
    if not planes:
        return empty_layout

    floor_planes, ceiling_planes, walls = _classify_planes(planes)

    floor_y: float | None = None
    if floor_planes:
        floor_y = min(p.centroid.y for p in floor_planes)
    elif ceiling_planes:
        floor_y = min(p.centroid.y for p in ceiling_planes)

    door_openings, window_openings = _detect_openings(walls, geometries, floor_y)

    # Room boundary: polygon of the floor footprint (XZ corners of all floor bounds).
    room_boundaries: list[list[Vec3]] = []
    if floor_planes:
        floor = floor_planes[0]
        bmin, bmax = floor.bounds_min, floor.bounds_max
        room_boundaries.append(
            [
                Vec3(bmin.x, bmin.y, bmin.z),
                Vec3(bmax.x, bmin.y, bmin.z),
                Vec3(bmax.x, bmin.y, bmax.z),
                Vec3(bmin.x, bmin.y, bmax.z),
            ]
        )

    # Overall confidence: mean of plane confidences (None when unmeasured).
    confidences = [
        p.confidence
        for p in (*floor_planes, *ceiling_planes, *walls)
        if p.confidence is not None
    ]
    confidence = float(sum(confidences) / len(confidences)) if confidences else None

    return RoomLayout(
        floor_planes=floor_planes,
        ceiling_planes=ceiling_planes,
        wall_planes=walls,
        door_openings=door_openings,
        window_openings=window_openings,
        room_boundaries=room_boundaries,
        confidence=confidence,
    )


def _walls_meet_at_corner(w1: PlaneCandidate, w2: PlaneCandidate) -> bool:
    """True when two wall planes are perpendicular and their bounds nearly touch."""
    n1 = np.array([w1.normal.x, w1.normal.y, w1.normal.z])
    n2 = np.array([w2.normal.x, w2.normal.y, w2.normal.z])
    if abs(float(n1.dot(n2))) > 0.3:  # not roughly perpendicular
        return False
    # Closest approach of the two axis-aligned bound boxes, per axis.
    lo1 = np.array([w1.bounds_min.x, w1.bounds_min.y, w1.bounds_min.z])
    hi1 = np.array([w1.bounds_max.x, w1.bounds_max.y, w1.bounds_max.z])
    lo2 = np.array([w2.bounds_min.x, w2.bounds_min.y, w2.bounds_min.z])
    hi2 = np.array([w2.bounds_max.x, w2.bounds_max.y, w2.bounds_max.z])
    gap_sq = 0.0
    for a in range(3):
        if hi1[a] < lo2[a]:
            gap_sq += float(lo2[a] - hi1[a]) ** 2
        elif hi2[a] < lo1[a]:
            gap_sq += float(lo1[a] - hi2[a]) ** 2
    return math.sqrt(gap_sq) < _CORNER_D_M


def _opening_on_wall(opening: PlaneCandidate, walls: list[PlaneCandidate]) -> bool:
    o = np.array([opening.centroid.x, opening.centroid.y, opening.centroid.z])
    for wall in walls:
        n = np.array([wall.normal.x, wall.normal.y, wall.normal.z])
        if abs(float(n.dot(o) + wall.d)) > _ON_PLANE_D_M:
            continue
        lo = np.array([wall.bounds_min.x, wall.bounds_min.y, wall.bounds_min.z])
        hi = np.array([wall.bounds_max.x, wall.bounds_max.y, wall.bounds_max.z])
        if np.all(o >= lo - 0.02) and np.all(o <= hi + 0.02):
            return True
    return False


def validate_room_topology(layout: RoomLayout) -> tuple[bool, list[str], float]:
    """Validate room topology: wall corners, opening alignment, floor/ceiling pairing, no dangling walls.

    Returns ``(valid, issues, topology_score)`` where ``topology_score`` is in [0, 1].
    """
    if layout is None:
        raise ValueError("layout is required")

    issues: list[str] = []
    score = 1.0

    # Floor/ceiling pairing.
    if not layout.floor_planes:
        issues.append("no floor plane detected: room is not closed at the bottom")
        score -= 0.3
    if not layout.ceiling_planes:
        issues.append("no ceiling plane detected: room is not closed at the top")
        score -= 0.3

    walls = list(layout.wall_planes)
    if not walls:
        issues.append("no wall planes detected: no room enclosure")
        score -= 0.4

    # Wall corner connectivity: every wall must meet at least one other wall at a corner.
    dangling: list[str] = []
    for w in walls:
        has_corner = any(
            other is not w and _walls_meet_at_corner(w, other) for other in walls
        )
        if not has_corner:
            dangling.append(w.id)
    if dangling:
        issues.append(f"dangling wall(s) with no corner connection: {', '.join(dangling)}")
        score -= 0.25 * min(len(dangling), 2)

    # Openings must cut a wall.
    orphan_openings: list[str] = []
    for opening in (*layout.door_openings, *layout.window_openings):
        if not _opening_on_wall(opening, walls):
            orphan_openings.append(opening.id)
    if orphan_openings:
        issues.append(f"opening(s) not cut into any wall: {', '.join(orphan_openings)}")
        score -= 0.15 * min(len(orphan_openings), 2)

    score = max(0.0, min(1.0, score))
    valid = len(issues) == 0
    return valid, issues, score


def export_room_layout_to_worldir(layout: RoomLayout, world_ir) -> object:
    """Export a :class:`RoomLayout` as WorldIR entities.

    Creates one Entity per plane/opening with ``EntityType.FLOOR/CEILING/WALL/DOOR/WINDOW``,
    ``GeometryType.PLANE`` geometry, a default ``Material``, ``Provenance=ESTIMATED``, and
    ``PART_OF`` relationships from openings to their parent wall and from surfaces to the room.
    Mutates and returns ``world_ir``. Raises :class:`ValueError` on malformed input.
    """
    if layout is None:
        raise ValueError("layout is required")
    if world_ir is None:
        raise ValueError("world_ir is required")

    def _material(name: str, confidence: float | None) -> Material:
        return Material(
            id=f"mat-room-{name}",
            name=f"{name} material",
            class_name="generic",
            provenance=Provenance.ESTIMATED,
            confidence=confidence,
        )

    def _add_plane_entity(
        plane: PlaneCandidate, entity_type: EntityType, room_id: str | None = None
    ) -> str:
        geometry = Geometry(
            id=f"geom-room-{plane.id}",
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
        relationships = []
        if room_id is not None:
            relationships.append(
                Relationship(kind=RelationshipKind.PART_OF, target_id=room_id, provenance=Provenance.ESTIMATED)
            )
        entity = Entity(
            id=plane.id,
            type=entity_type,
            geometry_ids=[geometry.id],
            material_ids=[material.id],
            relationships=relationships,
            provenance=Provenance.ESTIMATED,
            confidence=plane.confidence,
            confidence_basis="ransac_plane_fit_inlier_fraction",
        )
        world_ir.entities[entity.id] = entity
        return entity.id

    # A synthetic room entity to hold the interior surfaces.
    room_geom = Geometry(
        id="geom-room-boundary",
        type=GeometryType.PLANE,
        bounds_min=Vec3(0.0, 0.0, 0.0),
        bounds_max=Vec3(0.0, 0.0, 0.0),
        provenance=Provenance.ESTIMATED,
    )
    world_ir.geometries[room_geom.id] = room_geom
    room_entity = Entity(
        id="room-000",
        type=EntityType.ROOM,
        geometry_ids=[room_geom.id],
        provenance=Provenance.ESTIMATED,
        confidence=layout.confidence,
    )
    world_ir.entities[room_entity.id] = room_entity

    wall_ids: list[str] = []
    for plane in layout.wall_planes:
        wall_ids.append(_add_plane_entity(plane, EntityType.WALL, room_entity.id))
    for plane in layout.floor_planes:
        _add_plane_entity(plane, EntityType.FLOOR, room_entity.id)
    for plane in layout.ceiling_planes:
        _add_plane_entity(plane, EntityType.CEILING, room_entity.id)
    for plane in layout.door_openings:
        parent = wall_ids[0] if wall_ids else None
        rels = []
        if parent is not None:
            rels.append(
                Relationship(kind=RelationshipKind.PART_OF, target_id=parent, provenance=Provenance.ESTIMATED)
            )
            rels.append(
                Relationship(kind=RelationshipKind.PART_OF, target_id=room_entity.id, provenance=Provenance.ESTIMATED)
            )
        entity = Entity(
            id=plane.id,
            type=EntityType.DOOR,
            geometry_ids=[f"geom-room-{plane.id}"],
            material_ids=[_material("door", plane.confidence).id],
            relationships=rels,
            provenance=Provenance.ESTIMATED,
            confidence=plane.confidence,
        )
        # register the door's geometry/material explicitly
        geom = Geometry(
            id=f"geom-room-{plane.id}",
            type=GeometryType.PLANE,
            bounds_min=plane.bounds_min,
            bounds_max=plane.bounds_max,
            provenance=plane.provenance,
            confidence=plane.confidence,
            units="",
            metric_status="relative",
        )
        world_ir.geometries[geom.id] = geom
        mat = _material("door", plane.confidence)
        world_ir.materials[mat.id] = mat
        world_ir.entities[entity.id] = entity
    for plane in layout.window_openings:
        geom = Geometry(
            id=f"geom-room-{plane.id}",
            type=GeometryType.PLANE,
            bounds_min=plane.bounds_min,
            bounds_max=plane.bounds_max,
            provenance=plane.provenance,
            confidence=plane.confidence,
            units="",
            metric_status="relative",
        )
        world_ir.geometries[geom.id] = geom
        mat = _material("window", plane.confidence)
        world_ir.materials[mat.id] = mat
        rels = [
            Relationship(kind=RelationshipKind.PART_OF, target_id=room_entity.id, provenance=Provenance.ESTIMATED)
        ]
        entity = Entity(
            id=plane.id,
            type=EntityType.WINDOW,
            geometry_ids=[geom.id],
            material_ids=[mat.id],
            relationships=rels,
            provenance=Provenance.ESTIMATED,
            confidence=plane.confidence,
        )
        world_ir.entities[entity.id] = entity

    return world_ir
