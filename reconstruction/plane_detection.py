"""CPU-ready plane extraction + fitting on the fused surface (SfM mesh).

Operates directly on the fused mesh's vertices + faces
(engine.multiengine.depth_fusion.fuse_depth_to_surface output), in SfM gauge
units. Extracts planar structure via RANSAC:

  * sample 3 non-collinear vertices from the remaining pool,
  * build the plane through them,
  * count face-level inliers (all 3 vertices within tolerance),
  * take the best consensus over MAX_ITERATIONS,
  * refine by least-squares refit (PCA smallest eigenvector) + re-collection
    from ALL remaining faces until stable,
  * report plane equation (unit normal + d), inlier face count, unique
    vertex count, coverage fraction, RMS distance, bounds, centroid.

No neural inference, no GPU, no COLMAP re-run: pure numpy on mesh geometry.
Lengths are SfM gauge units, never metres; Provenance=ESTIMATED;
Confidence=None when unmeasured. A surface that yields no plane meeting the
thresholds is simply not reported -- no Manhattan geometry is forced, so
curved/irregular observations are preserved.

WorldIR integration: promote_to_worldir() writes WALL/FLOOR/CEILING entities
(GeometryType.PLANE, Provenance=ESTIMATED) and room_dimensions_from_planes()
reports wall/floor/ceiling opposing-plane distances as ESTIMATED measurements
in SfM gauge units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from engine.core.rng import DeterministicRNG
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Provenance,
    Vector3,
)
from world_ir.world_v1 import WorldIR

# ---- algorithm constants (module-level, documented) ----

#: RANSAC distance (SfM gauge units) for a vertex to count as a plane inlier.
PLANE_DISTANCE_TOLERANCE = 0.08

#: A plane supported by fewer faces than this is noise, not structure.
MIN_INLIER_FACES = 8

#: Maximum RANSAC consensus iterations per extracted plane.
MAX_ITERATIONS = 500

#: Refit + re-collect rounds after the consensus step.
REFINE_ROUNDS = 3

#: Degenerate geometry guard: three samples spanning less than this define no plane.
MIN_SAMPLE_SPREAD = 0.10

#: World up (Z-up world frame used by the indoor / room fixtures).
WORLD_UP = (0.0, 0.0, 1.0)

#: A plane counts as a WALL when its normal is nearly perpendicular to up.
#: Mirrors perception.architecture.classify.WALL_MAX_UP_DOT.
WALL_MAX_UP_DOT = 0.35

#: A plane counts as horizontal (floor/ceiling candidate) when its normal is
#: nearly parallel to up. Mirrors perception.architecture.classify.HORIZONTAL_MIN_UP_DOT.
HORIZONTAL_MIN_UP_DOT = 0.85

#: Two walls are treated as opposing room boundaries when their normals are
#: (anti-)parallel. Plane-normal sign is arbitrary (least-squares refit), so
#: we match on |dot| rather than a signed dot.
WALL_PARALLEL_DOT = 0.85


@dataclass(frozen=True)
class MeshPlaneFit:
    """One plane fitted to a subset of the fused mesh faces.

    ``inlier_face_ids`` are indices into the input ``faces`` array;
    ``inlier_vertex_ids`` are the unique vertex indices those faces reference.
    All lengths/areas are in SfM gauge units (not metres).
    """

    plane_id: str
    normal: tuple[
float, float, float]   # unit; plane: normal . p + d = 0
    d: float
    inlier_face_ids: list[
int]
    inlier_vertex_ids: list[
int]
    face_inlier_count: int
    vertex_inlier_count: int
    coverage_fraction: float             # inlier faces / total faces
    rms_distance: float                  # SfM gauge units, RMS of inlier vertices about plane
    bounds_min: tuple[
float, float, float]
    bounds_max: tuple[
float, float, float]
    centroid: tuple[
float, float, float]
    area_estimate_gauge2: float          # sum of inlier face areas (SfM gauge^2)


@dataclass(frozen=True)
class PlaneDetectionResult:
    """Full result of one fit_planes_on_mesh() run.

    Nothing is silently dropped: unassigned faces are reported so a consumer
    can tell how much of the surface is non-planar / unexplained.
    """

    planes: list[
MeshPlaneFit]
    unassigned_face_count: int
    total_faces: int
    total_vertices: int

    @property
    def face_coverage(self) -> float:
        return sum(p.face_inlier_count for p in self.planes) / max(1, self.total_faces)


# ---- low-level geometry ----

def _face_centroids(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return vertices[faces].mean(axis=1)


def _face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def _fit_plane_to_points(points: np.ndarray) -> tuple[
tuple[
float, float, float], float]:
    """Least-squares plane: PCA smallest eigenvector of the covariance,
    anchored at the centroid. Raises ValueError on a degenerate set."""
    n = len(points)
    if n < 3:
        raise ValueError("need >= 3 points to fit a plane")
    centroid = points.mean(axis=0)
    dc = points - centroid
    cov = (dc.T @ dc) / n
    evals, evecs = np.linalg.eigh(cov)
    normal = np.asarray(evecs[:, int(np.argmin(evals))], dtype=float)
    norm = float(np.linalg.norm(normal))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("degenerate covariance: no plane normal")
    normal = normal / norm
    d = -float(normal @ centroid)
    return (float(normal[0]), float(normal[1]), float(normal[2])), d


def _vertex_distances(vertices: np.ndarray, normal: tuple[
float, float, float], d: float) -> np.ndarray:
    n = np.asarray(normal, dtype=float)
    return np.abs(vertices @ n + d)


# ---- RANSAC plane extraction ----

def fit_planes_on_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    seed: int,
    *,
    distance_tolerance: float = PLANE_DISTANCE_TOLERANCE,
    min_inlier_faces: int = MIN_INLIER_FACES,
    max_iterations: int = MAX_ITERATIONS,
) -> PlaneDetectionResult:
    """Fit planes to the fused mesh's faces by iterative RANSAC.

    Returns planes sorted by face inlier count (structure first), re-keyed to
    deterministic ids. Deterministic for a fixed (vertices, faces, seed).
    """
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    n_faces = int(len(faces))
    n_vertices = int(len(vertices))

    if n_faces == 0 or n_vertices < 3:
        return PlaneDetectionResult([], 0, n_faces, n_vertices)

    face_areas = _face_areas(vertices, faces)
    remaining = list(range(n_faces))
    planes: list[
MeshPlaneFit] = []
    plane_seq = 0

    while len(remaining) >= max(3, min_inlier_faces):
        rng = DeterministicRNG(seed, name=f"mesh-plane-ransac/{plane_seq}")
        remaining_sorted = sorted(remaining)

        best_normal = None
        best_d = 0.0
        best_face_mask = None
        best_count = -1

        for _ in range(max_iterations):
            n_v = n_vertices
            i = rng.randint(0, n_v - 1)
            j = rng.randint(0, n_v - 1)
            k = rng.randint(0, n_v - 1)
            attempts = 0
            while len({i, j, k}) < 3 and attempts < 100:
                if i == j:
                    j = rng.randint(0, n_v - 1)
                if j == k:
                    k = rng.randint(0, n_v - 1)
                if i == k and len({i, j, k}) < 3:
                    k = rng.randint(0, n_v - 1)
                attempts += 1
            if len({i, j, k}) < 3:
                k = (k + 1) % n_v
                if k == i:
                    k = (k + 1) % n_v

            p1, p2, p3 = vertices[i], vertices[j], vertices[k]
            spread = max(
                float(np.linalg.norm(p1 - p2)),
                float(np.linalg.norm(p1 - p3)),
                float(np.linalg.norm(p2 - p3)),
            )
            if spread < MIN_SAMPLE_SPREAD:
                continue
            try:
                normal, d = _fit_plane_to_points(np.stack([p1, p2, p3]))
            except ValueError:
                continue

            vdist = _vertex_distances(vertices, normal, d)
            face_ok = (
                (vdist[faces[:, 0]] <= distance_tolerance)
                & (vdist[faces[:, 1]] <= distance_tolerance)
                & (vdist[faces[:, 2]] <= distance_tolerance)
            )
            rem_mask = np.zeros(n_faces, dtype=bool)
            rem_mask[remaining_sorted] = True
            cand_mask = face_ok & rem_mask
            c = int(np.count_nonzero(cand_mask))
            if c > best_count:
                best_count = c
                best_normal, best_d = normal, d
                best_face_mask = cand_mask

        if best_normal is None or best_count < min_inlier_faces:
            break

        # Iterative refinement: refit on inlier vertices, re-collect from all
        # remaining faces so contaminants can fall out.
        normal, d = best_normal, best_d
        inlier_face_mask = best_face_mask
        for _ in range(REFINE_ROUNDS):
            inlier_face_idx = np.flatnonzero(inlier_face_mask)
            inlier_vertices = np.unique(faces[inlier_face_idx].ravel())
            try:
                refit_normal, refit_d = _fit_plane_to_points(vertices[inlier_vertices])
            except ValueError:
                break
            vdist = _vertex_distances(vertices, refit_normal, refit_d)
            face_ok = (
                (vdist[faces[:, 0]] <= distance_tolerance)
                & (vdist[faces[:, 1]] <= distance_tolerance)
                & (vdist[faces[:, 2]] <= distance_tolerance)
            )
            rem_mask = np.zeros(n_faces, dtype=bool)
            rem_mask[remaining_sorted] = True
            collected = face_ok & rem_mask
            if int(np.count_nonzero(collected)) < min_inlier_faces:
                break
            normal, d, inlier_face_mask = refit_normal, refit_d, collected

        # Final consistency refit: least-squares plane OF the reported inlier
        # vertices (standard RANSAC refit contract).
        final_face_idx = np.flatnonzero(inlier_face_mask)
        final_vertices = np.unique(faces[final_face_idx].ravel())
        try:
            normal, d = _fit_plane_to_points(vertices[final_vertices])
        except ValueError:
            pass

        inlier_vertices = np.unique(faces[final_face_idx].ravel())
        sub_verts = vertices[inlier_vertices]
        rms = float(np.sqrt(np.mean((sub_verts @ np.asarray(normal) + d) ** 2)))
        bounds_min = tuple(float(v) for v in sub_verts.min(axis=0))
        bounds_max = tuple(float(v) for v in sub_verts.max(axis=0))
        centroid = tuple(float(v) for v in sub_verts.mean(axis=0))
        area_est = float(face_areas[final_face_idx].sum())

        planes.append(MeshPlaneFit(
            plane_id=f"plane-{plane_seq:03d}",
            normal=tuple(float(v) for v in normal),
            d=float(d),
            inlier_face_ids=sorted(int(i) for i in final_face_idx),
            inlier_vertex_ids=sorted(int(i) for i in inlier_vertices),
            face_inlier_count=int(len(final_face_idx)),
            vertex_inlier_count=int(len(inlier_vertices)),
            coverage_fraction=float(len(final_face_idx) / n_faces),
            rms_distance=rms,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            centroid=centroid,
            area_estimate_gauge2=area_est,
        ))
        claimed = set(int(i) for i in final_face_idx)
        remaining = [i for i in remaining if i not in claimed]
        plane_seq += 1

    planes.sort(key=lambda p: (-p.face_inlier_count, p.plane_id))
    planes = [
        MeshPlaneFit(
            plane_id=f"plane-{seq:03d}",
            normal=p.normal,
            d=p.d,
            inlier_face_ids=p.inlier_face_ids,
            inlier_vertex_ids=p.inlier_vertex_ids,
            face_inlier_count=p.face_inlier_count,
            vertex_inlier_count=p.vertex_inlier_count,
            coverage_fraction=p.coverage_fraction,
            rms_distance=p.rms_distance,
            bounds_min=p.bounds_min,
            bounds_max=p.bounds_max,
            centroid=p.centroid,
            area_estimate_gauge2=p.area_estimate_gauge2,
        )
        for seq, p in enumerate(planes)
    ]
    assigned = set(i for p in planes for i in p.inlier_face_ids)
    unassigned = n_faces - len(assigned)
    return PlaneDetectionResult(
        planes=planes,
        unassigned_face_count=unassigned,
        total_faces=n_faces,
        total_vertices=n_vertices,
    )


# ---- orientation classification (wall / floor / ceiling) ----

def _up_dot(normal: tuple[
float, float, float], up: np.ndarray) -> float:
    return abs(float(np.asarray(normal, dtype=float) @ up))


def classify_orientations(
    planes: list[
MeshPlaneFit], up: tuple[
float, float, float] = WORLD_UP,
) -> list[
str]:
    """Label each plane ``wall`` / ``floor`` / ``ceiling`` /
    ``support_surface`` / ``unknown`` from orientation + relative height.

    Horizontal planes are resolved to floor (lowest) / ceiling (highest) /
    support_surface (between). Against no walls a lone horizontal plane is
    ``unknown`` (never guessed).
    """
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)

    label_of: dict[int, str] = {}
    horizontal: list[
MeshPlaneFit] = []
    for p in planes:
        ud = _up_dot(p.normal, up)
        if ud <= WALL_MAX_UP_DOT:
            label_of[id(p)] = "wall"
        elif ud >= HORIZONTAL_MIN_UP_DOT:
            label_of[id(p)] = None  # resolved below
            horizontal.append(p)
        else:
            label_of[id(p)] = "unknown"

    if len(horizontal) >= 2:
        heights = [float(p.centroid @ up) for p in horizontal]
        lo_i = int(np.argmin(heights))
        hi_i = int(np.argmax(heights))
        for i, p in enumerate(horizontal):
            if i == lo_i and heights[i] < heights[hi_i]:
                label_of[id(p)] = "floor"
            elif i == hi_i and heights[i] > heights[lo_i]:
                label_of[id(p)] = "ceiling"
            else:
                label_of[id(p)] = "support_surface"
    elif len(horizontal) == 1:
        p = horizontal[0]
        h = float(p.centroid @ up)
        wall_planes = [q for q in planes if label_of.get(id(q)) == "wall"]
        if wall_planes:
            wall_lo = min(float(q.bounds_min[2]) for q in wall_planes)
            wall_hi = max(float(q.bounds_max[2]) for q in wall_planes)
            label_of[id(p)] = "floor" if abs(h - wall_lo) <= abs(h - wall_hi) else "ceiling"
        else:
            label_of[id(p)] = "unknown"

    return [label_of.get(id(p), "unknown") for p in planes]


# ---- WorldIR promotion ----

_ETYPE_BY_LABEL = {
    "wall": EntityType.WALL,
    "floor": EntityType.FLOOR,
    "ceiling": EntityType.CEILING,
    "support_surface": EntityType.SUPPORT_SURFACE,
    "unknown": EntityType.UNKNOWN,
}


def promote_to_worldir(
    world: WorldIR,
    result: PlaneDetectionResult,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    up: tuple[
float, float, float] = WORLD_UP,
) -> list[
str]:
    """Promote fitted planes into canonical WorldIR entities.

    Each plane becomes an Entity typed WALL/FLOOR/CEILING/SUPPORT_SURFACE/
    UNKNOWN with a GeometryType.PLANE geometry, Provenance=ESTIMATED, and
    confidence=None (SfM gauge is unmeasured scale). Measured fit facts
    (plane equation, inlier counts, coverage, RMS, area) are recorded in
    custom_properties -- never invented.
    """
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    labels = classify_orientations(planes=result.planes, up=up)
    entity_ids: list[
str] = []

    for p, label in zip(result.planes, labels):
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
            },
            confidence=None,
            provenance=Provenance.ESTIMATED,
        )
        world.entities[entity.id] = entity
        entity_ids.append(entity.id)
    return entity_ids


# ---- room-dimension metrics (SfM gauge) ----

def _plane_distance(
    n1: tuple[
float, float, float], d1: float,
    n2: tuple[
float, float, float], d2: float,
) -> float:
    """Perpendicular distance between two parallel planes.

    Aligns n2 to n1 (flips if anti-parallel) then returns |d1 - d2_aligned|.
    """
    a = np.asarray(n1, dtype=float)
    b = np.asarray(n2, dtype=float)
    if float(a @ b) < 0.0:
        b = -b
        d2 = -d2
    return abs(float(d1) - float(d2))


def room_dimensions_from_planes(
    result: PlaneDetectionResult,
    up: tuple[
float, float, float] = WORLD_UP,
) -> list[
dict]:
    """Report room dimensions from opposing fitted planes.

    Returns measurement dicts with keys: kind, value, unit ("sfm_gauge"),
    provenance (ESTIMATED), precision (None), confidence (None), planes.
    Height = floor-to-ceiling (extremal horizontal planes). Length/width =
    the two largest opposing-wall separations. SfM gauge units only -- never
    metres, never an accuracy claim.
    """
    up_arr = np.asarray(up, dtype=float)
    up_arr = up_arr / np.linalg.norm(up_arr)

    measurements: list[
dict] = []

    def _add(kind: str, value: float, planes: list[
MeshPlaneFit]) -> None:
        measurements.append({
            "kind": kind,
            "value": round(float(value), 6),
            "unit": "sfm_gauge",
            "provenance": Provenance.ESTIMATED,
            "precision": None,
            "confidence": None,
            "planes": [p.plane_id for p in planes],
        })

    horizontals = [
        p for p in result.planes
        if _up_dot(p.normal, up_arr) >= HORIZONTAL_MIN_UP_DOT
    ]
    if len(horizontals) >= 2:
        hs = [float(p.centroid @ up_arr) for p in horizontals]
        _add("room_height", max(hs) - min(hs), horizontals)

    walls = [
        p for p in result.planes
        if _up_dot(p.normal, up_arr) <= WALL_MAX_UP_DOT
    ]
    # Pair anti-parallel walls (opposing room boundaries); each pair's separation
    # is one plan dimension. Track the actual pair planes for the record.
    pair_records: list[
tuple[
float, list[
MeshPlaneFit]]] = []
    used = [False] * len(walls)
    for i in range(len(walls)):
        if used[i]:
            continue
        for j in range(i + 1, len(walls)):
            if used[j]:
                continue
            if abs(float(np.asarray(walls[i].normal) @ np.asarray(walls[j].normal))) > WALL_PARALLEL_DOT:
                dist = _plane_distance(walls[i].normal, walls[i].d, walls[j].normal, walls[j].d)
                pair_records.append((dist, [walls[i], walls[j]]))
                used[i] = used[j] = True
                break
    pair_records.sort(key=lambda rec: rec[0], reverse=True)
    if len(pair_records) >= 1:
        _add("room_length", pair_records[0][0], pair_records[0][1])
    if len(pair_records) >= 2:
        _add("room_width", pair_records[1][0], pair_records[1][1])
    return measurements
