"""Columns, arches, domes and towers from the points nothing else claims (card GM05).

The caller passes only points that no wall, floor, ceiling or furniture claims, grouped by ``cluster_unclaimed``. Each
group becomes one entity when a curved shape explains it well AND it is visibly bent; otherwise nothing is added and the
reason is counted. Without a metric scale, sizes are stored without ``_m`` names, and every distance below is applied
in model units.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from perception.architecture.columns import detect_column
from perception.architecture.landmark import fit_landmark
from perception.architecture.parametric import FitRefused
from perception.architecture.room_layout import wall_slab_mesh
from perception.architecture.wall_slabs import EVIDENCE_MIN_FRACTION, _on_arc, _on_edge, _store_mesh
from provenance import Provenance
from world_ir import Entity, EntityType, Geometry, GeometryType, Observation, Vector3, WorldIR

log = logging.getLogger(__name__)

CREATED_BY = "curved_features"
#: an arched head is cut into the wall as this many short upright pieces
HEAD_SLICES = 24
MIN_CLUSTER_POINTS = 100
#: the fits are pure Python: larger clusters are thinned evenly (deterministic)
MAX_FIT_POINTS = 4000
#: a shape explains a cluster when its rms is at most this share of its radius ...
MAX_RMS_FRACTION = 0.03
#: ... and the cluster is bent: it leaves its best plane (arc: its best line) by this share of the radius, and by twice
#: the rms. A flat patch or a straight edge "fits" a huge circle with a small rms; this is what rejects it.
MIN_BEND_FRACTION = 0.03
#: with metric scale, a vertical cylinder wider than this is a tower, not a column
MAX_COLUMN_RADIUS_M = 1.0

#: An opening's head is fitted from the unclaimed points over its top edge: layer within this distance of the host
#: wall's face, no lower than the top edge, and no higher above it than this share of the opening's own width.
HEAD_MAX_PLANE_M = 0.15
HEAD_MIN_POINTS = 20
#: GM01's gain rule: the arc must explain the head points this many times better than a straight line does.
HEAD_MIN_GAIN = 2.0
#: ... and the arc must fit: rms at most this share of its radius (the module's own fit gate, above).
HEAD_MAX_RMS_FRACTION = MAX_RMS_FRACTION

_OPENING_TYPES = (EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING)


_TYPES = {"column": EntityType.COLUMN, "arch": EntityType.ARCH, "dome": EntityType.DOME,
          "tower": EntityType.STRUCTURE}  # WorldIR has no TOWER type
_Z = (0.0, 0.0, 1.0)


def cluster_unclaimed(points, eps_m: float = 0.10, min_points: int = MIN_CLUSTER_POINTS) -> list[np.ndarray]:
    """DBSCAN groups of at least ``min_points`` points; non-finite rows are ignored."""
    pts = np.asarray(points, float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < min_points:
        return []
    pairs = cKDTree(pts).query_pairs(eps_m, output_type="ndarray")    # scipy: a core dependency, Open3D is not
    core = np.bincount(pairs.ravel(), minlength=len(pts)) + 1 >= 10    # a point counts itself
    links = pairs[core[pairs].all(axis=1)]
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(len(pts), len(pts)))
    labels = np.where(core, connected_components(graph, directed=False)[1], -1)
    for i, j in (pairs.T, pairs.T[::-1]):                              # a border point joins a neighbouring core
        border = core[i] & ~core[j]
        labels[j[border]] = labels[i[border]]
    groups = (pts[labels == k] for k in range(labels.max() + 1))
    return [g for g in groups if len(g) >= min_points]


def _on_a_wall(world: WorldIR, pts: np.ndarray) -> bool:
    """Most of the cluster lies on the face of one wall slab already built, within that wall's height."""
    for wall in world.entities.values():
        slab = wall.custom_properties.get("wall_slab") if wall.type == EntityType.WALL else None
        if not slab:
            continue
        up = np.asarray(slab["up"], float)
        start = np.asarray(slab["start_xyz_m"], float)
        height = pts @ up - start @ up
        level = pts[(height > -0.1) & (height < slab["height_m"] + 0.1)]
        arc = slab.get("arc")
        if arc:
            e1, e2 = np.asarray(arc["e1"], float), np.asarray(arc["e2"], float)
            centre = np.asarray(arc["center_xyz_m"], float)
            run = SimpleNamespace(center_ab=(centre @ e1, centre @ e2), radius_m=arc["radius_m"],
                                  start_angle_rad=arc["start_angle_rad"], sweep_rad=arc["sweep_rad"])
            on = _on_arc(np.c_[level @ e1, level @ e2], run)
        else:
            e1 = np.cross(up, _Z if abs(up[2]) < 0.9 else (1.0, 0.0, 0.0))
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(up, e1)
            end = np.asarray(slab["end_xyz_m"], float)
            on = _on_edge(np.c_[level @ e1, level @ e2], np.array([start @ e1, start @ e2]), np.array([end @ e1, end @ e2]))
        if on >= EVIDENCE_MIN_FRACTION * len(pts):
            return True
    return False


def _frame(pts: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Rows (e1, e2, up), e1 along the cluster's longest horizontal direction: the landmark fits assume z-up, and the
    arch fit also assumes the arch lies along x or y."""
    a = np.cross(up, _Z if abs(up[2]) < 0.9 else (1.0, 0.0, 0.0))
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    flat = np.c_[pts @ a, pts @ b]
    main = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)[2][0]
    e1 = main[0] * a + main[1] * b
    return np.vstack([e1, np.cross(up, e1), up])


def _best_shape(local: np.ndarray, metric: bool):
    """((kind, sizes, centre, rms, confidence), None) or (None, reason)."""
    spread = np.linalg.svd(local - local.mean(axis=0), compute_uv=False) / math.sqrt(len(local))
    pts = [tuple(p) for p in local.tolist()]
    fits = []  # (kind, sizes, centre, radius, rms, confidence, bend)

    dome = fit_landmark(pts, _Z, kind_hint="dome")
    if dome.dome is not None:
        s = dome.dome.sphere
        fits.append(("dome", {"radius": s.radius_m}, s.center, s.radius_m, s.rms_residual_m, dome.dome.confidence, spread[2]))
    arch = fit_landmark(pts, _Z, kind_hint="arch")
    if arch.arch is not None:
        c = arch.arch.circle
        sizes = {"radius": c.radius_m, "span": arch.arch.span_m, "rise": arch.arch.rise_m}
        fits.append(("arch", sizes, c.center, c.radius_m, c.rms_residual_m, arch.arch.confidence, spread[1]))
    try:
        column = detect_column(pts, _Z)
    except FitRefused:
        pass
    else:
        cyl = column.cylinder
        kind = "tower" if metric and cyl.radius_m > MAX_COLUMN_RADIUS_M else "column"
        middle = (cyl.height_min_m + cyl.height_max_m) / 2.0
        centre = np.asarray(cyl.axis_point) + middle * np.asarray(cyl.axis)
        fits.append((kind, {"radius": cyl.radius_m, "height": column.height_m}, centre, cyl.radius_m,
                     cyl.rms_residual_m, column.confidence, spread[2]))

    if not fits:
        return None, "no_curved_shape"
    close = [f for f in fits if f[4] <= MAX_RMS_FRACTION * f[3]]
    if not close:
        return None, "poor_fit"
    bent = [f for f in close if f[6] >= max(2.0 * f[4], MIN_BEND_FRACTION * f[3])]
    if not bent:
        return None, "flat_or_straight"
    kind, sizes, centre, radius, rms, confidence, _ = min(bent, key=lambda f: f[4] / f[3])
    return (kind, sizes, centre, rms, confidence), None


def _line_rms(xy: np.ndarray) -> float:
    """RMS distance of 2-D points from their best-fit line (total least squares, singular value decomposition)."""
    d = xy - xy.mean(axis=0)
    direction = np.linalg.svd(d, full_matrices=False)[2][0]
    return float(np.sqrt(np.mean((d @ np.array([-direction[1], direction[0]])) ** 2)))


def _opening_heads(world: WorldIR, clusters: Sequence[np.ndarray], unit: str, heads: dict, skipped: Counter) -> None:
    """Store an arched head on an opening when the unclaimed points over its top edge fit an arc better than a line
    (GM01's gain rule). Nothing is stored when the points are flat, too few, or a poor fit -- the reason is counted."""
    from perception.architecture.parametric import fit_circle

    for oid, ent in sorted((e.id, e) for e in world.entities.values() if e.type in _OPENING_TYPES):
        cp = ent.custom_properties
        wall = world.entities.get(cp.get("host_wall_id") or (cp.get("in_wall") or {}).get("wall_id") or "")
        slab = wall.custom_properties.get("wall_slab") if wall is not None else None
        if not slab or slab.get("arc"):
            continue                      # an opening in a curved wall is not decided from clusters about a face
        u = np.asarray(slab["up"], float)
        start = np.asarray(slab["start_xyz_m"], float)
        e1 = np.asarray(slab["end_xyz_m"], float) - start
        e1 /= max(float(np.linalg.norm(e1)), 1e-12)
        normal = np.cross(u, e1)
        corners = [np.asarray(cp.get("bounds_min", cp.get("position")), float),
                   np.asarray(cp.get("bounds_max", cp.get("position")), float)]
        spans = [((c - start) @ e1, (c - start) @ u) for c in corners]
        s_lo, s_hi = min(s for s, _ in spans), max(s for s, _ in spans)
        top = max(h for _, h in spans)
        band = max(0.25, s_hi - s_lo)
        parts = []
        for cluster in clusters:
            p = np.asarray(cluster, float).reshape(-1, 3)
            p = p[np.isfinite(p).all(axis=1)]
            if not len(p):
                continue
            keep = ((np.abs((p - start) @ normal) <= HEAD_MAX_PLANE_M) & ((p - start) @ u >= top - 0.02)
                    & ((p - start) @ u <= top + band) & ((p - start) @ e1 >= s_lo - 0.05)
                    & ((p - start) @ e1 <= s_hi + 0.05))
            parts.append(np.c_[(p - start) @ e1, (p - start) @ u][keep])
        xy = np.vstack(parts) if parts else np.empty((0, 2))
        if len(xy) < HEAD_MIN_POINTS:
            skipped["too_few_points"] += 1
            continue
        try:
            circle = fit_circle([(float(x), float(y), 0.0) for x, y in xy.tolist()], normal=_Z)
        except FitRefused:
            skipped["no_curved_shape"] += 1
            continue
        if circle.rms_residual_m > HEAD_MAX_RMS_FRACTION * circle.radius_m:
            skipped["poor_fit"] += 1
            continue
        if _line_rms(xy) < HEAD_MIN_GAIN * circle.rms_residual_m:
            skipped["flat_or_straight"] += 1
            continue
        rise = float(circle.center[1] + circle.radius_m - top)
        if circle.center[1] > np.median(xy[:, 1]) or rise <= 0:      # a sag or a low ring, not an arch over the door
            skipped["not_an_arch_over_the_opening"] += 1
            continue
        head = {"shape": "arc", f"rise{unit}": round(rise, 4)}
        cp["head"] = head
        heads[oid] = head


def _head_holes(opening: dict, rise: float, wall_height: float) -> list[dict]:
    """The circular segment over a rectangular opening (springline at its top, ``rise`` at mid-width) as short upright
    holes, each as tall as the arc at its middle. ponytail: stair-stepped by HEAD_SLICES; a true curved mesh if needed."""
    half, top = opening["width_m"] / 2.0, opening["sill_m"] + opening["height_m"]
    radius = (half * half + rise * rise) / (2.0 * rise)
    width = 2.0 * half / HEAD_SLICES
    holes = []
    for i in range(HEAD_SLICES):
        x = (i + 0.5) * width - half
        h = min(rise - radius + math.sqrt(max(radius * radius - x * x, 0.0)), wall_height - top)
        if h > 0:
            holes.append({"offset_m": opening["offset_m"] + i * width, "width_m": width, "sill_m": top, "height_m": h})
    return holes


def _cut_heads(world: WorldIR, heads: dict, artifact_store) -> None:
    """Write each head onto its wall's opening record (what the exports read) and re-mesh that wall. A wall whose head
    is gone is re-meshed back to the rectangle."""
    for wall in list(world.entities.values()):
        slab = wall.custom_properties.get("wall_slab")
        if wall.type != EntityType.WALL or not slab or slab.get("arc"):
            continue
        changed = False
        for opening in slab.get("openings") or []:
            head = heads.get(opening.get("entity_id"))
            if head and "rise_m" in head:                 # without metres the opening record cannot be trusted either
                changed |= opening.get("head") != head
                opening["head"] = head
            else:
                changed |= opening.pop("head", None) is not None
        gid = next((g for g in wall.geometry_ids if g in world.geometries and world.geometries[g].type == GeometryType.MESH), None)
        if not changed or gid is None or artifact_store is None:
            continue
        holes = []
        for o in slab["openings"]:
            holes += [o, *(_head_holes(o, o["head"]["rise_m"], slab["height_m"]) if "head" in o else [])]
        old = world.geometries[gid]
        verts, faces = wall_slab_mesh(slab["start_xyz_m"], slab["direction"], slab["outward"], slab["up"],
                                      slab["length_m"], slab["height_m"], slab["thickness_m"], holes)
        _store_mesh(world, artifact_store, gid, verts, faces, old.confidence, old.provenance)


def attach_curved_features(world: WorldIR, points, *, artifact_store) -> dict:
    """The pipeline step: run on the reconstruction points no plane or object already claims. Never raises -- what it
    could not do is recorded at ``world.metadata["curved_features"]``."""
    try:
        from world_ir.geometry_data import PointCloudData, payload_is_observations

        compiled = world.metadata.get("compiled_from") or {}
        up = compiled.get("up") if world.metadata.get("frame") else None
        up = up or next((e.custom_properties["wall_slab"]["up"] for e in world.entities.values()
                         if e.custom_properties.get("wall_slab")), None)
        if up is None:
            report = {"available": False, "reason": "no known up direction"}
        else:
            claimed: set = set()
            for g in world.geometries.values():
                # plane inliers and the points behind a detected object; the whole-scene clouds claim nothing
                if g.data_uri and (g.type == GeometryType.PLANE or payload_is_observations(g)):
                    claimed.update(tuple(np.round(p, 6)) for p in PointCloudData.from_bytes(artifact_store.get(g.data_uri)).points)
            free = [p for p in np.asarray(points, float).reshape(-1, 3) if tuple(np.round(p, 6)) not in claimed]
            report = promote_curved_features(world, cluster_unclaimed(free), up, artifact_store=artifact_store)
            report["unclaimed_points"] = len(free)
    except Exception as exc:  # noqa: BLE001 -- an extra shape never loses a reconstruction
        log.warning("curved features failed: %s", exc)
        report = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    world.metadata[CREATED_BY] = report
    return report


def promote_curved_features(world: WorldIR, clusters: Sequence[np.ndarray], up, *, artifact_store) -> dict:
    """Mutates ``world``; returns an accounting dict (also stored at ``world.metadata["curved_features"]``)."""
    u = np.asarray([up.x, up.y, up.z] if isinstance(up, Vector3) else up, float)
    if u.shape != (3,) or not np.isfinite(u).all() or np.linalg.norm(u) < 1e-9:
        raise ValueError(f"up must be a finite non-zero 3-vector, got {up!r}")
    u = u / np.linalg.norm(u)
    metric = (world.metadata.get("scale") or {}).get("state") == "metric"
    scale_state, unit = ("metric", "_m") if metric else ("relative", "")

    # a recompile into the same world replaces these entities instead of stacking duplicates
    for eid in [e.id for e in world.entities.values() if e.custom_properties.get("created_by") == CREATED_BY]:
        for gid in world.entities.pop(eid).geometry_ids:
            world.geometries.pop(gid, None)

    added: list[str] = []
    skipped: Counter = Counter()
    for cluster in clusters:
        pts = np.asarray(cluster, float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) < MIN_CLUSTER_POINTS:
            skipped["too_few_points"] += 1
            continue
        if _on_a_wall(world, pts):
            skipped["part_of_a_wall"] += 1
            continue
        thin = pts[:: max(1, math.ceil(len(pts) / MAX_FIT_POINTS))]
        rows = _frame(thin, u)
        origin = thin.mean(axis=0)
        shape, reason = _best_shape((thin - origin) @ rows.T, metric)
        if shape is None:
            skipped[reason] += 1
            continue
        kind, sizes, local_centre, rms, confidence = shape
        centre = np.asarray(local_centre, float) @ rows + origin
        conf = float(min(1.0, max(0.0, confidence)))
        eid = f"{CREATED_BY}-{len(added) + 1:02d}"

        data_uri, data_hash = "", ""
        if artifact_store is not None:
            from world_ir.geometry_data import PointCloudData

            data_uri, data_hash = artifact_store.put(PointCloudData.from_positions([tuple(p) for p in pts.tolist()]).to_bytes())
        geometry = Geometry(id=f"geom-{eid}", type=GeometryType.BOX, data_uri=data_uri, data_hash=data_hash,
                            bounds_min=Vector3(*map(float, pts.min(axis=0))), bounds_max=Vector3(*map(float, pts.max(axis=0))),
                            provenance=Provenance.INFERRED, confidence=conf)
        world.geometries[geometry.id] = geometry

        entity = Entity(id=eid, type=_TYPES[kind], name=f"{kind} {len(added) + 1}", geometry_ids=[geometry.id],
                        transform={"position": dict(zip("xyz", map(float, centre)))}, semantic_labels=[kind],
                        provenance=Provenance.INFERRED, confidence=conf)
        entity.custom_properties.update({
            "created_by": CREATED_BY, "kind": kind, "scale_state": scale_state, "n_points": len(pts),
            f"center_xyz{unit}": [round(float(v), 5) for v in centre], f"rms{unit}": round(float(rms), 5),
            **{f"{name}{unit}": round(float(value), 4) for name, value in sizes.items()}})
        entity.observations.append(Observation(id=f"obs-{eid}", sensor_type=CREATED_BY, confidence=conf,
                                               metadata={"kind": kind, "n_points": len(pts)}))
        world.entities[eid] = entity
        added.append(eid)

    # an arched head belongs to the opening it sits on, not to a new entity; a recompile removes heads this module
    # wrote that the new points no longer support
    heads: dict = {}
    head_skipped: Counter = Counter()
    _opening_heads(world, clusters, unit, heads, head_skipped)
    for oid in (world.metadata.get(CREATED_BY) or {}).get("heads", {}):
        if oid not in heads and oid in world.entities:
            world.entities[oid].custom_properties.pop("head", None)

    _cut_heads(world, heads, artifact_store)

    report = {"added": added, "skipped": dict(skipped), "heads": heads, "head_skipped": dict(head_skipped),
              "scale_state": scale_state}
    world.metadata[CREATED_BY] = report
    return report
