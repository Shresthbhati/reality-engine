"""GM04: give a multi-photo object a furniture shape when its 3D points really fit one.

The points are the ones perception kept behind the object's measured box (``payload_role: observed_points``). The shape is
ESTIMATED (a template sized to what was seen, not a scan), so the measured box and its points stay beside the new mesh."""

from __future__ import annotations

import numpy as np

from perception.architecture.parametric import _confidence_from_residual, fit_parametric_object
from perception.architecture.wall_slabs import _store_mesh
from provenance import Provenance
from world_ir import WorldIR
from world_ir.geometry_data import PointCloudData, payload_is_observations

#: detector label (its last word) -> the class path the template dispatcher understands. Whole words only: "tablet" is no table.
_CLASSES = {
    "table": "furniture/tables/table", "desk": "furniture/tables/desk",
    "cabinet": "furniture/storage/cabinet", "wardrobe": "furniture/storage/wardrobe", "dresser": "furniture/storage/dresser",
    "nightstand": "furniture/storage/nightstand", "bookshelf": "furniture/storage/bookshelf",
    "sofa": "furniture/seating/sofa", "couch": "furniture/seating/sofa",
    "chair": "furniture/seating/chair", "armchair": "furniture/seating/chair",
    "bed": "furniture/sleeping/bed", "tv": "furniture/tv", "television": "furniture/tv",
}
_CROP_M = 0.05          # points this far outside the measured box are mask bleed
_MAX_POINTS = 20_000    # the template fitters loop in Python
_FACES = ((0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),       # a box whose corner i takes the high x, y, z
          (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5))       # side for bits 0, 1, 2; wound outwards


def _class_path(label: str) -> str | None:
    words = label.lower().split()
    if words[-2:] == ["tv", "stand"]:
        return "furniture/media_console"
    return _CLASSES.get(words[-1]) if words else None


def _basis(world: WorldIR) -> np.ndarray:
    """Rows e1, e2, up (right-handed): the templates take their third axis as height, a world may not."""
    up = np.asarray((world.metadata.get("compiled_from") or {}).get("up") or (0.0, 1.0, 0.0), float)
    up = up / np.linalg.norm(up)
    e1 = np.cross(up, (0.0, 0.0, 1.0) if abs(up[2]) < 0.9 else (1.0, 0.0, 0.0))
    e1 = e1 / np.linalg.norm(e1)
    return np.array([e1, np.cross(up, e1), up])


def _turn(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _surface_distance(points: np.ndarray, lo, hi) -> np.ndarray:
    outside = np.linalg.norm(np.maximum(np.maximum(lo - points, points - hi), 0.0), axis=1)
    inside = np.minimum(points - lo, hi - points).min(axis=1)
    return np.where(outside > 0, outside, np.maximum(inside, 0.0))


def _best_fit(local: np.ndarray, class_path: str):
    """``(rms, angle, fit)``. Templates are axis aligned, so the points are turned to the tightest plan box first, then tried
    with each of its four sides as the front. The residual is measured here, to the SURFACES of the parts: the dispatcher's
    ``rms_residual_m`` is the distance outside the points' own bounding box, which is zero for any cloud."""
    tight = min(np.radians(np.arange(90.0)), key=lambda a: np.prod(np.ptp(_turn(local, -a)[:, :2], axis=0)))
    best = None
    for angle in tight + np.radians([0.0, 90.0, 180.0, 270.0]):
        points = _turn(local, -angle)
        fit = fit_parametric_object(points, class_path)
        nearest = np.min([_surface_distance(points, np.array(c.box_min), np.array(c.box_max)) for c in fit.components], axis=0)
        rms = float(np.sqrt(np.mean(nearest ** 2)))
        if best is None or rms < best[0]:
            best = (rms, float(angle), fit)
    return best


def _fit_one(world, entity, box, class_path, artifact_store, max_rms_m, min_points) -> dict:
    points = np.asarray(PointCloudData.from_bytes(artifact_store.get(box.data_uri)).points, float)
    lo, hi = (np.array([v.x, v.y, v.z]) for v in (box.bounds_min, box.bounds_max))
    points = points[np.all((points >= lo - _CROP_M) & (points <= hi + _CROP_M), axis=1)]
    if len(points) < min_points:
        return {"status": "refused", "reason": f"{len(points)} points on the object, {min_points} needed"}
    basis = _basis(world)
    rms, angle, fit = _best_fit(points[:: max(1, len(points) // _MAX_POINTS)] @ basis.T, class_path)
    if fit.template == "generic_box":
        return {"status": "refused", "reason": "no shape template for this class"}
    if rms > max_rms_m:
        return {"status": "refused", "reason": f"rms {rms:.3f} m from the {fit.template} shape, {max_rms_m} m allowed"}

    vertices: list = []
    faces: list = []
    for k, part in enumerate(fit.components):
        corners = np.array([[(part.box_max if i >> axis & 1 else part.box_min)[axis] for axis in range(3)] for i in range(8)])
        vertices.extend(_turn(corners, angle) @ basis)
        faces.extend(tuple(8 * k + j for j in face) for face in _FACES)
    confidence = _confidence_from_residual(rms)
    if entity.confidence is not None:
        confidence = min(confidence, entity.confidence)          # a shape is no surer than the detection it names
    gid = f"geom-{entity.id}-fit"
    _store_mesh(world, artifact_store, gid, vertices, faces, confidence, Provenance.ESTIMATED)
    entity.geometry_ids = [gid, *(g for g in entity.geometry_ids if g != gid)]     # exporters draw the first
    return {"status": "fitted", "template": fit.template, "parts": [c.name for c in fit.components],
            "rms_residual_m": round(rms, 4), "yaw_rad": round(angle, 4), "geometry_id": gid}


def attach_furniture_fits(world: WorldIR, *, artifact_store, max_rms_m: float = 0.05, min_points: int = 200) -> dict:
    """Add an ESTIMATED furniture mesh to each multi-photo object that fits one. Records what happened on each object and in
    ``world.metadata["furniture_fit"]``; never raises for an object that cannot be fitted."""
    state = (world.metadata.get("scale") or {}).get("state")
    if artifact_store is None or state != "metric":
        reason = "no artifact store" if artifact_store is None else (
            f"scale is {state or 'unknown'}, not metric: the size limits are in metres")
        report: dict = {"available": False, "reason": reason}
    else:
        report = {"available": True, "fitted": 0, "refused": 0, "errors": 0}
        for entity in list(world.entities.values()):
            if "furniture_candidate" in entity.semantic_labels:       # one photo only: nothing to fit a shape to
                continue
            class_path = next(filter(None, map(_class_path, entity.semantic_labels)), None)
            attached = (world.geometries.get(gid) for gid in entity.geometry_ids)
            box = next((g for g in attached if g is not None and g.data_uri and payload_is_observations(g)), None)
            if class_path is None or box is None:
                continue
            try:
                record = _fit_one(world, entity, box, class_path, artifact_store, max_rms_m, min_points)
            except Exception as exc:  # noqa: BLE001 -- a shape is an enrichment: it never fails the job
                record = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            entity.custom_properties["furniture_fit"] = record
            report["errors" if record["status"] == "error" else record["status"]] += 1
    world.metadata["furniture_fit"] = report
    return report
