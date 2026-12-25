"""TX06: photo texture on the faces of box-built furniture (GM04), with the room surfaces' projector.

Each face of each part is a ``PlanarSurface`` whose interior side is OUTSIDE the box, so a face turned away from every
camera gets nothing. Only photos with a depth map are used, so something standing in front is not painted on; a pixel with
no depth measurement paints nothing. The shape is ESTIMATED, and every face says so."""

from __future__ import annotations

import numpy as np

from perception.materials.surface_appearance import (
    PlanarSurface,
    SurfaceView,
    _finish_surface,
    _fit_gains,
    _observe_surface,
    _plane_frame,
    _texel_grid,
    srgb_to_linear,
)
from world_ir.geometry_data import MeshData

_TEXEL_M = 0.02
_SHAPE_NOTE = "the photo texture lies on an estimated shape (a furniture template sized to what was seen, not a scan)"


def _buried(quad: np.ndarray, normal: np.ndarray, box: np.ndarray) -> bool:
    """Whether the whole face lies inside (or flat against) ``box``: no photo sees it, but the depth tolerance would let
    the covering part's colour through."""
    # ponytail: a partly covered face relies on the depth test alone (5 cm tolerance); clip faces if thin covers matter
    edges = box[[1, 2, 4]] - box[0]
    points = quad + 0.01 * (quad.mean(axis=0) - quad) + 1e-3 * normal
    t = (points - box[0]) @ edges.T / np.sum(edges ** 2, axis=1)
    return bool(np.all((t >= 0) & (t <= 1)))


def surfaces_from_box_parts(entity, components) -> list[PlanarSurface]:
    """``components`` are (8, 3) world corner arrays, corner i taking the high side of local axis a when bit a of i is set
    (the order of GM04's mesh); local axis 2 is the height, which orients each atlas in y-up and z-up worlds alike.
    Surface ids are ``<entity>/<part>/<axis><low 0 | high 1>``."""
    boxes = [np.asarray(c, float) for c in components]
    surfaces = []
    for k, box in enumerate(boxes):
        for axis in range(3):
            b, c = (1 << a for a in range(3) if a != axis)
            for side in (0, 1):
                s = side << axis
                quad = box[[s, s | b, s | b | c, s | c]]
                out = quad.mean(axis=0) - box.mean(axis=0)
                size = np.linalg.norm(out)
                if size < 1e-6 or np.linalg.norm(np.cross(quad[1] - quad[0], quad[3] - quad[0])) < 1e-6:
                    continue                                  # a part with no thickness has no face to texture
                out = out / size
                if any(_buried(quad, out, other) for j, other in enumerate(boxes) if j != k):
                    continue
                surfaces.append(PlanarSurface(
                    f"{entity.id}/{k}/{'xyz'[axis]}{side}", quad, kind="furniture",
                    interior_point=tuple(quad.mean(axis=0) + out), up=tuple(box[4] - box[0])))
    return surfaces


def attach_mesh_appearance(world, views, *, artifact_store) -> dict:
    """Texture every fitted furniture object from the photos that have depth. Records on each object and in
    ``world.metadata["furniture_appearance"]``; one bad object never stops the others."""
    with_depth = [v for v in views if v.depth_z is not None]
    report = {"available": False, "views_without_depth": [v.view_id for v in views if v.depth_z is None]}
    world.metadata["furniture_appearance"] = report
    if artifact_store is None or not with_depth:
        report["reason"] = "no artifact store" if artifact_store is None else (
            "no photo has a depth map, so occlusion could not be tested: furniture is not textured")
        return report

    jobs, errors = [], {}                                      # jobs: (entity, part names, [(surface, frame, grid)])
    for entity in world.entities.values():
        fit = entity.custom_properties.get("furniture_fit") or {}
        if fit.get("status") != "fitted":
            continue
        try:
            mesh = MeshData.from_bytes(artifact_store.get(world.geometries[fit["geometry_id"]].data_uri))
            surfaces = surfaces_from_box_parts(entity, np.asarray(mesh.vertices, float).reshape(-1, 8, 3))
            frames = [_plane_frame(s) for s in surfaces]
            jobs.append((entity, fit, [(s, f, _texel_grid(f, _TEXEL_M, 256)) for s, f in zip(surfaces, frames)]))
        except Exception as exc:  # noqa: BLE001 -- texture is an enrichment: recorded, never fails the job
            errors[entity.id] = f"{type(exc).__name__}: {exc}"

    observed = {s.surface_id: [] for _, _, faces in jobs for s, _, _ in faces}
    for i, view in enumerate(with_depth if observed else ()):
        # one photo in linear float at a time: all of them at once is ~46 MB per 1600x1200 photo
        depth = np.asarray(view.depth_z)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, 1e-6)       # unmeasured = occlusion unknown = unpainted
        one = [SurfaceView(view.view_id, view.camera, view.image_rgb, depth)]
        linear = [srgb_to_linear(view.image_rgb[..., :3])]
        for _, _, faces in jobs:
            for s, f, g in faces:
                for ob in _observe_surface(s, f, g, one, linear, cos_min=0.2):
                    ob.view_idx = i
                    observed[s.surface_id].append(ob)
    gains, _ = _fit_gains(list(observed.values()), len(with_depth))

    textured = 0
    for entity, fit, faces in jobs:
        try:
            record = {}
            for s, f, g in faces:
                prop = _finish_surface(s, f, g, observed[s.surface_id], with_depth, gains, artifact_store,
                                       12.0).to_property()
                prop["notes"].append(_SHAPE_NOTE)
                if prop["texture"]:
                    prop["texture"]["surface"] = "estimated shape"
                record[s.surface_id.removeprefix(f"{entity.id}/")] = prop
            # parts are numbered in the order of furniture_fit["parts"]
            record = {f"part{key}": value for key, value in record.items()}
            entity.custom_properties["furniture_appearance"] = {
                "shape": "estimated", "geometry_id": fit["geometry_id"], "parts": fit["parts"], "faces": record}
            textured += any(p["color_rgb"] for p in record.values())
        except Exception as exc:  # noqa: BLE001
            errors[entity.id] = f"{type(exc).__name__}: {exc}"
    report.update(available=True, textured_objects=textured, errors=errors)
    return report
