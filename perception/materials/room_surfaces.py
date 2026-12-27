"""Room surfaces -> image-projected appearance (plan M2 integration).

``surface_appearance`` measures colour and builds a planar texture atlas for a list of posed polygons, but nothing in the
pipeline built those polygons or loaded the photos. This module is that bridge:

* ``surfaces_from_world`` reads the SOLID surfaces the room compiler produced (wall slabs, floor/ceiling slabs) and
  turns each into a ``PlanarSurface`` with the room interior as the side photos must be taken from;
* ``views_from_photos`` builds ``SurfaceView``s from the job's camera poses and the stored photos. Intrinsics come from
  the photograph's own metadata when the capture wrote it; otherwise the same 60-degree horizontal field of view the
  viewer documents is used, and that assumption is recorded on every appearance.
* ``measure_world_appearance`` picks each surface's texel size from how finely the photos saw it
  (``choose_texel_m``), runs the measurement, attaches the appearance reference (and the measured colour) to
  each entity, and records a summary on the world.

Never invents appearance: a surface no photo saw gets ``color_state="not_measured"`` and no colour; texels no camera saw
stay transparent. The atlas is stored in the same content-addressed artifact store as meshes.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from world_ir import EntityType
from world_ir.measure import scale_state_of, unit_for

from perception.materials.material_hypotheses import attach_material_hypotheses
from engine.core.gpu_lock import gpu_lock
from perception.materials.segment_material import ENV_SEGMENTER, attach_surface_materials
from perception.materials.surface_appearance import (
    LIGHTING_NOTE, AppearanceReport, PlanarSurface, SurfaceView, _cam_arrays, _finish_surface, _fit_gains,
    _observe_surface, _plane_frame, _texel_grid, attach_appearance, srgb_to_linear,
)

#: documented assumption when a photo carries no intrinsics (the viewer's NoGeometryExplanation uses the same one)
ASSUMED_HFOV_DEG = 60.0
#: dimensionless per-side atlas cap when world scale is not metric: without a metre floor, letting
#: relative-scale surfaces hit max_texels=2048 turns every wall into a ~16x larger texel grid
NON_METRIC_MAX_TEXELS = 512
INTRINSICS_SOURCE_METADATA = "metadata.intrinsics"
INTRINSICS_SOURCE_ASSUMED = f"assumed {ASSUMED_HFOV_DEG:g} degree horizontal FOV (no intrinsics recorded)"


def _unit(v) -> np.ndarray:
    a = np.asarray(v, float)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def _room_basis(cp: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = cp.get("footprint_basis") or {}
    e1 = np.asarray(b.get("e1", [1.0, 0.0, 0.0]), float)
    e2 = np.asarray(b.get("e2", [0.0, 1.0, 0.0]), float)
    u = np.asarray(b.get("up", [0.0, 0.0, 1.0]), float)
    return e1, e2, u


def _interior_point(cp: dict) -> Optional[Tuple[float, float, float]]:
    poly = cp.get("footprint_polygon_xyz_m")
    if not poly:
        return None
    arr = np.asarray(poly, float)
    if len(arr) < 3:
        return None
    _, _, u = _room_basis(cp)
    h = float(cp.get("height_m") or 2.5)
    return cast("tuple[float, float, float]", tuple(float(v) for v in (arr.mean(axis=0) + u * (h / 2.0))))


def surfaces_from_world(world) -> Tuple[List[PlanarSurface], Dict[str, object], List[str]]:
    """(surfaces, surface_id -> entity, warnings). Solid slabs only; an older world without them yields no surfaces
    (the caller reports that honestly rather than using thin plane patches with no interior side)."""
    surfaces: List[PlanarSurface] = []
    by_id: Dict[str, object] = {}
    warnings: List[str] = []
    rooms = [e for e in world.entities.values() if e.type == EntityType.ROOM]
    interior_by_room: Dict[str, Tuple[float, float, float]] = {}
    for room in rooms:
        ip = _interior_point(room.custom_properties or {})
        if ip is not None:
            interior_by_room[room.id] = ip
    for ent in world.entities.values():
        cp = ent.custom_properties or {}
        if ent.type == EntityType.WALL and cp.get("wall_slab"):
            s = cp["wall_slab"]
            start = np.asarray(s.get("start_xyz_m"), float)
            end = np.asarray(s.get("end_xyz_m"), float)
            up = _unit(s.get("up", [0.0, 0.0, 1.0]))
            h = float(s.get("height_m") or 0.0)
            if len(start) != 3 or h <= 0:
                warnings.append(f"{ent.id}: wall slab has no usable geometry")
                continue
            poly = np.array([start, end, end + up * h, start + up * h], float)
            surfaces.append(PlanarSurface(surface_id=ent.id, polygon=poly, kind="wall",
                                          interior_point=interior_by_room.get(cp.get("room_id")), up=tuple(up)))
            by_id[ent.id] = ent
        elif ent.type in (EntityType.FLOOR, EntityType.CEILING) and "polygon_slab" in ent.semantic_labels:
            s = cp.get("slab") or {}
            poly = s.get("polygon_xyz_m") or cp.get("slab_polygon_xyz_m")
            if not poly or len(poly) < 3:
                warnings.append(f"{ent.id}: slab has no polygon")
                continue
            ip = interior_by_room.get(cp.get("room_id"))
            up = _unit(s.get("up", [0.0, 0.0, 1.0]))
            if ip is None:
                arr = np.asarray(poly, float)
                ip = tuple(float(v) for v in (arr.mean(axis=0) + up * (1.0 if ent.type == EntityType.FLOOR else -1.0)))
            # photos stand above a floor and below a ceiling; pointing at the interior centre is ambiguous exactly on
            # the plane, so move the test point off it
            centre = np.asarray(ip, float)
            offset = up * (1.0 if ent.type == EntityType.FLOOR else -1.0)
            surfaces.append(PlanarSurface(surface_id=ent.id, polygon=np.asarray(poly, float),
                                          kind=ent.type.value, interior_point=tuple(centre + offset), up=tuple(up)))
            by_id[ent.id] = ent
    return surfaces, by_id, warnings


def _intrinsics_for(item, image: np.ndarray):
    from world_ir.camera import CameraIntrinsics

    h, w = image.shape[:2]
    meta = (getattr(item, "metadata", None) or {})
    intr = meta.get("intrinsics") if isinstance(meta.get("intrinsics"), dict) else None
    if intr and all(k in intr for k in ("fx", "fy")):
        return CameraIntrinsics(fx=float(intr["fx"]), fy=float(intr["fy"]),
                                cx=float(intr.get("cx", w / 2.0)), cy=float(intr.get("cy", h / 2.0)),
                                width=w, height=h), INTRINSICS_SOURCE_METADATA
    f = (w / 2.0) / math.tan(math.radians(ASSUMED_HFOV_DEG / 2.0))
    return CameraIntrinsics(fx=f, fy=f, cx=w / 2.0, cy=h / 2.0, width=w, height=h), INTRINSICS_SOURCE_ASSUMED


def _load_rgb(item) -> Optional[np.ndarray]:
    try:
        from urllib.parse import unquote, urlparse
        from urllib.request import url2pathname

        import cv2

        uri = getattr(item, "source_uri", "")
        u = urlparse(uri)
        if u.scheme == "file":
            path = url2pathname(unquote(u.path))
        elif u.scheme and len(u.scheme) > 1:      # s3://, https:// ... not a local file
            return None
        else:                                      # bare path, or a Windows drive letter parsed as a scheme
            path = uri
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001 -- an unreadable photo is skipped, never guessed
        return None


@dataclass(frozen=True)
class PhotoView:
    view: SurfaceView
    intrinsics_source: str


def views_from_photos(poses: Sequence, items_by_id: Dict[str, object],
                      depth_by_id: Optional[Dict[str, np.ndarray]] = None) -> Tuple[List[SurfaceView], List[str], List[str]]:
    """(views, intrinsics sources, skipped reasons). Poses without a readable photo are skipped -- never guessed."""
    from engine.pipeline.facade import camera_from_pose_for_world as camera_from_pose

    views: List[SurfaceView] = []
    sources: List[str] = []
    skipped: List[str] = []
    for pose in poses:
        eid = pose[0] if isinstance(pose, tuple) else getattr(pose, "evidence_id", None)
        position = pose[1] if isinstance(pose, tuple) else getattr(pose, "position", None)
        rotation = pose[2] if isinstance(pose, tuple) else getattr(pose, "rotation", None)
        if not eid or position is None or rotation is None:
            continue
        item = items_by_id.get(eid)
        if item is None:
            skipped.append(f"{eid}: no evidence record")
            continue
        image = _load_rgb(item)
        if image is None:
            skipped.append(f"{eid}: photo is not locally readable")
            continue
        depth = (depth_by_id or {}).get(eid)
        if depth is not None:
            depth, (h, w) = np.asarray(depth), image.shape[:2]
            # a map shaped unlike the photo (rotated, cropped) cannot be lined up; one with no measurement tests nothing
            if (depth.ndim == 2 and abs(depth.shape[1] * h - depth.shape[0] * w) <= 0.02 * depth.shape[0] * w
                    and (np.isfinite(depth) & (depth > 0)).any()):
                if depth.shape != (h, w):      # nearest only: linear would invent depth at object edges
                    import cv2
                    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                skipped.append(f"{eid}: depth map unusable for this photo, occlusion not tested")
                depth = None
        intrinsics, source = _intrinsics_for(item, image)
        shim = type("_Pose", (), {"evidence_id": eid, "position": tuple(position), "rotation": tuple(rotation)})()
        views.append(SurfaceView(eid, camera_from_pose(intrinsics, shim), image, depth))
        sources.append(source)
    return views, sources, skipped


def choose_texel_m(surface_size_m: float, median_gsd_m: float | None, *, floor_m: float = 0.01,
                   max_texels: int = 2048) -> float:
    """Texel edge for one surface. ``surface_size_m`` is its longer side; ``median_gsd_m`` the size of one photo pixel
    on it (distance / focal length in pixels), None when no view saw it. Never finer than the photo or ``floor_m``;
    unknown GSD keeps the old 0.05; the longer side never exceeds ``max_texels`` texels. All lengths share one unit."""
    texel = 0.05 if median_gsd_m is None else max(floor_m, median_gsd_m)
    return max(texel, surface_size_m / max_texels)


def _median_gsd(surface: PlanarSurface, fr: dict, views: Sequence[SurfaceView],
                images_lin: List[np.ndarray]) -> float | None:
    """Median, over the views that see the surface, of each view's median distance / focal length (world units)."""
    probe = _texel_grid(fr, 0.0, 64)                  # coarse (<= 64 per side), independent of the world's unit
    per_view = []
    for ob in _observe_surface(surface, fr, probe, views, images_lin, cos_min=0.2):
        cam = views[ob.view_idx].camera
        dist = np.linalg.norm(probe["world"][ob.texel] - _cam_arrays(cam)[1], axis=1)
        per_view.append(float(np.median(dist)) / math.sqrt(cam.intrinsics.fx * cam.intrinsics.fy))
    return float(np.median(per_view)) if per_view else None


def _measure_per_surface(surfaces: Sequence[PlanarSurface], views: Sequence[SurfaceView], artifact_store,
                         max_texels: int, floor: float) -> Tuple[AppearanceReport, Dict[str, dict]]:
    """``measure_surface_appearance`` with one texel size per surface. It takes a single size, and calling it once per
    surface would fit a separate exposure gain for every wall, so its steps are run here with one shared gain fit."""
    images_lin = [srgb_to_linear(v.image_rgb[..., :3]) for v in views]
    frames = [_plane_frame(s) for s in surfaces]
    gsds = [_median_gsd(s, f, views, images_lin) for s, f in zip(surfaces, frames)]
    grids = [_texel_grid(f, choose_texel_m(float(np.ptp(f["uv"], axis=0).max()), g,
                                           floor_m=floor, max_texels=max_texels), max_texels)
             for f, g in zip(frames, gsds)]
    observed = [_observe_surface(s, f, g, views, images_lin, cos_min=0.2) for s, f, g in zip(surfaces, frames, grids)]
    log_g, estimated = _fit_gains(observed, len(views))
    appearances = {s.surface_id: _finish_surface(s, f, g, o, views, log_g, artifact_store, outlier_delta_e=12.0)
                   for s, f, g, o in zip(surfaces, frames, grids, observed)}
    notes = () if estimated.any() else (
        "no surface point was seen by two or more photos: exposure/white balance could not be normalised",)
    report = AppearanceReport(
        appearances,
        {v.view_id: tuple(round(float(x), 5) for x in np.exp(log_g[i])) for i, v in enumerate(views)},
        {v.view_id: bool(estimated[i]) for i, v in enumerate(views)}, notes)
    per_surface = {s.surface_id: {"texel_m": (appearances[s.surface_id].texel_m if g is not None else None),
                                    "median_gsd_m": g}
                   for s, g in zip(surfaces, gsds)}
    return report, per_surface


def measure_world_appearance(world, views: Sequence[SurfaceView], *, artifact_store=None, max_texels: int = 2048,
                             intrinsics_sources: Sequence[str] = (), skipped: Sequence[str] = ()) -> dict:
    """Measure + attach appearance for every solid room surface. Mutates the world; returns the summary."""
    surfaces, by_id, warnings = surfaces_from_world(world)
    with_depth = sum(v.depth_z is not None for v in views)
    summary: dict = {"occlusion": "not_tested" if not with_depth else "tested" if with_depth == len(views) else "partly",
                     "available": False, "surfaces": len(surfaces), "measured": 0, "textured": 0,
                     "lighting": LIGHTING_NOTE, "warnings": list(warnings) + list(skipped),
                     "intrinsics": sorted(set(intrinsics_sources))}
    if not surfaces:
        summary["reason"] = "no solid room surface: a room layout with wall/floor/ceiling slabs is required"
        world.metadata["surface_appearance"] = summary
        return summary
    if not views:
        summary["reason"] = "no posed photo could be loaded"
        world.metadata["surface_appearance"] = summary
        return summary
    scale_state = scale_state_of(world.metadata)
    # the 1 cm floor is a metre figure: in a world without a metric scale there is no metre floor,
    # only the photo GSD and a scale-invariant per-side texel cap
    effective_max_texels = max_texels if scale_state == "metric" else min(max_texels, NON_METRIC_MAX_TEXELS)
    report, per_surface = _measure_per_surface(surfaces, views, artifact_store, effective_max_texels,
                                               floor=0.01 if scale_state == "metric" else 0.0)
    #: unit of every ``texel_m`` / ``median_gsd_m`` below ("m", or "model_units" without a metric scale)
    summary["length_unit"] = unit_for("length", scale_state)
    summary["per_surface"] = per_surface
    for sid, appearance in report.appearances.items():
        ent = by_id.get(sid)
        if ent is None:
            continue
        attach_appearance(ent, appearance)
        cast("Any", ent).custom_properties["color_state"] = appearance.color_state
        if appearance.color_rgb is not None and appearance.color_state != "not_measured":
            cast("Any", ent).custom_properties["mean_color_rgb"] = list(appearance.color_rgb)
            cast("Any", ent).custom_properties["color_source"] = "image_projected"
            attach_material_hypotheses(ent)          # M3: ESTIMATED hypotheses beside the colour, never a fact
            summary["measured"] += 1
        if appearance.atlas_uri:
            summary["textured"] += 1
    propagate_room_finishes(world)
    if os.environ.get(ENV_SEGMENTER):                # opt-in: loads a model
        try:
            with gpu_lock():
                summary["material_segmentation"] = attach_surface_materials(surfaces, by_id, views)
        except Exception as exc:  # noqa: BLE001 -- the measured colour stands; the failure is recorded
            summary["material_segmentation"] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    summary["available"] = True
    summary["views_used"] = len(views)
    summary["notes"] = list(report.notes)
    world.metadata["surface_appearance"] = summary
    return summary
def propagate_room_finishes(world) -> None:
    """Propagate per-surface material finishes to room-level schedule properties."""
    from collections import Counter
    from perception.materials.material_hypotheses import hypothesize_materials

    rooms = [e for e in world.entities.values() if e.type == EntityType.ROOM]
    for room in rooms:
        cp = room.custom_properties
        walls = [e for e in world.entities.values() if e.type == EntityType.WALL
                 and e.custom_properties.get("room_id") == room.id]
        floors = [e for e in world.entities.values() if e.type == EntityType.FLOOR
                  and e.custom_properties.get("room_id") == room.id]
        ceilings = [e for e in world.entities.values() if e.type == EntityType.CEILING
                    and e.custom_properties.get("room_id") == room.id]

        # Wall finishes
        wall_finishes = [w.custom_properties.get("finish") for w in walls if w.custom_properties.get("finish")]
        if wall_finishes:
            cp["wall_finish"] = Counter(wall_finishes).most_common(1)[0][0]
        elif cp.get("wall_color_rgb"):
            h = hypothesize_materials(cp["wall_color_rgb"], "wall")
            if h:
                cat = h[0]["category"]
                cp["wall_finish"] = "paint" if cat in ("plaster", "paint") else cat

        # Floor finishes
        floor_finish = None
        for fl in floors:
            if fl.custom_properties.get("finish"):
                floor_finish = fl.custom_properties["finish"]
                break
        if not floor_finish and cp.get("floor_color_rgb"):
            h = hypothesize_materials(cp["floor_color_rgb"], "floor")
            if h:
                floor_finish = h[0]["category"]
        if floor_finish:
            cp["floor_finish"] = floor_finish

        # Ceiling finishes
        ceiling_finish = None
        for cl in ceilings:
            if cl.custom_properties.get("finish"):
                ceiling_finish = cl.custom_properties["finish"]
                break
        if not ceiling_finish and cp.get("ceiling_color_rgb"):
            h = hypothesize_materials(cp["ceiling_color_rgb"], "ceiling")
            if h:
                cat = h[0]["category"]
                ceiling_finish = "paint" if cat in ("plaster", "paint") else cat
        if ceiling_finish:
            cp["ceiling_finish"] = ceiling_finish

