"""Wall-mounted architectural fixtures (sockets, switches, vents) for single-image and multi-view reconstruction (Task 8.8, spec M2).

Uses `HighResCropPass` (Blueprint Task 9.1) on wall-plane regions of interest to detect
small electrical and mechanical fixtures, unprojects them onto the fitted host wall plane,
and creates traceable `MOUNTED_ON` relationships in the World IR.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from perception.detail.crop_pass import HighResCropPass
from perception.entities.ceiling_fan import BladeObservation, CylinderPart, RodPart, build_ceiling_fan  # noqa: F401 - apps.api imports these from here
from perception.entities.parts import dim
from perception.entities.switchboard import ModuleObservation, PlateObservation, build_module, build_switchboard
from provenance import Provenance, Uncertainty
from world_ir import EntityType, Relationship, RelationshipKind

_MODULE = "electrical.switchboard.module."


def unproject_ray_to_plane(
    u: float,
    v: float,
    f: float,
    cx: float,
    cy: float,
    plane_normal: Sequence[float],
    plane_d: float,
) -> Optional[Tuple[float, float, float]]:
    """Unproject image pixel (u, v) from pinhole camera at origin to 3D plane n·P + d = 0.

    Coordinate system (bootstrap frame):
      +X: right
      +Y: up (inverted vs image rows)
      +Z: forward (optical axis)
    """
    rx = (u - cx) / f
    ry = -(v - cy) / f
    rz = 1.0

    ray = np.array([rx, ry, rz], dtype=float)
    normal = np.array(plane_normal, dtype=float)

    denom = float(np.dot(normal, ray))
    if abs(denom) < 1e-6:
        return None  # Ray parallel to plane

    t = -float(plane_d) / denom
    if t <= 0.05:  # Behind camera or too close to lens
        return None

    pt = ray * t
    return (float(pt[0]), float(pt[1]), float(pt[2]))


def place_wall_fixtures(
    world,
    item,
    wall_pixels: Dict[str, Sequence[Tuple[int, int]]],
    oriented_walls: Sequence[Any],
    *,
    f: float,
    cx: float,
    cy: float,
    w: int,
    h: int,
    pre: str = "",
    crop_pass: Optional[HighResCropPass] = None,
    image_array: Optional[np.ndarray] = None,
    target_classes: Sequence[str] = HighResCropPass.DEFAULT_TARGET_CLASSES,
) -> Dict[str, Any]:
    """Detect and place wall-mounted fixtures on fitted wall planes in the World.

    Returns a facts summary dictionary detailing attempted regions, detected fixtures,
    and placed entities.
    """
    facts: Dict[str, Any] = {
        "attempted": True,
        "method": "HighResCropPass + optical ray intersection on host wall planes",
        "host_walls_searched": len(wall_pixels),
        "fixtures_detected": 0,
        "fixtures_placed": 0,
        "placed_ids": [],
        "rejected": [],
    }

    if not wall_pixels or not oriented_walls:
        facts["attempted"] = False
        facts["reason"] = "no wall planes available for fixture mounting"
        return facts

    # Map host wall plane entity ID to oriented plane
    wall_plane_map = {op.plane.plane_id: op for op in oriented_walls if hasattr(op, "plane")}
    if not wall_plane_map:
        wall_plane_map = {f"wall_{i}": op for i, op in enumerate(oriented_walls)}

    # Acquire image array
    if image_array is None:
        try:
            from pathlib import Path
            from urllib.parse import unquote, urlparse
            from urllib.request import url2pathname
            from PIL import Image

            from engine.core.image_io import open_oriented

            u = urlparse(getattr(item, "source_uri", str(item)))
            path = Path(url2pathname(unquote(u.path)) if u.scheme == "file" else getattr(item, "source_uri", str(item)))
            with open_oriented(path) as im:
                image_array = np.array(im.convert("RGB"))
        except Exception as exc:
            facts["attempted"] = False
            facts["reason"] = f"could not load image for crop pass: {exc}"
            return facts

    img_h, img_w = image_array.shape[:2]

    # Initialize HighResCropPass if not provided
    if crop_pass is None:
        crop_pass = HighResCropPass(target_classes=target_classes)

    fixture_count = 0

    for host_eid, wpix in wall_pixels.items():
        if not wpix:
            continue

        op = wall_plane_map.get(host_eid)
        if op is None:
            continue

        # Compute host wall bounding region in image coordinates
        rows = [p[0] for p in wpix]
        cols = [p[1] for p in wpix]
        r_min, r_max = max(0, min(rows)), min(img_h - 1, max(rows))
        c_min, c_max = max(0, min(cols)), min(img_w - 1, max(cols))

        # Discard degenerate regions (< 30px width or height)
        if (r_max - r_min) < 30 or (c_max - c_min) < 30:
            continue

        wall_region = (float(c_min), float(r_min), float(c_max), float(r_max))

        # Run crop pass over the wall region
        frame_id = getattr(item, "id", "single_view")
        crop_res = crop_pass.run_pass(
            image_array,
            candidate_regions=[wall_region],
            frame_id=frame_id,
        )

        facts["fixtures_detected"] += len(crop_res.accepted_observations)
        for rej in crop_res.rejected_detections:
            facts["rejected"].append({
                "class_path": rej.class_path,
                "reason": rej.reason,
                "confidence": rej.confidence,
                "host_wall": host_eid,
            })

        # Plane parameters (n·x + d = 0)
        plane_normal = op.normal
        plane_d = op.d

        # Camera is at the origin: the outward wall normal is the one pointing back to it.
        normal = np.asarray(plane_normal, dtype=float) * (1.0 if plane_d > 0 else -1.0)
        up = np.array([0.0, 1.0, 0.0]) - normal * normal[1]
        up /= np.linalg.norm(up)
        right = np.cross(up, normal)

        def on_wall(u_px, v_px):
            pt = unproject_ray_to_plane(u_px * (w / float(img_w)), v_px * (h / float(img_h)), f, cx, cy,
                                        plane_normal, plane_d)
            return None if pt is None else np.asarray(pt)

        plates: list = []
        modules: list = []
        for obs in crop_res.accepted_observations:
            if obs.bbox_px is None:
                continue
            x0, y0, x1, y1 = obs.bbox_px
            um, vm = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            pts = [on_wall(*p) for p in ((um, vm), (x0, vm), (x1, vm), (um, y0), (um, y1))]
            if any(p is None for p in pts):
                facts["rejected"].append({
                    "class_path": obs.label,
                    "reason": "ray does not intersect host wall plane in front of camera",
                    "host_wall": host_eid,
                })
                continue
            size = (abs(float((pts[2] - pts[1]) @ right)), abs(float((pts[4] - pts[3]) @ up)))
            leaf = re.split(r"[/.]", obs.label)[-1]
            (plates if leaf == "switchboard" else modules).append((obs, leaf, tuple(map(float, pts[0])), size))

        def add(build, observations):
            for ent, obs in zip(build.entities, observations):
                ent.type = EntityType.INFRASTRUCTURE
                rel = Relationship(
                    kind=RelationshipKind.MOUNTED_ON, target_id=host_eid, confidence=float(obs.confidence),
                    provenance=Provenance.INFERRED,
                    metadata={"basis": "optical ray unprojection onto fitted wall plane",
                              "pixel_box": [float(c) for c in obs.bbox_px]})
                ent.relationships.append(rel)
                ent.name = f"{ent.name} on {host_eid}"
                ent.uncertainty = Uncertainty(confidence=float(obs.confidence),
                                              note="optical ray unprojection onto fitted wall plane")
                ent.custom_properties.update(subclass=obs.label, host_wall=host_eid,
                                             pixel_box=[float(c) for c in obs.bbox_px])
                if hasattr(world, "relationships"):
                    world.relationships.append(rel)
                facts["fixtures_placed"] += 1
                facts["placed_ids"].append(ent.id)
            build.add_to(world)

        def module_obs(obs, leaf, center, size):
            return ModuleObservation(_MODULE + leaf, center, size, float(obs.confidence), (obs.image_id,))

        def new_id(leaf):
            nonlocal fixture_count
            fixture_count += 1
            return f"{pre}fixture_{leaf}_{fixture_count - 1:03d}"

        used = set()
        for p_obs, _, p_center, p_size in plates:
            x0, y0, x1, y1 = p_obs.bbox_px
            inside = [i for i, (o, leaf, _, _) in enumerate(modules)
                      if i not in used and leaf in ("socket", "switch")
                      and x0 <= (o.bbox_px[0] + o.bbox_px[2]) / 2 <= x1 and y0 <= (o.bbox_px[1] + o.bbox_px[3]) / 2 <= y1]
            used.update(inside)
            build = build_switchboard(
                PlateObservation(p_center, cast("tuple[float, float, float]", tuple(map(float, normal))), cast("tuple[float, float, float]", tuple(map(float, up))), size_m=p_size,
                                 confidence=float(p_obs.confidence), evidence_ids=(p_obs.image_id,),
                                 host_wall_id=host_eid),
                [replace(module_obs(*modules[i]), attributes={"obs_index": i}) for i in inside], entity_id=new_id("switchboard"),
                tolerance_m=0.05 * min(p_size))
            plate = build.entities[0]
            plate.relationships.clear()                      # MOUNTED_ON below replaces the builder's ATTACHED_TO
            # the builder orders modules by position; the tag says which observation each entity came from
            ordered = [modules[e.custom_properties["attributes"].pop("obs_index")][0] for e in build.entities[1:]]
            add(build, [p_obs, *ordered])

        for i, (obs, leaf, center, size) in enumerate(modules):
            if i in used:
                continue
            if leaf not in ("socket", "switch"):
                facts["rejected"].append({"class_path": obs.label, "reason": "no assembly for this fixture class",
                                          "host_wall": host_eid})
                continue
            add(build_module(module_obs(obs, leaf, center, size), cast("tuple[float, float, float]", tuple(map(float, normal))), up=cast("tuple[float, float, float]", tuple(map(float, up))),
                             entity_id=new_id(leaf)), [obs])

    return facts


def place_ceiling_fans(world, item, detections, *, ceiling_op, ceiling_eid, f: float, cx: float, cy: float,
                       min_score: float) -> Dict[str, Any]:
    """One assembly per "ceiling fan" detection, hung where the box centre's ray meets the fitted ceiling plane.

    Only the motor and hub a fan cannot be without are recorded, with unknown sizes; a rod or blades the detector
    did not report are not created. No ceiling plane: nothing is placed."""
    facts: Dict[str, Any] = {"detected": len(detections), "placed": 0, "rejected": []}
    for i, d in enumerate(detections):
        x0, y0, x1, y1 = d.box_xyxy
        pt = None
        if ceiling_op is not None:
            pt = unproject_ray_to_plane((x0 + x1) / 2, (y0 + y1) / 2, f, cx, cy, ceiling_op.normal, ceiling_op.d)
        if d.score < min_score or pt is None:
            facts["rejected"].append({"label": d.label, "reason": "low confidence" if d.score < min_score
                                      else "no ceiling plane under the box: the fan cannot be placed"})
            continue
        normal = np.asarray(ceiling_op.normal, dtype=float)
        down = normal if float(normal @ pt) < 0 else -normal       # the side of the ceiling the camera is on
        seen: Dict[str, Any] = dict(evidence_ids=(item.id,), confidence=float(d.score))
        build = build_ceiling_fan(f"{item.id}_fan{i + 1}", axis_point=pt, axis=cast("tuple[float, float, float]", tuple(float(v) for v in down)),
                                  motor=CylinderPart(**seen), hub=CylinderPart(**seen), host_ceiling_id=ceiling_eid)
        build.entities[0].custom_properties["dimensions"] = {"footprint_diameter": dim(
            (x1 - x0) / f * pt[2], False,
            "box width at the ceiling-plane depth; the fan hangs below, so an upper bound")}
        build.entities[0].custom_properties["position_basis"] = "box centre ray on the ceiling plane (rod length unknown)"
        build.add_to(world)
        facts["placed"] += 1
    return facts
