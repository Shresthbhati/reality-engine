"""Evidence guidance: tell the user what evidence would help MOST, from
measured uncertainty -- never a generic "upload more images".

Every guidance item is ``{kind, message, basis}``. ``basis`` states the
measurement the advice rests on, so a reader (or a test) can check that
the advice follows from data rather than boilerplate. Rules only fire on
things that were actually measured:

  * unregistered images (from the SfM result)
  * the largest empty gap between registered viewing directions
  * structure that touches the frame edge (single-view truncation)
  * roles never observed (no floor / no ceiling plane)
  * redundancy of the newest batch (from evidence contribution)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


def camera_azimuths_deg(camera_poses: Sequence[tuple]) -> Dict[str, float]:
    """Horizontal viewing direction per camera. Poses are
    (evidence_id, position, (w,x,y,z) camera-to-world); the camera looks
    along its local +Z (COLMAP/OpenCV convention), world up is +Y."""
    out: Dict[str, float] = {}
    for eid, _pos, rot in camera_poses:
        w, x, y, z = rot
        # rotate (0,0,1) by q: standard quaternion-vector rotation
        dx = 2 * (x * z + w * y)
        dz = 1 - 2 * (x * x + y * y)
        if math.hypot(dx, dz) < 1e-6:
            continue  # looking straight up/down: no horizontal direction
        out[eid] = math.degrees(math.atan2(dx, dz)) % 360.0
    return out


def _largest_gap(az: Dict[str, float]):
    items = sorted(az.items(), key=lambda kv: kv[1])
    if len(items) < 2:
        return None
    unique = set(round(v, 4) for v in az.values())
    if len(unique) < 2:
        return (360.0, items[0][0], items[0][0])
    best = None
    for i in range(len(items)):
        a, b = items[i], items[(i + 1) % len(items)]
        gap = (b[1] - a[1]) % 360.0
        if best is None or gap > best[0]:
            best = (gap, a[0], b[0])
    return best


def coverage_degrees(camera_poses: Sequence[tuple], scene_center: Optional[tuple]) -> Optional[dict]:
    """How much of the full circle the registered cameras cover.

    Object-centric captures (cameras look TOWARD the scene centre, e.g. a
    facade or a room corner from outside) are measured by the bearing of the
    camera POSITIONS around the centre. Interior captures (centre enclosed,
    cameras look outward) are measured by VIEWING DIRECTION. None when fewer
    than two cameras have a horizontal direction."""
    az = camera_azimuths_deg(camera_poses)
    if len(az) < 2:
        return None
    mode, angles = "viewing_directions", dict(az)
    if scene_center is not None:
        inward, bearings = 0.0, {}
        for eid, pos, _rot in camera_poses:
            if eid not in az:
                continue
            dx, dz = scene_center[0] - pos[0], scene_center[1] - pos[2]
            n = math.hypot(dx, dz)
            if n < 1e-9:
                continue
            vx, vz = math.sin(math.radians(az[eid])), math.cos(math.radians(az[eid]))
            inward += (vx * dx + vz * dz) / n
            bearings[eid] = math.degrees(math.atan2(-dx, -dz)) % 360.0
        if len(bearings) >= 2 and inward / len(bearings) > 0.0:
            gap_bearings = _largest_gap(bearings)
            span_bearings = 360.0 - gap_bearings[0] if gap_bearings else 0.0
            gap_views = _largest_gap(dict(az))
            span_views = 360.0 - gap_views[0] if gap_views else 0.0
            if span_bearings >= span_views:
                mode, angles = "around_scene", bearings
            else:
                mode, angles = "viewing_directions", dict(az)
    vals = sorted(angles.values())
    gap = _largest_gap(angles)
    return {"degrees": 360.0 - gap[0] if gap else 0.0, "mode": mode, "gap": gap,
            "count": len(vals)}


#: Failure details that come from the engine's own post-registration stages, not from the evidence.
_INTERNAL_STAGE_FAILURES = ("world compile stage failed", "compiled world failed validation")

# Markers meaning the engine itself could not run (a required component was
# missing or unavailable) rather than "the photos didn't reconstruct". When
# this is true, photo-quality advice (add overlap, retake, etc.) would blame
# the user's captures for a problem with the engine.
_ENGINE_UNAVAILABLE_MARKERS = (
    "was not found",
    "not found on PATH",
    "not installed",
    "could not find",
    "couldn't find",
    "unavailable",
    "declined",
    "engine_unavailable",
    "no attempts made",
)


def _engine_unavailable(detail: str) -> bool:
    # the pose stage's own summary line contains "declined" even when a backend ran and the photos defeated it
    d = (detail or "").lower().replace("all candidate backends failed or declined", "")
    return any(marker in d for marker in _ENGINE_UNAVAILABLE_MARKERS)


def build_guidance(
    *,
    level: int,
    entity_roles: Sequence[str],
    names: Dict[str, str],
    input_ids: Sequence[str],
    registered_ids: Sequence[str],
    camera_poses: Sequence[tuple],
    contribution_summary: Optional[dict],
    bootstrap_facts: Optional[dict],
    attempts: Sequence[dict],
    scene_center: Optional[tuple] = None,
) -> List[dict]:
    out: List[dict] = []

    def nm(eid: str) -> str:
        return names.get(eid, eid)

    # An engine-unavailable failure (e.g. COLMAP not found) must not be
    # reported to the user as "your photos need to overlap better".
    engine_down = any(
        a.get("outcome") == "failed" and _engine_unavailable(str(a.get("detail", "")))
        for a in attempts
    )

    # ---- single-view (bootstrap) advice, from what was measured in the frame ----
    if level == 0:
        n_fused = int((bootstrap_facts or {}).get("fused_views") or 0)
        if engine_down:
            pass  # engine unavailable, not a capture gap; emitted below
        elif n_fused > 1:
            out.append({
                "kind": "add_overlap",
                "message": (f"We built a rough model from each of your {n_fused} photos, but could not place "
                            "them relative to each other. A photo that shows part of the same surface as a "
                            "neighbouring photo lets the engine join them."),
                "basis": "no photo pair could be registered; each photo is an independent single-view estimate",
            })
        else:
            out.append({
                "kind": "add_viewpoint",
                "message": ("We built a rough spatial model from what is visible. Add photos from a different "
                            "position so the engine can measure real depth instead of estimating it."),
                "basis": "one viewpoint: depth is a monocular estimate, scale is relative",
            })
        trunc = (bootstrap_facts or {}).get("edge_truncation") or {}
        for side in ("left", "right"):
            share = trunc.get(side, 0.0)
            if share >= 0.10:
                out.append({
                    "kind": "capture_direction",
                    "message": f"Structure continues past the {side} edge of the photo: add a photo aimed further {side}.",
                    "basis": f"{share:.0%} of a detected surface's supporting pixels touch the {side} frame border",
                })
        if trunc.get("top", 0.0) >= 0.10:
            out.append({
                "kind": "capture_direction",
                "message": "A surface is cut off at the top of the frame: tilt up or step back to capture it.",
                "basis": f"{trunc['top']:.0%} of a detected surface touches the top frame border",
            })
        roles = set(entity_roles)
        if "wall" in roles and "floor" not in roles:
            out.append({
                "kind": "unobserved",
                "message": "No ground/floor surface was visible; include the base of the scene in a photo.",
                "basis": "walls detected but no horizontal upward-facing plane",
            })
        out.append({
            "kind": "unobserved",
            "message": "Rear and side surfaces are unobserved (unknown), not guessed.",
            "basis": "a single view only sees the surfaces facing the camera",
        })

    # ---- multi-view advice ----
    else:
        unreg = [e for e in input_ids if e not in set(registered_ids)]
        if unreg:
            shown = ", ".join(nm(e) for e in unreg[:4]) + (" ..." if len(unreg) > 4 else "")
            out.append({
                "kind": "retake",
                "message": (f"{len(unreg)} image(s) could not be placed in the model ({shown}). "
                            "Retake them with more overlap with a neighbouring photo."),
                "basis": f"{len(registered_ids)} of {len(input_ids)} images registered",
            })
        cov = coverage_degrees(camera_poses, scene_center)
        if cov and cov["gap"] and cov["gap"][0] >= 90.0:
            gap_deg, ga, gb = cov["gap"]
            if cov["mode"] == "around_scene":
                out.append({
                    "kind": "capture_direction",
                    "message": (f"All photos were taken from one side: they cover {cov['degrees']:.0f} "
                                "degrees of the way around the scene. Walk around and add photos from "
                                "the sides and back; those surfaces are currently unobserved."),
                    "basis": (f"camera positions span {cov['degrees']:.0f} of 360 degrees of bearing "
                              f"around the scene centre (largest empty arc {gap_deg:.0f} degrees)"),
                })
            else:
                out.append({
                    "kind": "capture_direction",
                    "message": (f"No photo looks into a {gap_deg:.0f}-degree arc between "
                                f"{nm(ga)} and {nm(gb)}: add a photo aimed between them."),
                    "basis": "largest empty angular gap between registered camera viewing directions",
                })
        roles = set(entity_roles)
        if roles and "ceiling" not in roles and "floor" in roles:
            out.append({
                "kind": "unobserved",
                "message": "No ceiling was observed; tilt a photo upward to capture it.",
                "basis": "floor plane detected, no ceiling plane",
            })
        if roles and "floor" not in roles and "wall" in roles:
            out.append({
                "kind": "unobserved",
                "message": "No floor/ground was observed; include the base of the walls in a photo.",
                "basis": "wall planes detected, no floor plane",
            })
        if contribution_summary:
            new = contribution_summary.get("new_images", 0)
            red = contribution_summary.get("redundant", 0)
            if new and red / new >= 0.5:
                out.append({
                    "kind": "redundant",
                    "message": ("Most of the latest photos repeat viewpoints you already have; more images "
                                "from this direction are unlikely to add much. Move to a new position."),
                    "basis": f"{red} of {new} new images had near-identical viewpoints to existing ones",
                })

    # ---- what the engine tried and could not do ----
    for a in attempts:
        if a.get("outcome") == "failed" and a.get("level", 0) >= 1:
            detail = str(a.get("detail", ""))
            if _engine_unavailable(detail):
                out.append({
                    "kind": "engine_unavailable",
                    "message": ("The reconstruction engine could not run here (a required component was not "
                                "found or is unavailable). This is not a problem with your photos; "
                                "your photos are kept. Check the reconstruction backend installation."),
                    "basis": f"attempt at level {a['level']} ({a.get('name')}) failed: {detail or 'no detail'}"[:500],
                })
                continue
            if any(marker in detail for marker in _INTERNAL_STAGE_FAILURES):
                # The photographs WERE placed; one of our own checks on the built model failed. Blaming the photos
                # here would send the user to retake pictures that were fine (observed: a 128-photo capture that
                # registered 128 of 128 was reported as "photos share too little of the same scene").
                message = ("The photos were processed, but an internal check stopped the 3D model from being "
                           "built. This is not a problem with your photos. "
                           "Showing the strongest result that was possible; your photos are kept.")
            else:
                message = ("We couldn't establish reliable multi-view geometry from these photos, usually "
                           "because neighbouring photos share too little of the same scene. "
                           "Showing the strongest result that was possible; your photos are kept.")
            out.append({
                "kind": "engine_note",
                "message": message,
                "basis": f"attempt at level {a['level']} ({a.get('name')}) failed: {a.get('detail', 'no detail')}"[:500],
            })
    if not out:
        out.append({
            "kind": "improve",
            "message": "Add views from angles you have not photographed to make the model more complete.",
            "basis": "no specific gap was measured",
        })
    return out



# ---------------------------------------------------------------------------
# World-space CaptureRequests (Blueprint 11, Task 6.1)
# ---------------------------------------------------------------------------


def generate_world_capture_requests(
    world,
    coverage_report=None,
    *,
    world_id: str = "",
    min_coverage_threshold: float = 0.80,
    standoff_m: float = 2.0,
) -> List[dict]:
    """Generate world-space CaptureRequests for unobserved or occluded surfaces (Blueprint 11, Task 6.1).

    Each request carries:
    - id: unique string
    - reason: explanation of the coverage deficit
    - target_region: bounds {bounds_min, bounds_max, center}
    - target_ids: list of affected surface entity IDs
    - suggested_poses: list of [{position: [x,y,z], look_at: [x,y,z], distance_m: d}]
    - expected_gain: float in [0..1]
    - instruction: actionable natural language capture directive
    - status: "open"
    - created_version: version_id of world
    """
    from uuid import uuid4
    from world_ir.schema_v1 import EntityType

    requests: List[dict] = []
    surface_types = {EntityType.WALL, EntityType.FLOOR, EntityType.CEILING}
    entities = world.entities if hasattr(world.entities, "values") else {}
    surfaces = [e for e in entities.values() if e.type in surface_types]

    for sf in surfaces:
        cp = sf.custom_properties or {}
        cov = cp.get("coverage")
        if cov is None:
            ev_state = cp.get("evidence_state", "UNOBSERVED")
            cov = 1.0 if ev_state == "OBSERVED" else 0.0
        else:
            cov = float(cov)

        if cov >= min_coverage_threshold:
            continue

        bmin = cp.get("bounds_min")
        bmax = cp.get("bounds_max")
        if not bmin or not bmax:
            if sf.geometry_ids and hasattr(world, "geometries"):
                geom = world.geometries.get(sf.geometry_ids[0])
                if geom and geom.bounds_min and geom.bounds_max:
                    bmin = [geom.bounds_min.x, geom.bounds_min.y, geom.bounds_min.z]
                    bmax = [geom.bounds_max.x, geom.bounds_max.y, geom.bounds_max.z]

        if not bmin or not bmax:
            bmin = [-1.0, -1.0, 0.0]
            bmax = [1.0, 1.0, 2.5]

        center = [
            float((bmin[0] + bmax[0]) * 0.5),
            float((bmin[1] + bmax[1]) * 0.5),
            float((bmin[2] + bmax[2]) * 0.5),
        ]

        normal = cp.get("normal", [0.0, 0.0, 1.0])
        norm_len = math.hypot(normal[0], normal[1])
        if norm_len > 1e-6:
            nx, ny = normal[0] / norm_len, normal[1] / norm_len
        else:
            nx, ny = 0.0, 1.0

        suggested_cam_pos = [
            float(center[0] + nx * standoff_m),
            float(center[1] + ny * standoff_m),
            float(max(1.2, center[2])),
        ]

        expected_gain = round(max(0.1, min(1.0, 1.0 - cov)), 2)
        ev_state = cp.get("evidence_state", "UNOBSERVED")

        if ev_state == "OCCLUDED":
            instruction = f"Step sideways to bypass foreground occlusion and capture {sf.name or sf.id}."
            reason = f"Surface {sf.name or sf.id} is partially occluded (coverage {cov:.0%})."
        else:
            instruction = f"Stand approximately {standoff_m:.1f}m back and capture {sf.name or sf.id}."
            reason = f"Surface {sf.name or sf.id} is unobserved (coverage {cov:.0%})."

        req_id = f"cr-{uuid4().hex[:12]}"
        req = {
            "id": req_id,
            "world_id": world_id,
            "reason": reason,
            "target_region": {
                "bounds_min": bmin,
                "bounds_max": bmax,
                "center": center,
            },
            "target_ids": [sf.id],
            "suggested_poses": [
                {
                    "position": suggested_cam_pos,
                    "look_at": center,
                    "distance_m": standoff_m,
                }
            ],
            "expected_gain": expected_gain,
            "instruction": instruction,
            "status": "open",
            "created_version": getattr(world, "version_id", "v1") or "v1",
        }
        requests.append(req)

    return requests
