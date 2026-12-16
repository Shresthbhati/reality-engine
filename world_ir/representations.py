"""Multi-representation geometry contract.

One physical entity may carry several geometries at once: a measured point cloud, a meshed surface, a TSDF
volume, a Gaussian-splat appearance, a coarse semantic box, simplified LODs. They are NOT forced into one
mesh. The contract is deliberately small and lives on the existing structures:

* `Entity.geometry_ids` lists every representation of the entity (already there).
* `Geometry.type` says what it is; `Geometry.lod_level` orders simplifications of the same type.
* `Geometry.frame` (additive) names the coordinate frame the geometry is expressed in; "" = the world's own.
* `Geometry.derived_from` (additive) names the geometry this one was computed from, so a representation's
  provenance is traceable and an edit to the source can invalidate what was built from it.

This module reads that contract; it never creates a representation (no geometry is manufactured here).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Set, Tuple

from world_ir.coordinates import Frame
from world_ir.schema_v1 import Geometry

KNOWN_FRAMES = frozenset(f.value for f in Frame)


# What each representation can and cannot support. Preference order = which type is authoritative when several exist.
# A bounding box is not a mesh, a point cloud is not a watertight solid, a splat is not a metric surface: an operation
# a type cannot support is simply absent from its row, so `authoritative_representation` returns None instead of
# quietly substituting something that only looks similar.
OPERATIONS: Dict[str, Tuple[str, ...]] = {
    "surface_area":      ("mesh", "terrain"),
    "closed_volume":     ("mesh", "voxel", "tsdf"),            # a mesh additionally has to be closed (geometry_quality)
    "ray_cast":          ("mesh", "terrain", "voxel", "box"),
    "plan_footprint":    ("mesh", "pointcloud", "terrain", "box", "plane"),   # bounds-grade unless declared exact
    "point_sampling":    ("pointcloud", "mesh"),
    "appearance_render": ("gaussian_splat", "mesh", "pointcloud"),
    "export_mesh":       ("mesh",),
    "volume_fusion":     ("tsdf", "voxel"),
    "semantic_box":      ("box",),
}

CONVERSIONS: Dict[Tuple[str, str], str] = {
    ("pointcloud", "mesh"): "surface reconstruction (needs oriented, dense-enough points; result is an estimate)",
    ("mesh", "pointcloud"): "surface sampling",
    ("tsdf", "mesh"): "marching cubes at the truncation band",
    ("mesh", "tsdf"): "voxel fusion at a chosen resolution (loses detail below it)",
    ("mesh", "voxel"): "voxelisation at a chosen resolution",
    ("voxel", "mesh"): "surface extraction",
    ("gaussian_splat", "pointcloud"): "splat centres only: positions, no calibrated surface or scale",
    ("mesh", "box"): "bounds", ("pointcloud", "box"): "bounds", ("tsdf", "box"): "bounds", ("voxel", "box"): "bounds",
    ("mesh", "mesh"): "simplification / re-meshing (LOD)",
}


def can_derive(src_type: str, dst_type: str) -> Tuple[bool, str]:
    """May a `dst_type` representation be computed from a `src_type` one? Anything that would have to INVENT the
    missing information (box -> mesh, point cloud -> watertight solid, splat -> metric mesh) is refused."""
    why = CONVERSIONS.get((src_type, dst_type))
    return (True, why) if why else (False, f"{src_type} does not carry the information needed to derive {dst_type}")


def authoritative_representation(world, entity_id: str, operation: str):
    """The geometry that should serve `operation` for the entity, or None when none of its representations can
    (never a lookalike). Within the preferred type: metric over relative over unstated scale, then higher LOD."""
    prefs = OPERATIONS.get(operation)
    if prefs is None:
        raise ValueError(f"unknown operation {operation!r}; known: {sorted(OPERATIONS)}")
    entity = world.entities.get(entity_id)
    if entity is None:
        return None
    rank = {"metric": 0, "relative": 1, "": 2, "unknown": 3}
    for t in prefs:
        cands = [world.geometries[g] for g in entity.geometry_ids if g in world.geometries and world.geometries[g].type.value == t]
        if cands:
            cands.sort(key=lambda g: (rank.get(g.metric_status, 3), -g.lod_level, g.id))
            return cands[0]
    return None


def representations_of(world, entity_id: str) -> Dict[str, List[Geometry]]:
    """The entity's resolvable geometries grouped by type value, each group ordered (lod_level, id).
    Dangling ids are skipped here; `world.validate()` is what reports them."""
    entity = world.entities.get(entity_id)
    groups: Dict[str, List[Geometry]] = {}
    if entity is None:
        return groups
    for gid in entity.geometry_ids:
        g = world.geometries.get(gid)
        if g is not None:
            groups.setdefault(g.type.value, []).append(g)
    for members in groups.values():
        members.sort(key=lambda g: (g.lod_level, g.id))
    return groups


def geometry_dependents(world, changed_geometry_ids: Iterable[str]) -> Tuple[Set[str], Set[str]]:
    """(geometry ids, entity ids) that must be re-examined when `changed_geometry_ids` change: the changed
    geometries, everything transitively `derived_from` them, and every entity that references any of those.
    Relationship edges are NOT followed here (use world_ir.incremental.affected_closure for those)."""
    children: Dict[str, Set[str]] = {}
    for gid, g in world.geometries.items():
        if g.derived_from:
            children.setdefault(g.derived_from, set()).add(gid)
    stale: Set[str] = {gid for gid in changed_geometry_ids if gid in world.geometries}
    frontier = list(stale)
    while frontier:
        for child in children.get(frontier.pop(), ()):
            if child not in stale:
                stale.add(child)
                frontier.append(child)
    entities = {eid for eid, e in world.entities.items() if stale.intersection(e.geometry_ids)}
    return stale, entities


def representation_conflicts(world, min_iou: float = 0.25) -> List[Tuple[str, str, str, str]]:
    """(entity id, geometry a, geometry b, 'confirmed'|'suspected') for representations of ONE entity whose bounds do
    not describe the same place. Different representations legitimately differ in extent (a semantic box is looser than
    a mesh), so only DISJOINT bounds are confirmed contradictions and low overlap is merely suspected. Geometries in
    different recorded frames or units are not compared (not comparable, never assumed equal)."""
    out: List[Tuple[str, str, str, str]] = []
    for eid in sorted(world.entities):
        gs = [world.geometries[g] for g in world.entities[eid].geometry_ids
              if g in world.geometries and world.geometries[g].bounds_min is not None and world.geometries[g].bounds_max is not None]
        for i, a in enumerate(gs):
            for b in gs[i + 1:]:
                if (a.frame and b.frame and a.frame != b.frame) or (a.units and b.units and a.units != b.units):
                    continue
                lo_a, hi_a = (a.bounds_min.x, a.bounds_min.y, a.bounds_min.z), (a.bounds_max.x, a.bounds_max.y, a.bounds_max.z)
                lo_b, hi_b = (b.bounds_min.x, b.bounds_min.y, b.bounds_min.z), (b.bounds_max.x, b.bounds_max.y, b.bounds_max.z)
                if not all(math.isfinite(c) for c in lo_a + hi_a + lo_b + hi_b):
                    continue
                inter = [min(hi_a[k], hi_b[k]) - max(lo_a[k], lo_b[k]) for k in range(3)]
                if any(x < 0 for x in inter):
                    out.append((eid, a.id, b.id, "confirmed"))
                    continue
                vol = lambda lo, hi: math.prod(max(0.0, hi[k] - lo[k]) for k in range(3))  # noqa: E731
                union = vol(lo_a, hi_a) + vol(lo_b, hi_b) - math.prod(inter)
                if union > 0 and math.prod(inter) / union < min_iou:
                    out.append((eid, a.id, b.id, "suspected"))
    return out


def derivation_problems(world) -> List[Tuple[str, str, str]]:
    """(severity, code, message) for broken derivation links and unknown frames. Deterministic order."""
    out: List[Tuple[str, str, str]] = []
    for gid in sorted(world.geometries):
        g = world.geometries[gid]
        if g.frame and g.frame not in KNOWN_FRAMES:
            out.append(("warning", "geometry_unknown_frame", f"geometry {gid} names unknown frame {g.frame!r}"))
        if g.derived_from == gid:
            out.append(("error", "geometry_derivation_cycle", f"geometry {gid} is derived from itself"))
        elif g.derived_from and g.derived_from not in world.geometries:
            out.append(("error", "geometry_derivation_dangling", f"geometry {gid} derives from unknown geometry {g.derived_from}"))
    for eid, ga, gb, status in representation_conflicts(world):
        out.append(("warning", "geometry_representations_disagree",
                    f"entity {eid}: geometries {ga} and {gb} describe different places ({status})"))
    reported: Set[str] = set()
    for gid in sorted(world.geometries):
        chain: List[str] = []
        cur = gid
        while cur in world.geometries and cur not in chain:
            chain.append(cur)
            cur = world.geometries[cur].derived_from
        if cur in chain:  # the walk came back onto its own chain
            cycle = chain[chain.index(cur):]
            if len(cycle) > 1 and min(cycle) not in reported:
                reported.add(min(cycle))
                out.append(("error", "geometry_derivation_cycle", f"geometry derivation cycle: {' -> '.join(sorted(cycle))}"))
    return out
