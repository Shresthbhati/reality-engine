"""Staged account of what a world actually derived about a building, and on what evidence.

The compiler stages are fixed (envelope, storeys, floors/ceilings, walls, openings, rooms, connectivity,
architectural elements, object placements, semantic relationships). For every stage this reports one of:

  derived              entities/edges exist and every one carries a traceable evidence reference
  derived_unevidenced  entities exist but some cite no evidence (their ids are listed; never silently accepted)
  not_derived          nothing was derived. This is a STATEMENT, not a failure: no evidence was supplied, and
                       nothing was invented to fill the stage.

Evidence trace for an entity = any of: `entity.observations`, `custom_properties["observation_ids"|"evidence_ids"]`,
the `evidence_ids` of a geometry it references, an `external_references` entry. Unknown regions are counted apart
and never as derived structure. Read-only; reconstructs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from world_ir.schema_v1 import EntityType, RelationshipKind
from world_ir.unknown_region import is_unknown_region

_ENTITY_STAGES: Tuple[Tuple[str, frozenset], ...] = (
    ("1_building_envelope", frozenset({EntityType.BUILDING})),
    ("2_storeys", frozenset({EntityType.STOREY, EntityType.LEVEL})),
    ("3_floors_and_ceilings", frozenset({EntityType.FLOOR, EntityType.CEILING})),
    ("4_walls", frozenset({EntityType.WALL})),
    ("5_openings", frozenset({EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING})),
    ("6_rooms", frozenset({EntityType.ROOM, EntityType.CORRIDOR})),
)
_ARCHITECTURAL = frozenset({EntityType.COLUMN, EntityType.BEAM, EntityType.STAIRS, EntityType.ROOF})
_PLACEMENTS = frozenset({EntityType.FURNITURE, EntityType.SUPPORT_SURFACE})
_CONNECTIVITY = {RelationshipKind.CONNECTS, RelationshipKind.ADJOINS, RelationshipKind.ADJACENT_TO}
_SEMANTIC = {RelationshipKind.INSIDE, RelationshipKind.PART_OF, RelationshipKind.CONTAINS, RelationshipKind.MOUNTED_ON,
             RelationshipKind.SUPPORTED_BY, RelationshipKind.SUPPORTS, RelationshipKind.RESTS_ON, RelationshipKind.EMBEDDED_IN}


@dataclass(frozen=True)
class StageResult:
    stage: str
    status: str                     # derived | derived_unevidenced | not_derived
    count: int
    unevidenced: Tuple[str, ...] = ()
    note: str = ""

    def to_dict(self) -> dict:
        return {"stage": self.stage, "status": self.status, "count": self.count,
                "unevidenced": list(self.unevidenced), "note": self.note}


@dataclass(frozen=True)
class BuildingStageReport:
    stages: Tuple[StageResult, ...]
    unknown_regions: Tuple[str, ...]

    def stage(self, name: str) -> StageResult:
        return next(s for s in self.stages if s.stage == name)

    def to_dict(self) -> dict:
        return {"stages": [s.to_dict() for s in self.stages], "unknown_regions": list(self.unknown_regions)}


def has_evidence(world, entity) -> bool:
    props = entity.custom_properties if isinstance(entity.custom_properties, dict) else {}
    if entity.observations or props.get("observation_ids") or props.get("evidence_ids") or entity.external_references:
        return True
    return any(world.geometries[g].evidence_ids or world.geometries[g].observations
               for g in entity.geometry_ids if g in world.geometries)


def _entity_stage(world, name: str, types: frozenset) -> StageResult:
    members = sorted(e.id for e in world.entities.values() if e.type in types and not is_unknown_region(e))
    if not members:
        return StageResult(name, "not_derived", 0, note="no evidence supplied for this stage; nothing was invented")
    missing = tuple(m for m in members if not has_evidence(world, world.entities[m]))
    return StageResult(name, "derived_unevidenced" if missing else "derived", len(members), missing)


def _edge_stage(world, name: str, kinds, spaces_only: bool = False) -> StageResult:
    space = {EntityType.ROOM, EntityType.CORRIDOR}
    n = sum(1 for e in world.entities.values() for r in e.relationships
            if r.kind in kinds and r.target_id in world.entities
            and (not spaces_only or (e.type in space and world.entities[r.target_id].type in space)))
    if not n:
        return StageResult(name, "not_derived", 0, note="no relationship edges of this kind recorded")
    return StageResult(name, "derived", n)


def building_stage_report(world) -> BuildingStageReport:
    stages: List[StageResult] = [_entity_stage(world, n, t) for n, t in _ENTITY_STAGES]
    stages.append(_edge_stage(world, "7_room_connectivity", _CONNECTIVITY, spaces_only=True))
    stages.append(_entity_stage(world, "8_architectural_elements", _ARCHITECTURAL))
    stages.append(_entity_stage(world, "9_object_placements", _PLACEMENTS))
    stages.append(_edge_stage(world, "10_semantic_relationships", _SEMANTIC))
    unknown = tuple(sorted(e.id for e in world.entities.values() if is_unknown_region(e)))
    return BuildingStageReport(tuple(stages), unknown)


# ------------------------------------------------------------------------------------------------------------------
# Coverage: what exists, what is unknown, and how far each element got

from enum import Enum  # noqa: E402


class ElementState(str, Enum):
    NOT_OBSERVED = "not_observed"                                  # unknown region, or nothing recorded about it
    OBSERVED_NOT_RECONSTRUCTED = "observed_not_reconstructed"      # evidence recorded, no geometry
    RECONSTRUCTED_UNVERIFIED = "reconstructed_unverified"          # has geometry; payload not verified or evidence thin
    RECONSTRUCTED_VALIDATED = "reconstructed_validated"            # payload verified, evidence traced, no confirmed contradiction
    MANUALLY_CORRECTED = "manually_corrected"                      # a recorded user correction/decision names it
    BLOCKED = "blocked"                                            # a confirmed contradiction or an unusable payload
    NOT_APPLICABLE = "not_applicable"                              # evidence infrastructure (cameras)


def element_states(world, store=None) -> dict:
    from world_ir.consistency import consistency_findings
    from world_ir.geometry_quality import assess_world_geometry
    from world_ir.provenance_graph import build_provenance_graph

    graph = build_provenance_graph(world)
    bad_geoms = set()
    verified = set()
    if store is not None:
        for q in assess_world_geometry(world, store):
            if q.status == "no_payload":
                continue  # bounds-only geometry: unverifiable, not broken
            ok = q.status in ("ok", "unsupported_payload") and not (q.declared_count_mismatch or q.bounds_mismatch or q.non_finite_vertices)
            (verified if ok else bad_geoms).add(q.geometry_id)
    confirmed = {e for f in consistency_findings(world, store) if f.status == "confirmed" for e in f.entities}
    out = {}
    for eid in sorted(world.entities):
        e = world.entities[eid]
        geoms = [g for g in e.geometry_ids if g in world.geometries]
        has_evidence = bool(graph.evidence_for(eid)) or bool(e.observations)
        if e.type is EntityType.SENSOR:
            out[eid] = ElementState.NOT_APPLICABLE
        elif is_unknown_region(e):
            out[eid] = ElementState.NOT_OBSERVED
        elif eid in confirmed or any(g in bad_geoms for g in geoms):
            out[eid] = ElementState.BLOCKED
        elif graph.corrections_for(eid):
            out[eid] = ElementState.MANUALLY_CORRECTED
        elif not geoms:
            out[eid] = ElementState.OBSERVED_NOT_RECONSTRUCTED if has_evidence else ElementState.NOT_OBSERVED
        elif store is not None and all(g in verified for g in geoms) and has_evidence:
            out[eid] = ElementState.RECONSTRUCTED_VALIDATED
        else:
            out[eid] = ElementState.RECONSTRUCTED_UNVERIFIED
    return out


def building_coverage(world, store=None) -> dict:
    """Coverage over what the world RECORDS. These are counts and fractions of recorded items; none is an estimate of
    how much of the physical building has been captured (that needs a ground-truth extent this world does not have)."""
    from world_ir.geometry_quality import assess_world_geometry
    from world_ir.provenance_graph import build_provenance_graph

    graph = build_provenance_graph(world)
    states = element_states(world, store)
    hist: dict = {}
    for s in states.values():
        hist[s.value] = hist.get(s.value, 0) + 1
    cams = [e for e in world.entities.values() if e.type is EntityType.SENSOR]
    evidence = sorted(n.split(":", 1)[1] for n, k in graph.nodes.items() if k == "evidence")
    registered = {e for c in cams for e in graph.evidence_for(c.id)}
    geoms = list(world.geometries.values())
    cloud = [g for g in geoms if g.type.value == "pointcloud"]
    meshes = [g for g in geoms if g.type.value == "mesh"]
    quality = assess_world_geometry(world, store) if store is not None else []
    closure = [q.surface_closure for q in quality if q.surface_closure is not None]
    structural = [e for e in world.entities.values() if e.type is not EntityType.SENSOR and not is_unknown_region(e)]
    labelled = [e for e in structural if any("unknown" not in l.lower() for l in e.semantic_labels)]
    by_group = lambda types: {  # noqa: E731
        "count": sum(1 for e in world.entities.values() if e.type in types),
        "states": {k: sum(1 for e in world.entities.values() if e.type in types and states[e.id].value == k)
                   for k in sorted({s.value for s in states.values()}) if any(e.type in types and states[e.id].value == k for e in world.entities.values())}}
    return {
        "methodology": ("counts and fractions over items recorded in this world; NOT a fraction of the physical building, "
                        "which has no recorded ground-truth extent"),
        "element_states": dict(sorted(hist.items())),
        "evidence": {"items_referenced": len(evidence), "cameras_with_pose": len(cams), "evidence_with_a_camera": len(registered & set(evidence)),
                     "evidence_without_a_camera": sorted(set(evidence) - registered)},
        "point_cloud": {"geometries": len(cloud), "points": sum(g.vertex_count or 0 for g in cloud),
                        "frames": sorted({g.frame or "unrecorded" for g in cloud}), "metric_status": sorted({g.metric_status or "unrecorded" for g in cloud})},
        "surface_mesh": {"geometries": len(meshes), "triangles": sum(g.triangle_count or 0 for g in meshes),
                         "mean_surface_closure": (sum(closure) / len(closure)) if closure else None,
                         "note": "None = no mesh payload was measured"},
        "rooms": by_group({EntityType.ROOM, EntityType.CORRIDOR}),
        "storeys": by_group({EntityType.STOREY, EntityType.LEVEL}),
        "openings": by_group({EntityType.DOOR, EntityType.WINDOW, EntityType.OPENING}),
        "semantic": {"structural_entities": len(structural), "with_a_label": len(labelled)},
        "provenance": {"entities_without_recorded_source": sorted(n.split(":", 1)[1] for n, _ in graph.incomplete if n.startswith("entity:"))},
        "validation": {"store_supplied": store is not None, "geometries": len(geoms),
                       "payloads_verified": sum(1 for q in quality if q.status in ("ok", "unsupported_payload"))},
        "unknown_regions": {e.id: (e.custom_properties or {}).get("reason") for e in world.entities.values() if is_unknown_region(e)},
    }
