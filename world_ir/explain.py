"""Machine-readable explanations: what the world knows, does not know, has only partly, contradicts, or cannot support.

Everything is composed from the engines that already measure it (quality, consistency, coverage, provenance,
representations); nothing is re-derived here and nothing is invented. A consumer (the Studio, an export gate, a
report) gets stable reason codes and subjects instead of having to interpret scores.

`explain_world`   -> {"schema": "worldir.explanation/1", known / unknown / incomplete / inconsistent / unsupported}
`explain_entity`  -> one entity's evidence lineage, how it is known, its element state, findings and downstream impact
`export_manifest` -> what an export of this world rests on (hash, evidence, payloads, policy, representation used,
                     entities that could not be exported), so an exported file can be traced back to the world version.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from world_ir.building_stages import ElementState, building_coverage, building_stage_report, element_states
from world_ir.canonical import canonical_hash
from world_ir.consistency import consistency_findings
from world_ir.provenance_graph import build_provenance_graph
from world_ir.quality_summary import quality_summary
from world_ir.representations import OPERATIONS, authoritative_representation
from world_ir.unknown_region import is_unknown_region

SCHEMA = "worldir.explanation/1"


def _item(code: str, subject: str, why: str, **extra) -> dict:
    return {"code": code, "subject": subject, "why": why, **extra}


def explain_world(world, store=None) -> dict:
    states = element_states(world, store)
    q = quality_summary(world, store)
    stages = building_stage_report(world)
    cov = building_coverage(world, store)
    findings = consistency_findings(world, store)
    known: List[dict] = []
    unknown: List[dict] = []
    incomplete: List[dict] = []
    unsupported: List[dict] = []

    for eid, st in states.items():
        kind = q["entities"][eid]["evidence_kind"]
        if st is ElementState.RECONSTRUCTED_VALIDATED:
            known.append(_item("reconstructed_validated", eid, f"payload verified and {q['entities'][eid]['evidence_count']} evidence item(s) traced", evidence_kind=kind))
        elif st is ElementState.NOT_OBSERVED:
            reason = (world.entities[eid].custom_properties or {}).get("reason") if is_unknown_region(world.entities[eid]) else "nothing recorded about it"
            unknown.append(_item("not_observed", eid, reason or "no reason recorded"))
        elif st is ElementState.OBSERVED_NOT_RECONSTRUCTED:
            incomplete.append(_item("observed_not_reconstructed", eid, "evidence is recorded but no geometry was derived"))
        elif st is ElementState.RECONSTRUCTED_UNVERIFIED:
            incomplete.append(_item("reconstructed_unverified", eid, "geometry exists; its payload was not verified or its evidence trace is thin", evidence_kind=kind))
        elif st is ElementState.MANUALLY_CORRECTED:
            known.append(_item("manually_corrected", eid, "a recorded user correction or decision names this entity"))
        elif st is ElementState.BLOCKED:
            incomplete.append(_item("blocked", eid, "a confirmed contradiction or an unusable geometry payload blocks it"))
    for s in stages.stages:
        if s.status == "not_derived":
            unknown.append(_item("stage_not_derived", s.stage, s.note or "no evidence supplied"))
        elif s.status == "derived_unevidenced":
            incomplete.append(_item("stage_unevidenced", s.stage, "derived elements cite no evidence", entities=list(s.unevidenced)))
    for gap, why in build_provenance_graph(world).incomplete:
        incomplete.append(_item("provenance_gap", gap, why))
    for eid, v in q["entities"].items():
        if v["confidence"]["semantics"] == "unmeasured" and not is_unknown_region(world.entities[eid]):
            incomplete.append(_item("confidence_unmeasured", eid, "no confidence was recorded; none is implied"))
    inconsistent = [_item(f.code, ", ".join(f.entities), f.conflict, status=f.status, resolution=f.resolution, artifacts=list(f.artifacts)) for f in findings]
    # unsupported: operations an entity's representations cannot serve (reported per entity that has geometry)
    for eid, e in sorted(world.entities.items()):
        if not e.geometry_ids:
            continue
        missing = [op for op in ("surface_area", "export_mesh") if authoritative_representation(world, eid, op) is None]
        if missing:
            unsupported.append(_item("operation_unsupported", eid, "its representations cannot serve: " + ", ".join(missing), operations=missing))
    return {
        "schema": SCHEMA, "world_id": world.id, "scale": q["scale"],
        "summary": {k: len(v) for k, v in (("known", known), ("unknown", unknown), ("incomplete", incomplete),
                                           ("inconsistent", inconsistent), ("unsupported", unsupported))},
        "known": known, "unknown": unknown, "incomplete": incomplete, "inconsistent": inconsistent, "unsupported": unsupported,
        "methodology": cov["methodology"],
    }


def explain_entity(world, entity_id: str, store=None) -> dict:
    from world_ir.invalidation import plan_changes

    e = world.entities[entity_id]
    g = build_provenance_graph(world)
    q = quality_summary(world, store)["entities"][entity_id]
    plan = plan_changes(world, e.geometry_ids, [entity_id])
    return {
        "entity": entity_id, "type": e.type.value, "state": element_states(world, store)[entity_id].value,
        "evidence_kind": q["evidence_kind"], "confidence": q["confidence"],
        "lineage": {"evidence": g.evidence_for(entity_id), "cameras": g.cameras_for(entity_id), "jobs": g.jobs_for(entity_id),
                    "corrections": g.corrections_for(entity_id), "versions": g.versions_for(entity_id)},
        "findings": [f.to_dict() for f in consistency_findings(world, store) if entity_id in f.entities],
        "if_changed": {"recompute": sorted(plan.recompute - {entity_id}), "aggregates": sorted(plan.aggregates),
                       "relationships_to_recheck": [list(x) for x in plan.recheck_edges]},
        "representations": {op: (getattr(authoritative_representation(world, entity_id, op), "id", None)) for op in sorted(OPERATIONS)},
    }


def export_manifest(world, format: str, store=None, policy: Optional[dict] = None) -> dict:
    """What an export rests on. `policy` is `validation_policy.evaluate(...).to_dict()` when the caller has it."""
    g = build_provenance_graph(world)
    payloads: Dict[str, str] = {gid: geo.data_hash for gid, geo in sorted(world.geometries.items()) if geo.data_hash}
    served, skipped = {}, []
    for eid, e in sorted(world.entities.items()):
        if not e.geometry_ids or is_unknown_region(e):
            continue
        rep = authoritative_representation(world, eid, "export_mesh") if format in ("gltf", "usda", "blender", "obj", "ply") else None
        if format in ("gltf", "usda", "blender", "obj", "ply") and rep is None:
            skipped.append({"entity": eid, "why": "no mesh representation: a box or point cloud is not exported as a mesh"})
        else:
            served[eid] = getattr(rep, "id", None)
    return {
        "schema": "worldir.export_manifest/1", "format": format, "world_id": world.id, "world_version": world.version,
        "canonical_hash": canonical_hash(world), "scale": (world.metadata.get("scale") or {}).get("state", "unknown"),
        "evidence_items": sorted(n.split(":", 1)[1] for n, k in g.nodes.items() if k == "evidence"),
        "geometry_payload_hashes": payloads, "representation_used": served, "not_exported": skipped,
        "unknown_regions": sorted(e.id for e in world.entities.values() if is_unknown_region(e)),
        "policy": policy,
    }
