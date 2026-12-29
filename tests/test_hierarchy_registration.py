"""Unit tests for world_ir.hierarchy_registration.

Covers: chain links → hierarchy entities, uncertainty propagated per level,
scale drift flagged, local frames preserved (never mislabelled as metric).
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.multiengine.alignment import Frame, FrameGraph, Sim3
from reconstruction.multiscale.frame_chain import FrameChain
from world_ir.hierarchy_registration import (
    DEFAULT_DRIFT_TOLERANCE,
    HierarchyRegistration,
    HIERARCHY_LEVELS,
    HierarchyLink,
    register_frame_chain,
)
from world_ir.world_v1 import WorldIR
from world_ir.schema_v1 import Entity, EntityType, RelationshipKind


def _make_world() -> WorldIR:
    w = WorldIR(id="world-test", name="test world")
    levels = ["object", "room", "building", "property", "block"]
    for i, level in enumerate(levels):
        eid = f"ent-{level}"
        w.entities[eid] = Entity(
            id=eid,
            type=getattr(EntityType, level.upper(), EntityType.BUILDING),
            name=level,
        )
    return w


def _make_chain() -> tuple[FrameGraph, FrameChain, dict[str, str], dict[str, str]]:
    graph = FrameGraph()
    chain = FrameChain(graph)

    # identity-ish links between adjacent levels
    links = [
        ("f-obj", "f-rm", 1.0, False),
        ("f-rm", "f-bld", 1.0, False),
        ("f-bld", "f-prop", 1.1, True),   # scale drift: |1.1 - 1.0| = 0.1 > 0.05
        ("f-prop", "f-blk", 0.99, True),   # within tolerance
    ]
    frame_to_entity = {
        "f-obj": "ent-object",
        "f-rm": "ent-room",
        "f-bld": "ent-building",
        "f-prop": "ent-property",
        "f-blk": "ent-block",
    }
    frame_to_level = {
        "f-obj": "object",
        "f-rm": "room",
        "f-bld": "building",
        "f-prop": "property",
        "f-blk": "block",
    }

    # Register frames in the graph first (FrameChain.add_link requires them).
    for child, parent, _, _ in links:
        graph.add_frame(Frame(frame_id=child, scale_state="relative"))
        graph.add_frame(Frame(frame_id=parent, scale_state="relative"))

    for child, parent, scale, anchored in links:
        R = np.eye(3)
        t = np.zeros(3)
        chain.add_link(
            child_frame=child,
            parent_frame=parent,
            transform=Sim3(scale=scale, rotation=R, translation=t),
            source=f"reg {child}->{parent}",
            scale_anchored=anchored,
            child_level=frame_to_level[child],
            parent_level=frame_to_level[parent],
        )

    return graph, chain, frame_to_entity, frame_to_level


def test_hierarchy_levels_defined():
    assert HIERARCHY_LEVELS[0] == "object"
    assert HIERARCHY_LEVELS[1] == "room"
    assert HIERARCHY_LEVELS[2] == "building"
    assert "continent" in HIERARCHY_LEVELS


def test_chain_links_become_parent_child_relationships():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    assert isinstance(reg, HierarchyRegistration)
    assert reg.world_id == "world-test"
    assert reg.leaf_frame == "f-obj"
    assert reg.root_frame == "f-blk"
    assert len(reg.links) == 4

    # Each link maps to a PART_OF relationship on the child entity.
    child = w.entities["ent-object"]
    rels = [r for r in child.relationships if r.kind == RelationshipKind.PART_OF]
    assert any(r.target_id == "ent-room" for r in rels)

    room = w.entities["ent-room"]
    rels = [r for r in room.relationships if r.kind == RelationshipKind.PART_OF]
    assert any(r.target_id == "ent-building" for r in rels)


def test_link_levels_match_frame_to_level():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    levels_by_link = {(l.child_level, l.parent_level) for l in reg.links}
    assert ("object", "room") in levels_by_link
    assert ("room", "building") in levels_by_link
    assert ("building", "property") in levels_by_link
    assert ("property", "block") in levels_by_link


def test_uncertainty_propagated_per_level():
    w = _make_world()
    graph = FrameGraph()
    chain = FrameChain(graph)
    f2e = {"f-obj": "ent-object", "f-rm": "ent-room", "f-bld": "ent-building"}
    f2l = {"f-obj": "object", "f-rm": "room", "f-bld": "building"}

    for child, parent in [("f-obj", "f-rm"), ("f-rm", "f-bld")]:
        graph.add_frame(Frame(frame_id=child, scale_state="relative"))
        graph.add_frame(Frame(frame_id=parent, scale_state="relative"))

    chain.add_link(
        child_frame="f-obj",
        parent_frame="f-rm",
        transform=Sim3(scale=1.0, rotation=np.eye(3), translation=np.zeros(3)),
        source="reg f-obj->f-rm",
        scale_anchored=False,
        scale_uncertainty=0.02,
        rot_uncertainty_deg=1.0,
        trans_uncertainty=0.05,
        child_level="object",
        parent_level="room",
    )
    chain.add_link(
        child_frame="f-rm",
        parent_frame="f-bld",
        transform=Sim3(scale=1.0, rotation=np.eye(3), translation=np.zeros(3)),
        source="reg f-rm->f-bld",
        scale_anchored=False,
        child_level="room",
        parent_level="building",
    )
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    obj_link = next(l for l in reg.links if l.child_level == "object")
    assert obj_link.scale_uncertainty == 0.02
    assert obj_link.rot_uncertainty_deg == 1.0
    assert obj_link.trans_uncertainty == 0.05


def test_scale_drift_flagged_on_anchored_link():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    drift_links = [l for l in reg.links if l.drift_detected]
    assert len(drift_links) >= 1
    # The f-bld->f-prop link has scale 1.02 > tolerance 0.05 deviation from 1.0
    prop_link = next(l for l in reg.links if l.parent_level == "property")
    assert prop_link.scale_anchored is True
    assert prop_link.drift_detected is True
    assert prop_link.drift_detail is not None
    assert "scale" in prop_link.drift_detail


def test_scale_within_tolerance_not_flagged_at_its_own_link():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    blk_link = next(l for l in reg.links if l.parent_level == "block")
    assert blk_link.scale_anchored is True
    # scale 0.99 on its own is within tolerance; drift_detected is True here
    # only because an earlier link (f-bld->f-prop, scale 1.1) already flagged
    # cumulative drift. The detail names the originating link.
    assert blk_link.drift_detected is True
    assert "f-bld -> f-prop" in blk_link.drift_detail


def test_all_sfm_gauge_chain_reports_sfm_gauge_units():
    w = _make_world()
    graph = FrameGraph()
    chain = FrameChain(graph)
    f2e = {"f-obj": "ent-object", "f-rm": "ent-room"}
    f2l = {"f-obj": "object", "f-rm": "room"}

    graph.add_frame(Frame(frame_id="f-obj", scale_state="relative"))
    graph.add_frame(Frame(frame_id="f-rm", scale_state="relative"))

    chain.add_link(
        child_frame="f-obj",
        parent_frame="f-rm",
        transform=Sim3(scale=2.5, rotation=np.eye(3), translation=np.zeros(3)),
        source="sfm reg",
        scale_anchored=False,  # NOT anchored -> SfM gauge
    )
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    assert reg.all_sfm_gauge is True
    assert reg.to_dict()["units"] == "sfm_gauge"
    # No drift claimed on a non-anchored link.
    assert reg.links[0].drift_detected is False


def test_registration_is_json_serialisable():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    d = reg.to_dict()
    import json
    json.dumps(d)  # must not raise

    assert d["world_id"] == "world-test"
    assert d["leaf_frame"] == "f-obj"
    assert d["drift_detected"] is True
    assert d["all_sfm_gauge"] is False
    assert len(d["links"]) == 4
    assert len(d["level_reports"]) == 5  # leaf + 4 parent levels


def test_registration_stored_on_world_metadata():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)

    from world_ir.hierarchy_registration import METADATA_KEY, load_registration
    assert METADATA_KEY in w.metadata
    loaded = load_registration(w)
    assert loaded is not None
    assert loaded.world_id == "world-test"
    assert len(loaded.links) == 4


def test_duplicate_registration_overwrites():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    reg1 = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)
    reg2 = register_frame_chain(w, chain, "f-obj", frame_to_entity=f2e, frame_to_level=f2l)
    assert reg1 is not reg2  # new object
    assert reg2.world_id == "world-test"


def test_hierarchy_link_to_dict_roundtrip():
    link = HierarchyLink(
        child_entity_id="ent-object",
        parent_entity_id="ent-room",
        child_level="object",
        parent_level="room",
        scale=1.0,
        rotation_deg=0.0,
        translation=(0.0, 0.0, 0.0),
        scale_uncertainty=None,
        rot_uncertainty_deg=None,
        trans_uncertainty=None,
        scale_anchored=False,
        drift_detected=False,
        drift_detail=None,
        source="test",
    )
    d = link.to_dict()
    link2 = HierarchyLink.from_dict(d)
    assert link2 == link


def test_no_entities_for_frames_skips_links():
    w = _make_world()
    graph, chain, f2e, f2l = _make_chain()
    # Provide a frame map missing the parent entity.
    partial = {k: v for k, v in f2e.items() if k != "f-blk"}
    reg = register_frame_chain(w, chain, "f-obj", frame_to_entity=partial, frame_to_level=f2l)
    # The link f-prop->f-blk cannot be formed (no entity for f-blk).
    assert not any(l.child_entity_id == "ent-property" and l.parent_entity_id == "ent-block" for l in reg.links)
    # Other links still formed.
    assert len(reg.links) == 3
