"""The lineage reader fits REAL WorldStore versions: 4 saved versions, real WorldIR entities, real records."""

from __future__ import annotations

from provenance import Provenance
from world_ir import Entity, EntityType
from world_ir.world_v1 import WorldIR
from worldgraph.contracts import CandidateSource
from worldgraph.provenance import (
    AdoptionProvenance,
    EntityVersion,
    Match,
    evidence_for,
    stamp_entity,
    trace_entity,
)
from worldstore.store import WorldStore

WID = "wld_prov01"
INDEX = {"S1": ["photo-1"], "S2": ["photo-2"]}


class StoreReader:
    """The VersionReader Protocol over a real WorldStore: one row per stored version."""

    def __init__(self, store: WorldStore):
        self.store = store

    def entity_versions(self, entity_id: str):
        for v in self.store.list_versions():
            if v.world_id != WID:
                continue
            e = self.store.load_version(v.version_id).entities.get(entity_id)
            yield EntityVersion(v.version_id, (v.parent,) if v.parent else (), e.to_dict() if e else None,
                                tuple(v.source_session_ids))


def _wall(name="wall") -> Entity:
    return Entity(id="wall-1", type=EntityType.WALL, name=name, provenance=Provenance.RECONSTRUCTED, confidence=0.8)


def test_real_worldstore_history_traces_reconstruction_generated_adoption_and_the_g4_loss(tmp_path):
    store = WorldStore(tmp_path / "ws")
    w = WorldIR(id=WID)
    w.entities["wall-1"] = _wall()
    store.save_version(w, parent=None, version_id="v-1", source_session_ids=["S1"])        # reconstruction

    w = WorldIR.from_dict(store.load_version("v-1").to_dict())
    w.entities["A-floor"] = Entity(id="A-floor", type=EntityType.STRUCTURE, name="floor", provenance=Provenance.GENERATED)
    store.save_version(w, parent="v-1", version_id="v-2", source_session_ids=[])             # generated commit, G4 shape

    record = AdoptionProvenance(
        entity_id="door-1", adoption_id="adp-1", source_session_id="S2",
        candidate_source=CandidateSource.SESSION_RECONSTRUCTION, candidate_version_id="v-cand",
        base_parent_version_id="v-2", new_version_id="v-3", op="add", registration_basis="none",
        match=Match("door-1", None, "none"), reason="no registration was run")
    door = Entity(id="door-1", type=EntityType.DOOR, name="door", provenance=Provenance.RECONSTRUCTED, confidence=0.7)
    door.custom_properties = stamp_entity({"id": "door-1"}, record)["custom_properties"]
    w = WorldIR.from_dict(store.load_version("v-2").to_dict())
    w.entities["door-1"] = door
    store.save_version(w, parent="v-2", version_id="v-3", source_session_ids=["S2"])         # adoption

    w = WorldIR.from_dict(store.load_version("v-3").to_dict())
    w.entities["wall-1"].name = "wall (corrected)"
    store.save_version(w, parent="v-3", version_id="v-4", source_session_ids=["S2"])         # correction

    reader = StoreReader(store)

    wall = trace_entity("wall-1", reader, correction_version_ids={"v-4"})
    assert [(s.version_id, s.change, s.label) for s in wall.steps] == [
        ("v-1", "introduced", "reconstruction"), ("v-4", "changed", "correction")]
    assert [(g.kind, g.version_id) for g in wall.gaps] == [("sessions_dropped", "v-2")]      # the real G4 shape is detected

    floor = trace_entity("A-floor", reader)
    assert [(s.version_id, s.label) for s in floor.steps] == [("v-2", "generated")] and floor.gaps == ()
    assert evidence_for(floor, INDEX).trace_level == "none"

    adopted = trace_entity("door-1", reader)
    assert [(s.version_id, s.label) for s in adopted.steps] == [("v-3", "adoption")]
    assert adopted.adoption_records == (record,) and adopted.gaps == ()
    tr = evidence_for(adopted, INDEX)
    assert (tr.trace_level, tr.evidence_ids) == ("session", ("photo-2",))
