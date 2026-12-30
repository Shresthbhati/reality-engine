"""Temporal diff must never convert unmeasured confidence (None/0.0) into 1.0."""

from __future__ import annotations

from world_ir.schema_v1 import Entity, EntityType
from world_ir.temporal import TemporalEpoch, diff_temporal_epochs
from world_ir.world_v1 import WorldIR


def _world(wid: str, entities: list[Entity]) -> WorldIR:
    w = WorldIR(id=wid)
    for e in entities:
        w.entities[e.id] = e
    return w


def test_temporal_diff_preserves_unmeasured_confidence_and_serializes():
    # Three static anchors allow alignment; the moving entity has NO confidence.
    anchors = [
        Entity(id=f"a{i}", name=f"A{i}", type=EntityType.STRUCTURE,
               transform={"position": {"x": float(i * 3), "y": 0.0, "z": 0.0}})
        for i in range(3)
    ]
    e_a = Entity(id="chair", name="Chair", type=EntityType.FURNITURE, confidence=None,
                 transform={"position": {"x": 1.0, "y": 1.0, "z": 0.0}})
    e_b = Entity(id="chair", name="Chair", type=EntityType.FURNITURE, confidence=0.0,
                 transform={"position": {"x": 1.5, "y": 1.0, "z": 0.0}})
    report = diff_temporal_epochs(
        TemporalEpoch("e1", "2025-01-01T00:00:00Z", _world("wa", anchors + [e_a])),
        TemporalEpoch("e2", "2025-02-01T00:00:00Z", _world("wb", anchors + [e_b])),
    )
    moved = [c for c in report.changes if c.entity_id == "chair" and c.change_kind.value == "moved"]
    assert len(moved) == 1
    assert moved[0].confidence in (None, 0.0)  # never fabricated 1.0
    assert report.to_dict()["changes"]  # serialization must not crash on unmeasured confidence
