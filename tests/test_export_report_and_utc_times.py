"""The glTF report counts what the file holds, and the API never returns a timestamp without its zone."""

from __future__ import annotations

from datetime import timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from apps.api.models import Base, Job
from exporters.gltf.exporter import export_to_gltf_with_report
from world_ir import WorldIR
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3


def test_entity_placed_from_its_bounds_is_reported_as_exported() -> None:
    world = WorldIR(id="w")
    world.geometries["g"] = Geometry(id="g", type=GeometryType.PLANE, bounds_min=Vector3(x=0, y=0, z=0),
                                     bounds_max=Vector3(x=2, y=1, z=0))
    world.entities["e"] = Entity(id="e", type=EntityType.STRUCTURE, geometry_ids=["g"])
    gltf, report = export_to_gltf_with_report(world)
    assert len(gltf["nodes"]) == 1
    assert report.entities_exported == ("e",)
    assert report.entities_skipped == ()


def test_timestamps_read_back_from_sqlite_are_utc() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=[Job.__table__])
    with Session(engine) as session:
        session.add(Job(id="j", type="x", entity_type="session", entity_id="s"))
        session.commit()
    with Session(engine) as session:
        assert session.get(Job, "j").created_at.tzinfo == timezone.utc
