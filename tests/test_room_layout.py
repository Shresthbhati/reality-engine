"""Unit tests for ``engine.multiengine.room_layout``: room layout detection,
topology validation, and WorldIR export.

CPU-only: no neural inference, no model downloads, no GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.math import Vec3
from engine.multiengine.room_layout import (
    RoomLayout,
    detect_room_layout,
    export_room_layout_to_worldir,
    validate_room_topology,
)
from world_ir.schema_v1 import (
    EntityType,
    Geometry,
    GeometryType,
    Provenance,
)
from world_ir.world_v1 import WorldIR


def _box(bmin, bmax, gid) -> Geometry:
    return Geometry(
        id=gid,
        type=GeometryType.BOX,
        bounds_min=Vec3(*bmin),
        bounds_max=Vec3(*bmax),
    )


def _room_geometries():
    """A 4 x 3 x 2.5 m room: floor, ceiling, four walls."""
    return [
        _box((0.0, 0.0, 0.0), (4.0, 0.01, 3.0), "floor"),
        _box((0.0, 2.49, 0.0), (4.0, 2.5, 3.0), "ceiling"),
        _box((0.0, 0.0, 0.0), (4.0, 2.5, 0.01), "wall_front"),
        _box((0.0, 0.0, 2.99), (4.0, 2.5, 3.0), "wall_back"),
        _box((0.0, 0.0, 0.0), (0.01, 2.5, 3.0), "wall_left"),
        _box((3.99, 0.0, 0.0), (4.0, 2.5, 3.0), "wall_right"),
    ]


def test_room_layout_detects_floor_ceiling_walls():
    layout = detect_room_layout(WorldIR(), _room_geometries())
    assert len(layout.floor_planes) == 1
    assert len(layout.ceiling_planes) == 1
    assert len(layout.wall_planes) == 4
    assert layout.floor_planes[0].plane_type == "floor"
    assert layout.ceiling_planes[0].plane_type == "ceiling"
    for w in layout.wall_planes:
        assert w.plane_type == "wall"
    assert layout.provenance is Provenance.ESTIMATED
    # All planes carry ESTIMATED provenance.
    for p in (*layout.floor_planes, *layout.ceiling_planes, *layout.wall_planes):
        assert p.provenance is Provenance.ESTIMATED


def test_room_layout_no_planes_returns_empty_with_none_confidence():
    layout = detect_room_layout(WorldIR(), [])
    assert isinstance(layout, RoomLayout)
    assert layout.floor_planes == []
    assert layout.ceiling_planes == []
    assert layout.wall_planes == []
    assert layout.door_openings == []
    assert layout.window_openings == []
    assert layout.confidence is None
    assert layout.provenance is Provenance.ESTIMATED


def test_topology_validation_valid_layout():
    layout = detect_room_layout(WorldIR(), _room_geometries())
    valid, issues, score = validate_room_topology(layout)
    assert valid is True
    assert issues == []
    assert score == 1.0


def test_topology_validation_missing_floor_is_invalid():
    no_floor = detect_room_layout(
        WorldIR(),
        [_box((0.0, 2.49, 0.0), (4.0, 2.5, 3.0), "ceiling")]
        + _room_geometries()[2:],
    )
    assert len(no_floor.floor_planes) == 0
    valid, issues, score = validate_room_topology(no_floor)
    assert valid is False
    assert any("floor" in issue for issue in issues)
    assert 0.0 <= score <= 1.0


def test_export_room_layout_to_worldir_creates_entities():
    layout = detect_room_layout(WorldIR(), _room_geometries())
    world = export_room_layout_to_worldir(layout, WorldIR())

    # A room entity plus one entity per detected plane.
    expected_types = {
        EntityType.ROOM: 1,
        EntityType.FLOOR: 1,
        EntityType.CEILING: 1,
        EntityType.WALL: 4,
    }
    actual: dict[EntityType, int] = {}
    for e in world.entities.values():
        actual[e.type] = actual.get(e.type, 0) + 1
    assert actual == expected_types

    # Every exported plane entity references a GeometryType.PLANE geometry with ESTIMATED provenance.
    for entity in world.entities.values():
        assert entity.provenance is Provenance.ESTIMATED
        for gid in entity.geometry_ids:
            geom = world.geometries[gid]
            assert geom.type is GeometryType.PLANE
            assert geom.provenance is Provenance.ESTIMATED

    # The room entity contains the surfaces.
    room = world.entities["room-000"]
    assert room.type is EntityType.ROOM


def test_export_includes_door_and_window_entities():
    door = _box((1.5, 0.0, 0.0), (2.4, 2.1, 0.01), "door")  # tall, at floor level -> door
    window = _box((1.0, 1.0, 0.0), (3.0, 1.5, 0.01), "window")  # wide, above floor -> window
    layout = detect_room_layout(WorldIR(), _room_geometries() + [door, window])
    world = export_room_layout_to_worldir(layout, WorldIR())

    types = {e.id: e.type for e in world.entities.values()}
    assert any(t is EntityType.DOOR for t in types.values())
    assert any(t is EntityType.WINDOW for t in types.values())
    for eid, etype in types.items():
        if etype in (EntityType.DOOR, EntityType.WINDOW):
            geom = world.geometries[world.entities[eid].geometry_ids[0]]
            assert geom.type is GeometryType.PLANE


def test_malformed_input_raises_value_error():
    with pytest.raises(ValueError):
        detect_room_layout(None, [])
    with pytest.raises(ValueError):
        detect_room_layout(WorldIR(), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_room_topology(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        export_room_layout_to_worldir(detect_room_layout(WorldIR(), _room_geometries()), None)  # type: ignore[arg-type]
