"""Unit tests for ``engine.multiengine.architecture``: architecture detection,
topology validation, and WorldIR export.

CPU-only: no neural inference, no model downloads, no GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.math import Vec3
from engine.multiengine.architecture import (
    ArchitectureResult,
    detect_architecture,
    export_architecture_to_worldir,
    validate_architecture,
)
from dataclasses import replace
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


def _arch_geometries():
    """A building with a roof, two columns, and one beam."""
    return [
        _box((0.0, 2.9, 0.0), (4.0, 3.0, 3.0), "roof"),   # thin top slab -> roof
        _box((0.5, 0.0, 0.5), (0.7, 2.9, 0.7), "col1"),    # thin tall -> column
        _box((3.3, 0.0, 0.5), (3.5, 2.9, 0.7), "col2"),    # thin tall -> column
        _box((0.0, 2.8, 0.0), (4.0, 2.9, 0.2), "beam1"),   # thin long -> beam
    ]


def test_architecture_detects_roof_columns_beams():
    arch = detect_architecture(WorldIR(), _arch_geometries())
    assert len(arch.roof_planes) >= 1
    assert len(arch.columns) == 2
    assert len(arch.beams) == 1
    assert len(arch.structural_elements) == 3  # 2 columns + 1 beam
    assert arch.provenance is Provenance.ESTIMATED
    for p in (*arch.columns, *arch.beams):
        assert p.provenance is Provenance.ESTIMATED


def test_architecture_no_geometry_returns_empty_with_none_confidence():
    arch = detect_architecture(WorldIR(), [])
    assert isinstance(arch, ArchitectureResult)
    assert arch.roof_planes == []
    assert arch.facade_planes == []
    assert arch.columns == []
    assert arch.beams == []
    assert arch.stairs == []
    assert arch.openings == []
    assert arch.structural_elements == []
    assert arch.confidence is None


def test_topology_validation_valid_architecture():
    arch = detect_architecture(WorldIR(), _arch_geometries())
    valid, issues, score = validate_architecture(arch)
    assert valid is True
    assert issues == []
    assert score == 1.0


def test_topology_validation_column_not_vertical_is_invalid():
    # A column with a horizontal normal fails the verticality check.
    non_vertical_column = detect_architecture(
        WorldIR(),
        _arch_geometries(),
    )
    # Replace the column's normal with a horizontal one to simulate a bad column.
    bad_columns = [
        replace(c, normal=Vec3(1.0, 0.0, 0.0)) for c in non_vertical_column.columns
    ]
    bad_arch = ArchitectureResult(
        roof_planes=non_vertical_column.roof_planes,
        facade_planes=non_vertical_column.facade_planes,
        columns=bad_columns,
        beams=non_vertical_column.beams,
        stairs=non_vertical_column.stairs,
        openings=non_vertical_column.openings,
        structural_elements=non_vertical_column.structural_elements,
        confidence=non_vertical_column.confidence,
    )
    valid, issues, score = validate_architecture(bad_arch)
    assert valid is False
    assert any("not vertical" in issue for issue in issues)
    assert 0.0 <= score <= 1.0


def test_export_architecture_to_worldir_creates_entities():
    arch = detect_architecture(WorldIR(), _arch_geometries())
    world = export_architecture_to_worldir(arch, WorldIR())

    types: dict[EntityType, int] = {}
    for e in world.entities.values():
        types[e.type] = types.get(e.type, 0) + 1

    assert types.get(EntityType.ROOF, 0) >= 1
    assert types.get(EntityType.COLUMN, 0) == 2
    assert types.get(EntityType.BEAM, 0) == 1

    # Every exported entity references a GeometryType.PLANE geometry with ESTIMATED provenance.
    for entity in world.entities.values():
        assert entity.provenance is Provenance.ESTIMATED
        for gid in entity.geometry_ids:
            geom = world.geometries[gid]
            assert geom.type is GeometryType.PLANE
            assert geom.provenance is Provenance.ESTIMATED


def test_malformed_input_raises_value_error():
    with pytest.raises(ValueError):
        detect_architecture(None, [])
    with pytest.raises(ValueError):
        detect_architecture(WorldIR(), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_architecture(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        export_architecture_to_worldir(
            detect_architecture(WorldIR(), _arch_geometries()), None  # type: ignore[arg-type]
        )
