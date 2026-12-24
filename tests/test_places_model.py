"""PL01: the administrative place model (docs/BUILD_SPEC.md section 16)."""

import pytest
from shapely.geometry import box

from world_ir.places import Place, level_name, relations_from_geometry


def _place(source_own_id: str, level: int, name: str = "Test") -> Place:
    return Place(
        id=f"src:{source_own_id}",
        name=name,
        system="administrative",
        level=level,
        country="IND",
        source_id="src",
    )


def _relations(child_shape, *parent_shapes):
    child = (_place("child", 2), child_shape)
    parents = [(_place(f"p{i}", 1), shape) for i, shape in enumerate(parent_shapes)]
    return relations_from_geometry([child], parents)


def test_level_name_comes_from_the_country_file():
    assert level_name("IND", 2) == "District"
    assert level_name("IND", 5) is None
    assert level_name("XXX", 2) is None


def test_square_fully_inside_is_within():
    (rel,) = _relations(box(77.0, 28.0, 78.0, 29.0), box(76.0, 27.0, 79.0, 30.0))
    assert (rel.child_id, rel.parent_id, rel.kind) == ("src:child", "src:p0", "within")
    assert rel.overlap_fraction == pytest.approx(1.0, abs=0.01)
    assert rel.source_id == "src"


def test_sixty_forty_split_gives_two_overlaps():
    rels = _relations(
        box(77.0, 28.0, 78.0, 29.0),
        box(76.0, 27.0, 77.6, 30.0),
        box(77.6, 27.0, 79.0, 30.0),
    )
    assert [(r.parent_id, r.kind) for r in rels] == [("src:p0", "overlaps"), ("src:p1", "overlaps")]
    assert [r.overlap_fraction for r in rels] == [
        pytest.approx(0.6, abs=0.01),
        pytest.approx(0.4, abs=0.01),
    ]


def test_fraction_is_a_share_of_area_not_of_degrees():
    # On a sphere the area between the equator and latitude phi grows with sin(phi),
    # so 0..30 holds sin(30) / sin(60) = 0.577 of 0..60, not the 0.5 that degrees give.
    (rel,) = _relations(box(77.0, 0.0, 78.0, 60.0), box(76.0, 0.0, 79.0, 30.0))
    assert rel.overlap_fraction == pytest.approx(0.577, abs=0.01)


def test_touching_edges_give_nothing():
    assert _relations(box(77.0, 28.0, 78.0, 29.0), box(78.0, 28.0, 79.0, 29.0)) == []


def test_same_name_keeps_different_ids():
    shape = box(77.0, 28.0, 78.0, 29.0)
    children = [(_place("a", 2, "Aurangabad"), shape), (_place("b", 2, "Aurangabad"), shape)]
    rels = relations_from_geometry(children, [(_place("state", 1), box(76.0, 27.0, 79.0, 30.0))])
    assert [r.child_id for r in rels] == ["src:a", "src:b"]


def test_invalid_shape_is_refused_not_measured():
    from shapely.geometry import Polygon

    bowtie = Polygon([(77, 28), (78, 29), (78, 28), (77, 29)])
    with pytest.raises(ValueError, match="src:child"):
        _relations(bowtie, box(76.0, 27.0, 79.0, 30.0))
