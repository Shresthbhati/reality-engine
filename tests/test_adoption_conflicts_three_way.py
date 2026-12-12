"""Field-level three-way matrix: every field type x {unchanged, ours, theirs, both-same, both-different} x {ancestor, none}."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from adoption.conflicts.three_way import (
    MISSING,
    classify,
    entities_equal,
    three_way_entity,
    values_equal,
)


@dataclass
class E:
    id: str = "e"
    type: str = "wall"
    name: str = "n"
    transform: dict | None = field(default_factory=lambda: {"position": [0.0, 0.0, 0.0]})
    custom_properties: dict = field(default_factory=dict)
    confidence: float | None = 0.9
    provenance: str = "RECONSTRUCTED"


def make(fld: str, value: Any) -> E:
    e = E()
    if fld.startswith("custom_properties."):
        e.custom_properties = {fld.split(".", 1)[1]: value}
    else:
        setattr(e, fld, value)
    return e


VALUES = {
    "type": ("wall", "door", "window"),
    "name": ("a", "b", "c"),
    "transform": ({"position": [0.0, 0.0, 0.0]}, {"position": [1.0, 0.0, 0.0]}, {"position": [0.0, 2.0, 0.0]}),
    "custom_properties.k": (1, 2, 3),
    "confidence": (0.9, 0.5, 0.1),
    "provenance": ("RECONSTRUCTED", "SENSOR", "INFERRED"),
}
# (case, ancestor idx, ours idx, theirs idx)
SCENARIOS = {
    "unchanged": (0, 0, 0),
    "ours": (0, 1, 0),
    "theirs": (0, 0, 1),
    "same": (0, 1, 1),
    "conflict": (0, 1, 2),
}
CASES = [(f, s, anc) for f in VALUES for s in SCENARIOS for anc in (True, False)]


@pytest.mark.parametrize("fld,scenario,with_ancestor", CASES)
def test_field_matrix(fld, scenario, with_ancestor):
    vals = VALUES[fld]
    a, o, t = (vals[i] for i in SCENARIOS[scenario])
    r = three_way_entity(make(fld, a) if with_ancestor else None, make(fld, o), make(fld, t))
    if with_ancestor:
        expected = scenario
    else:  # no ancestor: equal -> nothing to do, any difference -> conflict (we cannot tell who changed it)
        expected = "unchanged" if o == t else "conflict"
    assert classify(fld, a, o, t, with_ancestor) == expected
    if expected == "theirs":
        assert r.take == (fld,) and not r.conflicts
    elif expected == "conflict":
        assert [c.field for c in r.conflicts] == [fld] and not r.take
    else:
        assert not r.take and not r.conflicts


def test_conflict_carries_all_three_values():
    r = three_way_entity(make("name", "a"), make("name", "b"), make("name", "c"))
    c = r.conflicts[0]
    assert (c.field, c.ancestor, c.ours, c.theirs) == ("name", "a", "b", "c")


@pytest.mark.parametrize(
    "a,b,equal",
    [
        ({"position": [0, 0, 0]}, {"position": [0.019, 0, 0]}, True),
        ({"position": [0, 0, 0]}, {"position": [0.021, 0, 0]}, False),
        ({"position": {"x": 0, "y": 0, "z": 0}}, {"position": [0.0, 0.0, 0.01]}, True),  # dict and list forms are normalised
        ({"position": {"x": 0, "y": 0, "z": 0}}, {"position": {"x": 0.0, "y": 0.0, "z": 0.01}}, True),
        ({"rotation": [0, 0, 0]}, {"rotation": [0.0009, 0, 0]}, True),
        ({"rotation": [0, 0, 0]}, {"rotation": [0.0011, 0, 0]}, False),
        ({"quaternion": [0, 0, 0, 1]}, {"quaternion": [0, 0, 0.0005, 1]}, True),
        ({"scale": [1, 1, 1]}, {"scale": [1, 1, 1.0001]}, False),
        (None, None, True),
        (None, {"position": [0, 0, 0]}, False),
    ],
)
def test_transform_tolerances(a, b, equal):
    assert values_equal("transform", a, b) is equal


def test_position_custom_key_uses_tolerance_and_confidence_none():
    assert values_equal("custom_properties.position_m", [0, 0, 0], [0.01, 0, 0])
    assert not values_equal("custom_properties.position_m", [0, 0, 0], [0.5, 0, 0])
    assert values_equal("confidence", None, None) and not values_equal("confidence", None, 0.5)


def test_custom_property_keys_merge_independently():
    anc = E(custom_properties={"a": 1, "b": 1})
    ours = E(custom_properties={"a": 2, "b": 1})
    theirs = E(custom_properties={"a": 1, "b": 2, "c": 9})
    r = three_way_entity(anc, ours, theirs)
    assert r.take == ("custom_properties.b", "custom_properties.c") and not r.conflicts


def test_key_deleted_by_theirs_is_taken_with_ancestor_but_kept_without():
    anc, ours, theirs = E(custom_properties={"k": 1}), E(custom_properties={"k": 1}), E(custom_properties={})
    assert three_way_entity(anc, ours, theirs).take == ("custom_properties.k",)
    r = three_way_entity(None, ours, theirs)
    assert [c.field for c in r.conflicts] == ["custom_properties.k"] and r.conflicts[0].theirs is MISSING
    r = three_way_entity(None, ours, theirs, trust_theirs=True)  # a reconstruction not knowing a key is not a deletion
    assert not r.take and not r.conflicts


def test_trust_theirs_takes_differences_but_never_type():
    ours, theirs = E(name="a", type="wall"), E(name="b", type="door")
    r = three_way_entity(None, ours, theirs, trust_theirs=True)
    assert r.take == ("name",) and [c.field for c in r.conflicts] == ["type"]


def test_protect_ours_turns_theirs_only_change_into_conflict():
    anc, ours, theirs = E(name="a"), E(name="a", confidence=0.1), E(name="b")
    assert three_way_entity(anc, ours, theirs).take == ("name",)
    r = three_way_entity(anc, ours, theirs, protect_ours=True)
    assert not r.take and [c.field for c in r.conflicts] == ["name"]


def test_entities_equal_ignores_tolerated_noise():
    assert entities_equal(E(transform={"position": [0, 0, 0]}), E(transform={"position": [0.01, 0, 0]}))
    assert not entities_equal(E(), E(name="x"))
