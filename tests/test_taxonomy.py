"""B03: taxonomy thin shim delegates to the canonical ontology."""

import pytest

import perception.entities.taxonomy as tax
from perception.ontology import FALLBACK_PATH


def test_all_classes_resolve():
    classes = tax.all_classes()
    assert len(classes) >= 117
    for c in classes:
        ec = tax.get(c.id)
        assert ec.id == c.id


def test_get_raises_for_unknown_class():
    with pytest.raises(KeyError):
        tax.get("does/not/exist")


def test_children_and_ancestors():
    anc = tax.ancestors("electrical.switchboard.module.socket")
    assert "electrical.switchboard.module" in anc or "electrical.switchboard" in anc
    kids = tax.children("electrical.switchboard.module")
    assert any(k.id == "electrical.switchboard.module.socket" for k in kids)


def test_class_for_label_matches_prompt():
    ec = tax.class_for_label("ceiling fan")
    assert ec is not None
    assert ec.id != FALLBACK_PATH


def test_size_plausible():
    assert tax.size_plausible("building", 10.0)
    assert not tax.size_plausible("building", 0.001)
    assert not tax.size_plausible("building", 1000.0)


def test_support_level_default_registered():
    assert tax.support_level("furniture/seating/chair") == "registered"


def test_small_classes_are_subset():
    small = tax.small_classes()
    assert all(c.small for c in small)
    assert all(c in tax.all_classes() for c in small)
