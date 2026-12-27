"""Regression tests for whole-word / token-boundary ontology grounding.

Prevents raw substring false positives such as ``"clock"`` matching ``"lock"``
(which previously resolved through ``extensible_prompter``'s ``door_lock`` and
``ontology.py``'s ``door`` substring hit to ``architecture/door``), while
preserving legitimate multi-word phrases, hyphen/underscore variants, compound
spellings, and simple English plurals.
"""

from __future__ import annotations

import pytest

from perception.detection.extensible_prompter import get_extensible_prompter
from perception.detection.ontology_grounding import ground_label
from perception.ontology import (
    FALLBACK_PATH,
    find_best_phrase_match,
    get_default_ontology,
)


@pytest.mark.parametrize(
    "label",
    [
        "clock",
        "block",
        "padlock",
        "book",
        "bookcase",
        "pancake",
        "car",
        "card",
        "cart",
        "scarf",
        "cat",
        "catalog",
        "caterpillar",
        "clamp",
        "wallet",
        "wallpaper",
        "wall clock",
        "bat",
        "bus",
        "pan",
        "pen",
        "drum",
        "box",
        "art",
    ],
)
def test_substring_false_positives_fall_back_honestly(label: str) -> None:
    g = ground_label(label)
    assert g.resolved is False, f"{label!r} falsely resolved to {g.ontology_path!r} ({g.taxonomy_source})"
    assert g.ontology_path == FALLBACK_PATH
    assert g.taxonomy_source == "fallback"


@pytest.mark.parametrize(
    "label,expected_path",
    [
        ("lock", "opening.door.lock"),
        ("locks", "opening.door.lock"),
        ("door lock", "opening.door.lock"),
        ("door_lock", "opening.door.lock"),
        ("door-lock", "opening.door.lock"),
        ("door handle", "opening.door.handle"),
        ("front door", "architecture/door"),
        ("wooden door", "architecture/door"),
        ("glass window", "architecture/window"),
        ("chair", "furniture/seating/chair"),
        ("chairs", "furniture/seating/chair"),
        ("office chair", "furniture/seating/chair"),
        ("armchair", "furniture/seating/armchair"),
        ("arm chair", "furniture/seating/armchair"),
        ("arm-chair", "furniture/seating/armchair"),
        ("arm_chair", "furniture/seating/armchair"),
        ("couch", "furniture/seating/sofa"),
        ("couches", "furniture/seating/sofa"),
        ("sofa", "furniture/seating/sofa"),
        ("dining table", "furniture/tables/dining_table"),
        ("dining-table", "furniture/tables/dining_table"),
        ("coffee table", "furniture/tables/coffee_table"),
        ("table", "furniture.table"),
        ("tables", "furniture.table"),
        ("bed", "furniture/sleeping/bed"),
        ("sink", "plumbing.sink"),
        ("kitchen sink", "plumbing.sink"),
        ("tv", "electronics/display/tv"),
        ("vase", "decor/object/vase"),
        ("vases", "decor/object/vase"),
        ("bookshelf", "furniture/storage/shelf"),
        ("book shelf", "furniture/storage/shelf"),
        ("bench", "street.bench"),
        ("benches", "street.bench"),
        ("floor lamp", "decor/lighting/lamp"),
        ("desk lamp", "decor/lighting/lamp"),
        ("ceiling fan", "electrical.fan"),
        ("light switch", "fixtures/electrical/switch"),
        ("power outlet", "fixtures/electrical/socket"),
        ("nightstand", "furniture/tables/side_table"),
        ("night stand", "furniture/tables/side_table"),
    ],
)
def test_legitimate_labels_still_resolve(label: str, expected_path: str) -> None:
    g = ground_label(label)
    assert g.resolved is True, f"{label!r} unexpectedly fell back"
    assert g.ontology_path == expected_path


@pytest.mark.parametrize(
    "label",
    ["clock", "block", "padlock", "bookcase", "pancake", "caterpillar", "car", "cat"],
)
def test_extensible_prompter_rejects_substring_false_positives(label: str) -> None:
    prompter = get_extensible_prompter()
    target = prompter.resolve_prediction(label)
    assert target is None, f"prompter falsely matched {label!r} to {target}"


def test_ontology_resolve_or_unknown_rejects_substring_false_positives() -> None:
    onto = get_default_ontology()
    for label in ("clock", "block", "padlock", "book", "bookcase", "car", "caterpillar", "clamp", "wallet", "bat", "bus", "pan", "pen"):
        node = onto.resolve_or_unknown(label)
        assert node.path == FALLBACK_PATH, f"ontology falsely matched {label!r} to {node.path!r}"


def test_find_best_phrase_match_boundaries_and_ranking() -> None:
    phrases = ["door", "lock", "door lock", "wall", "table", "dining table", "armchair", "sink", "kitchen"]

    assert find_best_phrase_match("clock", phrases) is None
    assert find_best_phrase_match("block", phrases) is None
    assert find_best_phrase_match("padlock", phrases) is None
    assert find_best_phrase_match("wallpaper", phrases) is None
    assert find_best_phrase_match("wall clock", phrases) is None

    assert find_best_phrase_match("door_lock", phrases) == "door lock"
    assert find_best_phrase_match("front door", phrases) == "door"
    assert find_best_phrase_match("dining-table", phrases) == "dining table"
    assert find_best_phrase_match("arm chair", phrases) == "armchair"
    assert find_best_phrase_match("arm-chairs", phrases) == "armchair"
    assert find_best_phrase_match("kitchen sink", phrases) == "sink"
    assert find_best_phrase_match("tables", phrases) == "table"
