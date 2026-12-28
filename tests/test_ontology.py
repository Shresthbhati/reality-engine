"""B03: Ontology validation, alias resolution, children/alias indexes."""

from perception.ontology import FALLBACK_PATH, get_default_ontology, load_ontology


def test_validate_returns_empty():
    onto = get_default_ontology()
    assert onto.validate() == [], f"Ontology validation failed: {onto.validate()}"


def test_children_and_alias_indexes_built():
    onto = get_default_ontology()
    assert isinstance(onto.children, dict)
    assert isinstance(onto.alias_to_path, dict)
    for path, node in onto.nodes.items():
        if node.parent:
            assert path in onto.children.get(node.parent, []), (
                f"{path} missing from children[{node.parent}]"
            )


def test_alias_lookup_wardrobe_and_almirah_same_path():
    onto = get_default_ontology()
    w = onto.resolve_or_unknown("wardrobe")
    a = onto.resolve_or_unknown("almirah")
    assert w.path == a.path
    assert w.path in ("furniture/storage/almirah", "furniture/storage/wardrobe")


def test_node_attributes_always_contain_unknown():
    onto = get_default_ontology()
    for path, node in onto.nodes.items():
        for attr_name, values in node.attributes.items():
            assert "unknown" in values, f"{path} attribute {attr_name} missing 'unknown'"


def test_aliases_are_tuples():
    onto = get_default_ontology()
    almirah = onto.get("furniture/storage/almirah")
    assert isinstance(almirah.aliases, tuple)
    assert "almirah" in almirah.aliases or "wardrobe" in almirah.aliases


def test_fallback_node_exists():
    onto = get_default_ontology()
    assert FALLBACK_PATH in onto.nodes


def test_load_ontology_matches_global():
    onto = load_ontology()
    default = get_default_ontology()
    assert onto.version == default.version
    assert set(onto.nodes) == set(default.nodes)
