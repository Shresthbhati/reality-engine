"""B15 wiring: box relations are written onto the world's entities, and contents/find read them."""
from engine.pipeline.relations_record import record_relations
from engine.scene_graph.graph import SceneGraph
from world_ir import Entity, EntityType, Geometry, GeometryType, Vector3, WorldIR


def _add(world, id, lo, hi, label, type=EntityType.UNKNOWN):
    world.geometries[f"g-{id}"] = Geometry(id=f"g-{id}", type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi))
    world.entities[id] = Entity(id=id, name=label, type=type, geometry_ids=[f"g-{id}"], semantic_labels=[label],
                                transform={"position": {"x": lo[0], "y": lo[1], "z": lo[2]}})


def _world():
    w = WorldIR()  # Y-up
    _add(w, "table", (0, 0, 0), (1.5, 0.75, 1), "dining table")
    _add(w, "cup", (0.5, 0.75, 0.4), (0.6, 0.85, 0.5), "cup")
    _add(w, "cab", (3, 0, 0), (4, 2, 1), "wardrobe")
    _add(w, "box", (3.2, 0.2, 0.2), (3.4, 0.4, 0.4), "box of snacks")
    return w


def test_relations_are_written_and_read_back():
    w = _world()
    fact = record_relations(w, metric=True, up_known=True)
    assert fact["status"] == "ran"
    rels = {(r.metadata["relation"], r.target_id) for r in w.entities["cup"].relationships}
    assert ("on", "table") in rels
    assert [e.id for e in SceneGraph(w).contents_of("cab")] == ["box"]
    assert w.entities["cab"].extra_fields["interior"] == "not_observed"
    again = len(w.entities["cup"].relationships)
    record_relations(w, metric=True, up_known=True)
    assert len(w.entities["cup"].relationships) == again


def test_find_reads_the_chain_from_a_stored_world():
    from apps.api.routes_query import find_entities

    w = _world()
    record_relations(w, metric=True, up_known=True)
    (r,) = find_entities(WorldIR.from_dict(w.to_dict()), "cup")
    assert r["chain"][0] == {"id": "table", "type": EntityType.UNKNOWN, "via": "on"}
    assert r["position"] == [0.5, 0.75, 0.4]


def test_without_metric_scale_or_up_nothing_is_claimed():
    for kw in ({"metric": False, "up_known": True}, {"metric": True, "up_known": False}):
        w = _world()
        assert record_relations(w, **kw)["status"] == "skipped"
        assert not any(e.relationships for e in w.entities.values())
