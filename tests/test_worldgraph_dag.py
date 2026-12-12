"""worldgraph.dag / worldgraph.ancestry: validation, graph algorithms, and the real-store record shape."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from worldgraph.ancestry import from_store_records, lineage_report
from worldgraph.dag import (
    CrossWorldParentError,
    CycleError,
    DuplicateVersionError,
    InvalidNodeError,
    MultipleRootsError,
    NoPathError,
    SelfParentError,
    UnknownParentError,
    UnknownVersionError,
    VersionDag,
    VersionGraphError,
    VersionNode,
)

W = "w1"


def N(v, *parents, world=W, order=0):
    return VersionNode(v, world, parents, order)


def diamond():
    #   a - b - d
    #    \     /
    #     - c -      (d is a merge node), e hangs off b
    return VersionDag([N("a", order=0), N("b", "a", order=1), N("c", "a", order=2), N("d", "b", "c", order=3),
                       N("e", "b", order=4)])


# ------------------------------------------------------------------ strategies


@st.composite
def dag_nodes(draw):
    """A random valid single-root DAG (node i may only point at earlier nodes), in shuffled order."""
    n = draw(st.integers(1, 22))
    nodes = [N("v0", order=0)]
    for i in range(1, n):
        ps = draw(st.lists(st.integers(0, i - 1), min_size=1, max_size=3, unique=True))
        nodes.append(N(f"v{i}", *[f"v{p}" for p in ps], order=i))
    return draw(st.permutations(nodes))


@st.composite
def arbitrary_edges(draw):
    """Parent sets over n nodes with no ordering constraint, so cycles are common."""
    n = draw(st.integers(1, 7))
    return n, [draw(st.lists(st.integers(0, n - 1), max_size=3, unique=True).map(lambda xs, i=i: [x for x in xs if x != i]))
               for i in range(n)]


def _has_cycle(parents):
    """Oracle independent of the implementation: transitive closure, cycle iff a node reaches itself."""
    reach = [set(ps) for ps in parents]
    for _ in range(len(parents)):
        for i, r in enumerate(reach):
            for j in list(r):
                r |= reach[j]
    return any(i in r for i, r in enumerate(reach))


# ------------------------------------------------------------------ explicit shape


def test_diamond_queries():
    d = diamond()
    assert d.parents("d") == ("b", "c") and d.children("a") == ("b", "c")
    assert d.ancestors("d") == {"a", "b", "c"} and d.descendants("a") == {"b", "c", "d", "e"}
    assert d.is_ancestor("a", "d") and d.is_ancestor("d", "d") and not d.is_ancestor("d", "a")
    assert d.roots() == ("a",) and d.leaves() == ("d", "e") and d.heads() == d.leaves()
    assert d.merge_bases("d", "e") == ("b",) and d.merge_base("d", "e") == "b"
    assert d.merge_base("c", "e") == "a" and d.merge_base("b", "d") == "b"
    assert d.topological_order() == ("a", "b", "c", "d", "e")
    assert d.path("a", "d") == ("a", "b", "d") and d.path("c", "c") == ("c",)
    with pytest.raises(NoPathError) as exc:
        d.path("e", "d")
    assert exc.value.code == "no_path"


def test_merge_base_tie_break_is_deterministic_and_none_across_roots():
    # x and y both have two lowest common ancestors (p, q); the later (order, id) wins
    d = VersionDag([N("r"), N("p", "r", order=1), N("q", "r", order=2), N("x", "p", "q", order=3), N("y", "p", "q", order=4)])
    assert d.merge_bases("x", "y") == ("p", "q") and d.merge_base("x", "y") == "q"
    two = VersionDag([N("a"), N("b", world="w2")])
    assert two.merge_base("a", "b") is None


def test_add_returns_new_dag_and_leaves_original_alone():
    d = diamond()
    d2 = d.add(N("f", "e", order=5))
    assert "f" in d2 and "f" not in d and len(d2) == len(d) + 1
    assert d.add(N("e", "b", order=4)) == d  # identical re-add is idempotent
    with pytest.raises(UnknownVersionError):
        d.parents("nope")


# ------------------------------------------------------------------ rejection (each with its stable code)


@pytest.mark.parametrize(
    ("nodes", "exc", "code"),
    [
        ([N("a", "b"), N("b", "a")], CycleError, "cycle"),
        ([N("a"), N("b", "a", "c"), N("c", "b")], CycleError, "cycle"),
        ([N("a"), N("b", "ghost")], UnknownParentError, "unknown_parent"),
        ([N("a"), N("b", "a", world="w2")], CrossWorldParentError, "cross_world_parent"),
        ([N("a"), N("a", order=9)], DuplicateVersionError, "duplicate_version"),
        ([N("a"), N("b")], MultipleRootsError, "multiple_roots"),
    ],
)
def test_invalid_graphs_are_rejected_with_a_typed_error(nodes, exc, code):
    with pytest.raises(exc) as info:
        VersionDag(nodes)
    assert info.value.code == code and isinstance(info.value, VersionGraphError)


def test_invalid_nodes_are_rejected_at_construction():
    with pytest.raises(SelfParentError) as e1:
        N("a", "a")
    assert e1.value.code == "self_parent"
    with pytest.raises(InvalidNodeError):
        N("a", "p", "p")
    with pytest.raises(InvalidNodeError):
        VersionNode("", W)


def test_multiple_roots_allowed_explicitly_and_roots_are_per_world():
    assert VersionDag([N("a"), N("b")], allow_multiple_roots=True).roots() == ("a", "b")
    two_worlds = VersionDag([N("a"), N("b", world="w2")])  # one root per world is fine
    assert two_worlds.roots("w2") == ("b",)
    assert VersionDag([N("a"), N("a")]).nodes == (N("a"),)  # identical duplicate is deduplicated


def test_deep_chain_has_no_recursion_limit():
    n = 5000
    d = VersionDag([N(f"v{i}", *([f"v{i-1}"] if i else []), order=i) for i in range(n)])
    assert len(d.ancestors(f"v{n-1}")) == n - 1 and d.topological_order()[-1] == f"v{n-1}"
    assert len(d.path("v0", f"v{n-1}")) == n


# ------------------------------------------------------------------ property tests


@settings(max_examples=150, deadline=None)
@given(arbitrary_edges())
def test_acyclicity_is_preserved_or_the_graph_is_rejected(case):
    n, parents = case
    nodes = [N(f"v{i}", *[f"v{p}" for p in ps], order=i) for i, ps in enumerate(parents)]
    try:
        d = VersionDag(nodes, allow_multiple_roots=True)
    except CycleError:
        assert _has_cycle(parents), "rejected an acyclic graph"
        return
    assert not _has_cycle(parents), "accepted a cyclic graph"
    pos = {v: i for i, v in enumerate(d.topological_order())}
    assert len(pos) == n and all(pos[p] < pos[v] for v in pos for p in d.parents(v))


@settings(max_examples=120, deadline=None)
@given(dag_nodes())
def test_dag_invariants(nodes):
    d = VersionDag(nodes)
    ids = [x.version_id for x in d.nodes]
    pos = {v: i for i, v in enumerate(d.topological_order())}
    assert set(pos) == set(ids)
    for v in ids:  # topological order respects every edge; ancestors/descendants are mutual inverses
        assert all(pos[p] < pos[v] for p in d.parents(v))
        assert all(v in d.ancestors(c) for c in d.descendants(v))
        assert all(v in d.descendants(a) for a in d.ancestors(v))
        assert v not in d.ancestors(v) and v not in d.descendants(v)
    for a in ids:
        for b in ids[:: max(1, len(ids) // 6)]:
            bases = d.merge_bases(a, b)
            common = (d.ancestors(a) | {a}) & (d.ancestors(b) | {b})
            assert bases and set(bases) <= common  # single root => histories always meet
            for m in bases:  # no other common ancestor sits below a merge base
                assert not (set(common) - {m}) & d.descendants(m)
            assert d.merge_base(a, b) == d.merge_base(b, a) and d.merge_base(a, b) in bases


@settings(max_examples=100, deadline=None)
@given(dag_nodes(), st.randoms(use_true_random=False))
def test_rebuilding_from_a_shuffled_record_order_gives_an_identical_dag(nodes, rnd):
    again = list(nodes)
    rnd.shuffle(again)
    one, two = VersionDag(nodes), VersionDag(again)
    assert one == two and one.nodes == two.nodes and one.topological_order() == two.topological_order()
    grown = VersionDag(sorted(nodes, key=lambda x: x.key)[:1])
    for x in sorted(nodes, key=lambda x: x.key)[1:]:
        grown = grown.add(x)  # incremental add reaches the same dag as a bulk build
    assert grown == one


# ------------------------------------------------------------------ ancestry helpers (fake records)


class Rec:
    def __init__(self, version_id, parent, world_id=W):
        self.version_id, self.parent, self.world_id = version_id, parent, world_id


def test_from_store_records_and_lineage_report_with_fakes():
    recs = [Rec("v1", None), Rec("v2", "v1"), Rec("v3", "v2"), Rec("v4", "v2"), Rec("v5", "v4")]
    d = from_store_records(recs)
    assert d.parents("v3") == ("v2",) and d.roots() == ("v1",)
    rep = lineage_report(d, "v3", "v5")
    assert rep == {"merge_base": "v2", "only_in_a": ("v3",), "only_in_b": ("v4", "v5"), "ahead": 1, "behind": 2}
    assert lineage_report(d, "v5", "v2")["behind"] == 0  # a descendant is purely ahead
    assert lineage_report(d, "v3", "v3") == {"merge_base": "v3", "only_in_a": (), "only_in_b": (), "ahead": 0, "behind": 0}
    # JSON-record (mapping) form with an explicit parents tuple => a merge node
    merged = from_store_records([{"version_id": "m", "world_id": W, "parents": ["v1", "x"]},
                                 {"version_id": "v1", "world_id": W, "parent": None},
                                 {"version_id": "x", "world_id": W, "parent": "v1"}])
    assert merged.parents("m") == ("v1", "x")
    with pytest.raises(UnknownParentError):  # a record whose parent is missing is refused, not silently re-rooted
        from_store_records([Rec("v1", None), Rec("v2", "gone")])


# ------------------------------------------------------------------ real WorldStore records


def _world(label: str, world_id: str = "wg-real"):
    from provenance import Provenance
    from world_ir import Entity, EntityType
    from world_ir.world_v1 import WorldIR

    wir = WorldIR(id=world_id)
    wir.entities["e1"] = Entity(id="e1", type=EntityType.STRUCTURE, name=label,
                                provenance=Provenance.RECONSTRUCTED, confidence=0.8)
    return wir


def test_dag_builds_from_real_worldstore_records(tmp_path):
    from worldstore.store import WorldStore

    store = WorldStore(tmp_path)
    store.save_version(_world("V1"), parent=None, version_id="v-1")
    store.save_version(_world("V2"), parent="v-1", version_id="v-2")
    store.save_version(_world("V3"), parent="v-1", version_id="v-3", source_session_ids=["s-1"])
    store.save_version(_world("V4"), parent="v-3", version_id="v-4")
    store.save_version(_world("O1", "wg-other"), parent=None, version_id="v-o1")  # second world: its own root

    d = from_store_records(store.list_versions())
    assert len(d) == 5 and d.roots("wg-real") == ("v-1",) and d.roots("wg-other") == ("v-o1",)
    assert d.parents("v-4") == ("v-3",) and d.leaves("wg-real") == ("v-2", "v-4")
    # same answers as the store's own lineage API
    assert list(d.parents("v-4")) == store.parents("v-4")
    assert [v for v in d.topological_order() if v in d.ancestors("v-4")] == store.ancestors("v-4")
    assert lineage_report(d, "v-2", "v-4") == {"merge_base": "v-1", "only_in_a": ("v-2",), "only_in_b": ("v-3", "v-4"),
                                             "ahead": 1, "behind": 2}
    with pytest.raises(CrossWorldParentError):  # a (hand-built) cross-world parent is refused
        VersionDag([*d.nodes, N("bad", "v-o1", world="wg-real")])
