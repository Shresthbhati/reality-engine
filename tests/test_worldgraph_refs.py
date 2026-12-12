"""worldgraph.refs: compare-and-swap moves, fast-forward rule, immutable tags."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from worldgraph.dag import UnknownVersionError, VersionDag, VersionGraphError, VersionNode
from worldgraph.refs import (
    InvalidRefNameError,
    NonFastForwardError,
    RefConflictError,
    RefExistsError,
    RefKind,
    RefNotFoundError,
    RefTable,
    TagImmutableError,
)

W = "w1"


def N(v, *parents, order=0):
    return VersionNode(v, W, parents, order)


#  a - b - c
#   \
#    - x
DAG = VersionDag([N("a"), N("b", "a", order=1), N("c", "b", order=2), N("x", "a", order=3)])


@st.composite
def random_dag(draw):
    n = draw(st.integers(2, 20))
    nodes = [N("v0")]
    for i in range(1, n):
        ps = draw(st.lists(st.integers(0, i - 1), min_size=1, max_size=3, unique=True))
        nodes.append(N(f"v{i}", *[f"v{p}" for p in ps], order=i))
    return VersionDag(nodes)


def test_create_get_and_validation():
    t = RefTable().create(DAG, "main", RefKind.BRANCH, "a")
    assert t.get("main").target == "a" and len(t) == 1 and len(RefTable()) == 0
    with pytest.raises(RefExistsError):
        t.create(DAG, "main", RefKind.BRANCH, "b")
    with pytest.raises(UnknownVersionError):
        t.create(DAG, "dev", RefKind.BRANCH, "ghost")
    with pytest.raises(RefNotFoundError) as exc:
        t.get("nope")
    assert exc.value.code == "ref_not_found"
    for bad in ("", "a..b", "/x", "x/", "x//y", "has space", ".hidden", "x."):
        with pytest.raises(InvalidRefNameError):
            RefTable().create(DAG, bad, RefKind.BRANCH, "a")


def test_fast_forward_moves_and_failures_leave_the_table_unchanged():
    t0 = RefTable().create(DAG, "main", RefKind.BRANCH, "a")
    t1 = t0.advance(DAG, "main", "a", "c")
    assert t1.get("main").target == "c" and t0.get("main").target == "a"  # old state untouched
    assert t1.advance(DAG, "main", "c", "c") == t1  # no-op move is a valid fast-forward
    with pytest.raises(NonFastForwardError) as exc:
        t1.advance(DAG, "main", "c", "x")  # x forks from a, not c
    assert exc.value.code == "non_fast_forward"
    with pytest.raises(NonFastForwardError):
        t1.advance(DAG, "main", "c", "a")  # moving backwards is not a fast-forward either
    assert t1.advance(DAG, "main", "c", "x", allow_non_ff=True).get("main").target == "x"
    with pytest.raises(UnknownVersionError):
        t1.advance(DAG, "main", "c", "ghost", allow_non_ff=True)
    assert t1.get("main").target == "c"


def test_stale_expected_is_refused_second_writer_loses():
    t = RefTable().create(DAG, "main", RefKind.BRANCH, "a")
    winner = t.advance(DAG, "main", "a", "b")  # writer 1 and writer 2 both read "a"
    with pytest.raises(RefConflictError) as exc:
        winner.advance(DAG, "main", "a", "x")  # writer 2 still thinks it is at "a"
    assert exc.value.code == "ref_conflict" and exc.value.detail["actual"] == "b"
    assert winner.get("main").target == "b"
    assert winner.advance(DAG, "main", "b", "c").get("main").target == "c"  # re-reading and retrying works


def test_head_kind_follows_branch_rules_and_tags_are_immutable():
    t = RefTable().create(DAG, "HEAD", RefKind.HEAD, "a").create(DAG, "v1.0", RefKind.TAG, "b")
    assert t.advance(DAG, "HEAD", "a", "b").get("HEAD").target == "b"
    for kwargs in ({}, {"allow_non_ff": True}):
        with pytest.raises(TagImmutableError) as exc:
            t.advance(DAG, "v1.0", "b", "c", **kwargs)
        assert exc.value.code == "tag_immutable"
    with pytest.raises(TagImmutableError):
        t.delete("v1.0", expected="b")
    with pytest.raises(RefExistsError):  # cannot re-create a tag under the same name either
        t.create(DAG, "v1.0", RefKind.TAG, "c")
    assert t.get("v1.0").target == "b"
    assert len(t.delete("HEAD", expected="a")) == 1
    with pytest.raises(RefConflictError):
        t.delete("HEAD", expected="b")


def test_errors_share_one_base_class():
    with pytest.raises(VersionGraphError):
        RefTable().get("nope")


@settings(max_examples=120, deadline=None)
@given(random_dag(), st.data())
def test_concurrent_looking_advances_are_cas_correct(dag, data):
    ids = [n.version_id for n in dag.nodes]
    t = RefTable().create(dag, "main", RefKind.BRANCH, "v0")
    for _ in range(12):
        seen = t.get("main").target                      # two writers read the same value
        a = data.draw(st.sampled_from(ids), label="writer A target")
        b = data.draw(st.sampled_from(ids), label="writer B target")
        a_ok = dag.is_ancestor(seen, a)
        if a_ok:
            after_a = t.advance(dag, "main", seen, a)    # A wins
        else:
            with pytest.raises(NonFastForwardError):
                t.advance(dag, "main", seen, a)
            after_a = t
        assert t.get("main").target == seen              # inputs never mutated
        if a != seen and a_ok:                           # B's expected is now stale: refused whatever it asks for
            with pytest.raises(RefConflictError):
                after_a.advance(dag, "main", seen, b, allow_non_ff=True)
            assert after_a.get("main").target == a
        elif dag.is_ancestor(seen, b):                   # nothing moved, so B is judged on the FF rule alone
            after_a = after_a.advance(dag, "main", seen, b)
        t = after_a
        assert dag.is_ancestor(seen, t.get("main").target)  # history only ever moves forward under FF rules
