"""Proposal store (legacy JSON layout, atomic writes, CAS transitions) and the staleness rule."""

from __future__ import annotations

import json
import os
import threading

import pytest

from adoption.errors import http_status_for
from adoption.proposals import store as store_mod
from adoption.proposals.staleness import is_stale, stale_reason
from adoption.proposals.store import (
    FileProposalStore,
    ProposalLockTimeout,
    ProposalNotFoundError,
    ProposalStateError,
)


def legacy_record(adoption_id="adp_0123456789ab", world_id="w1", status="PROPOSED", created="2026-01-01T00:00:00"):
    """Shaped exactly like apps/api/routes_adoptions.propose_adoption writes it."""
    return {
        "adoption_id": adoption_id,
        "world_id": world_id,
        "session_id": "s1",
        "parent_version_id": "v1",
        "alignment_confidence": 0.8,
        "alignment_tier": "HIGH",
        "change_set": {"matched": ["a"], "new": [], "updated": [], "uncertain": [], "conflicting": []},
        "status": status,
        "created_at": created,
        "summary": {"total_candidate_entities": 1},
        "candidate_world": {"entities": {}},
        "candidate_source": "caller_supplied",
        "candidate_version_id": None,
        "alignment_evidence": {},
    }


@pytest.fixture
def st(tmp_path):
    return FileProposalStore(tmp_path)


def test_reads_a_file_written_the_way_the_route_writes_it(tmp_path):
    d = tmp_path / "adoption-proposals"
    d.mkdir()
    rec = legacy_record()
    (d / f"{rec['adoption_id']}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    s = FileProposalStore(tmp_path)
    assert s.get("w1", rec["adoption_id"]) == rec
    assert s.list_for_world("w1") == [rec]


def test_files_written_by_the_store_are_readable_the_way_the_route_reads_them(st, tmp_path):
    rec = legacy_record()
    st.create(rec)
    path = tmp_path / "adoption-proposals" / f"{rec['adoption_id']}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == rec
    assert not list((tmp_path / "adoption-proposals").glob("*.tmp"))


def test_create_refuses_overwrite_and_incomplete_records(st):
    st.create(legacy_record())
    with pytest.raises(ProposalStateError):
        st.create(legacy_record())
    with pytest.raises(ValueError):
        st.create({"adoption_id": "x"})


def test_wrong_world_and_unknown_id_read_as_not_found(st):
    st.create(legacy_record())
    with pytest.raises(ProposalNotFoundError):
        st.get("other-world", "adp_0123456789ab")
    with pytest.raises(ProposalNotFoundError):
        st.get("w1", "missing")
    with pytest.raises(ProposalNotFoundError):
        st.get("w1", "../../etc/passwd")
    with pytest.raises(ProposalNotFoundError):
        st.transition("other-world", "adp_0123456789ab", "PROPOSED", "REJECTED")
    assert http_status_for(ProposalNotFoundError()) == 404 and http_status_for(ProposalStateError()) == 409


def test_atomic_write_crash_leaves_old_content_and_no_temp_files(st, tmp_path, monkeypatch):
    rec = legacy_record()
    st.create(rec)

    def boom(*a, **k):
        raise OSError("disk died mid-replace")

    monkeypatch.setattr(store_mod.os, "replace", boom)
    with pytest.raises(OSError):
        st.transition("w1", rec["adoption_id"], "PROPOSED", "ADOPTED", committed_version_id="v2")
    monkeypatch.undo()
    assert st.get("w1", rec["adoption_id"]) == rec  # unchanged, still PROPOSED
    assert not list((tmp_path / "adoption-proposals").glob("*.tmp"))
    st.transition("w1", rec["adoption_id"], "PROPOSED", "ADOPTED")  # and still transitionable


def test_transition_merges_fields_and_only_moves_status(st):
    rec = legacy_record()
    st.create(rec)
    out = st.transition("w1", rec["adoption_id"], "PROPOSED", "ADOPTED", committed_version_id="v2", committed_at="t")
    assert out["status"] == "ADOPTED" and out["committed_version_id"] == "v2"
    assert {k: v for k, v in out.items() if k not in ("status", "committed_version_id", "committed_at")} == {
        k: v for k, v in rec.items() if k != "status"
    }
    with pytest.raises(ValueError):
        st.transition("w1", rec["adoption_id"], "PROPOSED", "REJECTED", created_at="evil")


def test_eight_threads_racing_one_transition_have_exactly_one_winner(st):
    rec = legacy_record()
    st.create(rec)
    barrier = threading.Barrier(8)
    results: list[object] = []

    def go(i):
        barrier.wait()
        try:
            st.transition("w1", rec["adoption_id"], "PROPOSED", "ADOPTED", committed_version_id=f"v-{i}")
            results.append("won")
        except ProposalStateError as exc:
            results.append(exc)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count("won") == 1
    assert sum(isinstance(r, ProposalStateError) for r in results) == 7
    final = st.get("w1", rec["adoption_id"])
    assert final["status"] == "ADOPTED" and final["committed_version_id"].startswith("v-")


@pytest.mark.parametrize("terminal", ["ADOPTED", "REJECTED", "STALE"])
@pytest.mark.parametrize("target", ["PROPOSED", "ADOPTED", "REJECTED", "STALE"])
def test_terminal_states_are_immutable(st, terminal, target):
    st.create(legacy_record(status=terminal))
    with pytest.raises(ProposalStateError):
        st.transition("w1", "adp_0123456789ab", terminal, target)
    assert st.get("w1", "adp_0123456789ab")["status"] == terminal


def test_stale_expectation_and_disallowed_moves_are_refused(st):
    st.create(legacy_record())
    with pytest.raises(ProposalStateError):
        st.transition("w1", "adp_0123456789ab", "REJECTED", "ADOPTED")  # not what is stored
    with pytest.raises(ProposalStateError):
        st.transition("w1", "adp_0123456789ab", "PROPOSED", "PROPOSED")  # not a move
    with pytest.raises(ProposalStateError):
        st.transition("w1", "adp_0123456789ab", "PROPOSED", "NOPE")


def test_list_for_world_filters_by_world_and_status_in_creation_order(st):
    st.create(legacy_record("adp_b", "w1", created="2026-01-02"))
    st.create(legacy_record("adp_a", "w1", created="2026-01-01"))
    st.create(legacy_record("adp_c", "w2"))
    st.transition("w1", "adp_b", "PROPOSED", "REJECTED")
    assert [r["adoption_id"] for r in st.list_for_world("w1")] == ["adp_a", "adp_b"]
    assert [r["adoption_id"] for r in st.list_for_world("w1", "PROPOSED")] == ["adp_a"]
    assert [r["adoption_id"] for r in st.list_for_world("w1", "REJECTED")] == ["adp_b"]
    assert st.list_for_world("nobody") == []


def test_a_held_lock_times_out_with_a_typed_error(tmp_path):
    s = FileProposalStore(tmp_path, lock_timeout_s=0.1)
    s.create(legacy_record())
    with store_mod._file_lock(s.dir / "adp_0123456789ab.lock", 1.0), pytest.raises(ProposalLockTimeout):
        s.transition("w1", "adp_0123456789ab", "PROPOSED", "ADOPTED")
    assert http_status_for(ProposalLockTimeout()) == 503
    s.transition("w1", "adp_0123456789ab", "PROPOSED", "ADOPTED")  # released afterwards


def test_unreadable_files_do_not_break_listing(st, tmp_path):
    st.create(legacy_record())
    (tmp_path / "adoption-proposals" / "junk.json").write_text("{not json", encoding="utf-8")
    assert len(st.list_for_world("w1")) == 1
    assert os.path.exists(tmp_path / "adoption-proposals" / "junk.json")


@pytest.mark.parametrize(
    "parent,head,stale",
    [("v1", "v1", False), ("v1", "v2", True), (None, "v1", True), ("", "v1", True), ("v1", None, True), (None, None, True)],
)
def test_staleness_truth_table(parent, head, stale):
    assert is_stale(parent, head) is stale
    assert (stale_reason("adp_1", parent, head) is not None) is stale


def test_stale_reason_wording_is_the_routes_wording():
    assert stale_reason("adp_1", "v1", "v2") == (
        "Adoption 'adp_1' is stale: it was proposed against version 'v1' but the world's "
        "HEAD is 'v2'. Propose again against the current version."
    )
    assert stale_reason("adp_1", "v1", "v1") is None
