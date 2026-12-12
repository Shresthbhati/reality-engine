"""State machine, recovery decision table, intent store and outcome journal of adoption/atomic."""

from __future__ import annotations

import itertools
import json
import os
import threading

import pytest

from adoption.atomic import (
    RULES,
    Action,
    AdoptionState,
    IllegalTransitionError,
    IntentCorruptError,
    IntentExistsError,
    IntentRecord,
    IntentStore,
    Journal,
    Lease,
    Observations,
    Owner,
    Stage,
    StageConflictError,
    advance,
    decide_recovery,
    step,
)
from adoption.errors import NotFoundError

OWNER = Owner("host-a", 4242, "start-1", "api")
CEIL = 3600.0


def rec(stage=Stage.INTENT, vid="v-aaa", owner=None, lease=None):
    return IntentRecord(vid, "wld_1", None, "2026-01-01T00:00:00", owner, lease, stage)


# ------------------------------------------------------------------------------------------------ state machine

PERSISTED_ORDER = [Stage.INTENT, Stage.STORED, Stage.VERIFIED, Stage.HEAD_MOVED, Stage.MIRRORED, Stage.FINISHED]
LEGAL = {(a, b) for a, b in zip(PERSISTED_ORDER, PERSISTED_ORDER[1:])} | {
    (s, Stage.ABANDONED) for s in PERSISTED_ORDER[:-1]}


@pytest.mark.parametrize("frm,to", sorted(LEGAL, key=lambda e: (e[0].value, e[1].value)))
def test_every_legal_edge_advances(frm, to):
    assert advance(rec(frm), to).stage is to


@pytest.mark.parametrize("frm,to", [e for e in itertools.product(list(Stage), repeat=2) if e not in LEGAL])
def test_every_other_edge_is_refused(frm, to):
    with pytest.raises(IllegalTransitionError):
        advance(rec(frm), to)
    assert not AdoptionState.legal(frm, to)


def test_step_persists_a_legal_edge_and_refuses_skips_and_terminals(tmp_path):
    store = IntentStore(tmp_path, fsync=False)
    r = rec()
    store.create(r)
    r = step(store, r, Stage.STORED)
    assert store.read("v-aaa").stage is Stage.STORED
    with pytest.raises(IllegalTransitionError):
        step(store, r, Stage.HEAD_MOVED)                        # skipped VERIFIED
    with pytest.raises(IllegalTransitionError):
        step(store, r, Stage.FINISHED)
    assert store.read("v-aaa").stage is Stage.STORED


# ------------------------------------------------------------------------------------------------ decision table

LONG = CEIL + 1
T, F, N = True, False, None
#     db    store head  owner lease age   stage              expected rule
ROWS = [
    # legacy intents: owner and lease unknown -- exactly what reconcile_adoptions does today
    (T, T, F, N, N, 10, Stage.INTENT, "R1"), (T, F, F, N, N, 10, Stage.INTENT, "R1"),
    (T, T, T, N, N, 10, Stage.INTENT, "R1"), (T, F, T, N, N, 10, Stage.INTENT, "R1"),
    (F, T, F, N, N, 10, Stage.INTENT, "R7"), (F, F, F, N, N, 10, Stage.INTENT, "R6"),
    (F, T, T, N, N, 10, Stage.INTENT, "R2"), (F, F, T, N, N, 10, Stage.INTENT, "R2"),
    (F, T, F, N, N, LONG, Stage.INTENT, "R7"),                    # age alone never blocks a legacy quarantine
    # live owner, no lease
    (F, T, F, T, N, 10, Stage.STORED, "R5"), (F, F, F, T, N, 10, Stage.INTENT, "R5"),
    (F, T, F, T, N, LONG, Stage.STORED, "R4"), (T, T, F, T, N, 10, Stage.STORED, "R1"),
    (F, T, T, T, N, 10, Stage.HEAD_MOVED, "R2"),
    # dead owner, no lease
    (F, T, F, F, N, 10, Stage.STORED, "R7"), (F, F, F, F, N, 10, Stage.INTENT, "R6"),
    (T, T, F, F, N, 10, Stage.STORED, "R1"), (F, T, T, F, N, 10, Stage.HEAD_MOVED, "R2"),
    # live lease (authoritative over the pid verdict)
    (F, T, F, T, T, 10, Stage.STORED, "R5"), (F, T, F, F, T, 10, Stage.STORED, "R5"),
    (F, T, F, N, T, 10, Stage.STORED, "R5"), (F, F, F, N, T, 10, Stage.INTENT, "R5"),
    (F, T, F, N, T, LONG, Stage.STORED, "R4"), (T, T, F, N, T, 10, Stage.STORED, "R1"),
    (F, T, T, N, T, 10, Stage.HEAD_MOVED, "R2"),
    # expired lease: the zombie case, quarantined even if the pid still exists
    (F, T, F, T, F, 10, Stage.STORED, "R7"), (F, T, F, F, F, 10, Stage.STORED, "R7"),
    (F, T, F, N, F, 10, Stage.STORED, "R7"), (F, F, F, T, F, 10, Stage.INTENT, "R6"),
    (F, F, F, N, F, 10, Stage.INTENT, "R6"), (T, T, F, T, F, 10, Stage.STORED, "R1"),
    (F, T, T, T, F, 10, Stage.HEAD_MOVED, "R2"), (F, T, F, T, F, LONG, Stage.STORED, "R7"),
    # a recorded MIRRORED stage with no DB row is inconsistent: never guess
    (F, T, F, F, N, 10, Stage.MIRRORED, "R3"), (T, T, F, F, N, 10, Stage.MIRRORED, "R1"),
    (F, T, T, F, N, 10, Stage.MIRRORED, "R2"), (F, F, F, T, N, 10, Stage.MIRRORED, "R3"),
] + [(F, T, F, F, N, 10, s, "R7") for s in (Stage.INTENT, Stage.STORED, Stage.VERIFIED, Stage.HEAD_MOVED)] \
  + [(F, T, F, T, N, 10, s, "R5") for s in (Stage.INTENT, Stage.STORED, Stage.VERIFIED, Stage.HEAD_MOVED)]
EXPECT_ACTION = {r.name: r.action for r in RULES}


def test_the_table_has_at_least_forty_rows():
    assert len(ROWS) >= 40


@pytest.mark.parametrize("db,store,head,owner,lease,age,stage,rule", ROWS)
def test_decision_table(db, store, head, owner, lease, age, stage, rule):
    d = decide_recovery(rec(stage), Observations(db, store, head, owner, lease, age), ceiling_s=CEIL)
    assert d.rule == rule and d.action is EXPECT_ACTION[rule] and d.reason


def test_the_decision_is_total_deterministic_and_never_quarantines_a_live_or_mirrored_version():
    tri = (True, False, None)
    for db, store, head, owner, lease, stage in itertools.product(
            (T, F), (T, F), (T, F), tri, tri, (Stage.INTENT, Stage.HEAD_MOVED, Stage.MIRRORED)):
        for age in (0.0, LONG):
            o = Observations(db, store, head, owner, lease, age)
            d = decide_recovery(rec(stage), o, ceiling_s=CEIL)
            assert d == decide_recovery(rec(stage), o, ceiling_s=CEIL)
            live = lease if lease is not None else owner is True
            if d.action is Action.QUARANTINE:
                assert not db and store and not live and not head and stage is not Stage.MIRRORED, (o, stage)


# ------------------------------------------------------------------------------------------------ intent store


def test_a_legacy_four_field_intent_is_read_transparently(tmp_path):
    legacy = {"world_id": "wld_1", "version_id": "v-old", "parent": "v-p", "created_at": "2026-01-01T00:00:00"}
    (tmp_path / "v-old.json").write_text(json.dumps(legacy))
    r = IntentStore(tmp_path).read("v-old")
    assert (r.legacy, r.owner, r.lease, r.stage, r.parent) == (True, None, None, Stage.INTENT, "v-p")


def test_the_extended_form_is_still_readable_by_the_legacy_reader(tmp_path):
    store = IntentStore(tmp_path, fsync=False)
    store.create(IntentRecord("v-new", "wld_1", "v-p", "2026-01-01T00:00:00", OWNER, Lease(7, 99.5), Stage.STORED))
    raw = json.loads((tmp_path / "v-new.json").read_text())                    # what the legacy code does
    assert {k: raw[k] for k in ("world_id", "version_id", "parent", "created_at")} == {
        "world_id": "wld_1", "version_id": "v-new", "parent": "v-p", "created_at": "2026-01-01T00:00:00"}
    back = store.read("v-new")
    assert (back.owner, back.lease, back.stage, back.legacy) == (OWNER, Lease(7, 99.5), Stage.STORED, False)


def test_a_legacy_intent_is_upgraded_in_place_by_a_stage_change(tmp_path):
    (tmp_path / "v-old.json").write_text(json.dumps(
        {"world_id": "wld_1", "version_id": "v-old", "parent": None, "created_at": "2026-01-01T00:00:00"}))
    store = IntentStore(tmp_path, fsync=False)
    store.record_stage("v-old", Stage.STORED, expect_prior_stage=Stage.INTENT)
    r = store.read("v-old")
    assert r.stage is Stage.STORED and not r.legacy and r.schema_version == 2


def test_create_is_exclusive_and_read_of_a_missing_intent_is_typed(tmp_path):
    store = IntentStore(tmp_path, fsync=False)
    store.create(rec())
    with pytest.raises(IntentExistsError):
        store.create(rec())
    with pytest.raises(NotFoundError):
        store.read("v-nope")
    with pytest.raises(ValueError):
        store.read("../escape")


def test_stage_cas_with_eight_threads_has_exactly_one_winner(tmp_path):
    store = IntentStore(tmp_path, fsync=False)
    store.create(rec())
    barrier = threading.Barrier(8)
    results: list[object] = []

    def worker():
        barrier.wait()
        try:
            results.append(store.record_stage("v-aaa", Stage.STORED, expect_prior_stage=Stage.INTENT))
        except StageConflictError as exc:
            results.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(isinstance(r, IntentRecord) for r in results) == 1
    assert sum(isinstance(r, StageConflictError) for r in results) == 7
    assert store.read("v-aaa").stage is Stage.STORED


def test_a_malformed_intent_is_reported_and_left_on_disk(tmp_path):
    store = IntentStore(tmp_path, fsync=False)
    store.create(rec(vid="v-good"))
    (tmp_path / "v-bad.json").write_text("{not json")
    (tmp_path / "v-lie.json").write_text(json.dumps(
        {"world_id": "w", "version_id": "v-other", "parent": None, "created_at": "x"}))
    (tmp_path / "v-stage.json").write_text(json.dumps(
        {"world_id": "w", "version_id": "v-stage", "parent": None, "created_at": "x", "stage": "FINISHED"}))
    records, errors = store.scan()
    assert [r.version_id for r in records] == ["v-good"]
    assert sorted(e.version_id for e in errors) == ["v-bad", "v-lie", "v-stage"]
    assert all(isinstance(e, IntentCorruptError) and e.http_status == 500 for e in errors)
    assert {p.name for p in tmp_path.glob("v-*.json")} == {"v-good.json", "v-bad.json", "v-lie.json", "v-stage.json"}
    with pytest.raises(IntentCorruptError):
        store.read("v-bad")


def test_a_crash_during_the_atomic_write_leaves_the_old_content(tmp_path, monkeypatch):
    store = IntentStore(tmp_path, fsync=False)
    store.create(rec())
    real = os.replace

    def boom(*_a, **_k):
        raise OSError("disk died")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.record_stage("v-aaa", Stage.STORED, expect_prior_stage=Stage.INTENT)
    monkeypatch.setattr(os, "replace", real)
    assert store.read("v-aaa").stage is Stage.INTENT
    assert [p.name for p in tmp_path.iterdir()] == ["v-aaa.json"], "no temp file left behind"


@pytest.mark.skipif(os.name != "nt", reason="the transient-PermissionError retry is Windows-only")
def test_a_transient_windows_permission_error_is_retried(tmp_path, monkeypatch):
    store = IntentStore(tmp_path, fsync=False)
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("held by an indexer")
        return real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    store.create(rec())
    assert len(calls) == 3 and store.read("v-aaa").stage is Stage.INTENT


# ------------------------------------------------------------------------------------------------ journal


def fresh_journal(tmp_path, ticks=None):
    t = iter(range(1000, 10**6))
    return Journal(tmp_path / "outcomes.jsonl", clock=lambda: float(next(t)), fsync=False)


def fill(j, n=5):
    for i in range(n):
        j.append(f"v-{i}", "wld_1", "quarantined", "orphan_owner_dead", "run-1")


def test_append_and_verify(tmp_path):
    j = fresh_journal(tmp_path)
    fill(j)
    v = j.verify()
    assert v.ok and v.entries == 5 and not v.torn_tail
    es = j.entries()
    assert [e["seq"] for e in es] == [1, 2, 3, 4, 5] and es[0]["prev_hash"] == "0" * 64
    assert es[1]["prev_hash"] == es[0]["hash"] and es[0]["actor"] == "run-1" and es[0]["reason"]
    with pytest.raises(ValueError):
        j.append("v-1", "w", "exploded", "x", "r")


def _lines(path):
    return path.read_bytes().split(b"\n")[:-1]


@pytest.mark.parametrize("tamper", ["edit", "delete", "reorder", "truncate-tail", "truncate-all", "forge-anchor"])
def test_tampering_is_detected(tmp_path, tamper):
    j = fresh_journal(tmp_path)
    fill(j)
    lines = _lines(j.path)
    if tamper == "edit":
        j.path.write_bytes(b"\n".join(lines[:2] + [lines[2].replace(b"quarantined", b"adopted")] + lines[3:]) + b"\n")
    elif tamper == "delete":
        j.path.write_bytes(b"\n".join(lines[:1] + lines[2:]) + b"\n")
    elif tamper == "reorder":
        j.path.write_bytes(b"\n".join([lines[0], lines[2], lines[1]] + lines[3:]) + b"\n")
    elif tamper == "truncate-tail":
        j.path.write_bytes(b"\n".join(lines[:3]) + b"\n")
    elif tamper == "truncate-all":
        j.path.write_bytes(b"")
    else:
        j.head_path.write_bytes(b"garbage")
    v = j.verify()
    assert not v.ok and v.issues, tamper
    if tamper == "truncate-tail":
        assert any("truncated" in i for i in v.issues)


def test_a_torn_tail_is_ignored_on_read_reported_by_verify_and_dropped_by_the_next_append(tmp_path):
    j = fresh_journal(tmp_path)
    fill(j, 3)
    with open(j.path, "ab") as f:
        f.write(b'{"seq":4,"version_id":"v-half')                     # crash mid-line
    assert len(j.entries()) == 3
    v = j.verify()
    assert v.ok and v.torn_tail and v.entries == 3
    j2 = Journal(j.path, fsync=False)                                  # a restarted process
    e = j2.append("v-9", "wld_1", "adopted", "adopted_db_mirrors", "run-2")
    assert e["seq"] == 4 and j2.verify().ok and not j2.verify().torn_tail and len(j2.entries()) == 4


def test_a_reopened_journal_continues_the_chain(tmp_path):
    j = fresh_journal(tmp_path)
    fill(j, 2)
    j2 = Journal(j.path, fsync=False)
    j2.append("v-x", "wld_1", "abandoned", "in_process_failure", "run-9")
    assert j2.verify().ok and [e["seq"] for e in j2.entries()] == [1, 2, 3]


def test_eight_threads_times_a_hundred_appends_give_800_valid_chained_entries(tmp_path):
    j = Journal(tmp_path / "j.jsonl", fsync=False)

    def worker(n):
        for i in range(100):
            j.append(f"v-{n}-{i}", "wld_1", "cleared_stale", "never_written", f"run-{n}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    v = j.verify()
    assert v.ok and v.entries == 800, v
    es = j.entries()
    assert [e["seq"] for e in es] == list(range(1, 801))
    assert len({e["version_id"] for e in es}) == 800
