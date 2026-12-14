"""Content-addressed registration evidence store: round trip, idempotency, tamper evidence, atomicity, latest."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from adoption.registration import store as store_mod
from adoption.registration.errors import EvidenceStoreError, EvidenceTamperedError
from adoption.registration.evidence import measure_pair
from adoption.registration.store import FileRegistrationEvidenceStore
from tests.adoption_registration_scene import (
    accepted_solver,
    cloud,
    refusing_solver,
    room,
)


def _m(src_version="v1", tgt_version="v2", *, refused=False, seed=1):
    a = room(seed, 600)
    b = a + 0.0
    solver = refusing_solver if refused else accepted_solver(np.eye(4))
    return measure_pair(cloud("s1", src_version, a), cloud("s2", tgt_version, b), solver)


@pytest.fixture()
def store(tmp_path):
    return FileRegistrationEvidenceStore(tmp_path / "evidence")


def _pair_dir(store, world="w1", s="v1", t="v2"):
    return store._root / world / s / t


def test_round_trip(store):
    m = _m()
    rec = store.put("w1", m)
    assert len(rec.record_id) == 64 and rec.measurement == m.to_dict()
    got = store.get("w1", "v1", "v2", rec.record_id)
    assert got == rec
    assert got.measurement["overlap"]["ratio"] == pytest.approx(1.0)


def test_put_is_idempotent(store):
    r1, r2 = store.put("w1", _m()), store.put("w1", _m())
    assert r1.record_id == r2.record_id
    assert [p.name for p in _pair_dir(store).glob("*.json")] == [f"{r1.record_id}.json"]


def test_distinct_measurements_get_distinct_ids(store):
    assert store.put("w1", _m()).record_id != store.put("w1", _m(refused=True)).record_id
    assert store.put("w1", _m()).record_id != store.put("w2", _m()).record_id  # world is part of the address


def test_tamper_is_detected(store):
    rec = store.put("w1", _m())
    path = _pair_dir(store) / f"{rec.record_id}.json"
    env = json.loads(path.read_bytes())
    env["record"]["measurement"]["overlap"]["ratio"] = 0.01  # still valid JSON, wrong content
    path.write_bytes(json.dumps(env).encode())
    with pytest.raises(EvidenceTamperedError):
        store.get("w1", "v1", "v2", rec.record_id)
    with pytest.raises(EvidenceTamperedError):
        store.latest_for_pair("w1", "v1", "v2")
    with pytest.raises(EvidenceTamperedError):
        store.put("w1", _m())  # re-put must not paper over a corrupted existing record
    path.write_bytes(b"{not json")
    with pytest.raises(EvidenceTamperedError):
        store.get("w1", "v1", "v2", rec.record_id)


def test_record_moved_to_another_pair_is_detected(store):
    rec = store.put("w1", _m())
    other = _pair_dir(store, t="v9")
    other.mkdir(parents=True)
    (other / f"{rec.record_id}.json").write_bytes((_pair_dir(store) / f"{rec.record_id}.json").read_bytes())
    with pytest.raises(EvidenceTamperedError):
        store.get("w1", "v1", "v9", rec.record_id)


def test_crash_between_temp_write_and_replace_leaves_no_record(store, monkeypatch):
    def boom(*_a, **_k):
        raise OSError("simulated crash before replace")

    monkeypatch.setattr(store_mod.os, "replace", boom)
    with pytest.raises(EvidenceStoreError):
        store.put("w1", _m())
    monkeypatch.undo()
    d = _pair_dir(store)
    assert not list(d.glob("*.json")) and not (d / "LATEST").exists() and not list(d.glob(".tmp-*"))
    assert store.latest_for_pair("w1", "v1", "v2") is None
    assert store.put("w1", _m()).record_id  # and the store still works afterwards


def test_latest_for_pair_follows_last_put(store):
    assert store.latest_for_pair("w1", "v1", "v2") is None
    a, b = store.put("w1", _m()), store.put("w1", _m(refused=True))
    assert store.latest_for_pair("w1", "v1", "v2").record_id == b.record_id
    store.put("w1", _m())
    assert store.latest_for_pair("w1", "v1", "v2").record_id == a.record_id
    assert store.latest_for_pair("w1", "v2", "v1") is None  # direction matters


def test_missing_record_is_none(store):
    assert store.get("w1", "v1", "v2", "0" * 64) is None


@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".hidden", "a\\b", "x" * 200])
def test_unsafe_keys_are_rejected(store, bad):
    with pytest.raises(EvidenceStoreError):
        store.latest_for_pair(bad, "v1", "v2")
    with pytest.raises(EvidenceStoreError):
        store.put(bad, _m())


def test_nothing_written_outside_root(store, tmp_path):
    store.put("w1", _m())
    assert {p.name for p in tmp_path.iterdir()} == {"evidence"}
    assert not any(n.startswith(".tmp-") for _r, _d, files in os.walk(store._root) for n in files)
