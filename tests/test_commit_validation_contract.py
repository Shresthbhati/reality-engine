"""Correction commits must not be able to persist malformed or provenance-destroying data (release gate, Phase 5).

Found by probing the real route: `transform` accepted NaN, arbitrary dicts and string coordinates (a literal NaN in the
stored JSON makes /worldir unparseable in the browser), and `custom_properties` replaced wholesale, erasing the
pipeline-owned `reconstruction` trace from a RECONSTRUCTED entity.
"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("REALITY_TEST_BACKEND", "tests.test_cli_compile:_TwoViewBackend")
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    import apps.api.worldstore_service as ws

    ws._store = None
    with TestClient(main_mod.app) as c:
        sid = c.post("/api/sessions", json={"name": "C"}).json()["id"]
        wid = c.post("/api/worlds", json={"name": "W"}).json()["id"]
        assert c.post(f"/api/worlds/{wid}/attach/{sid}").status_code == 200
        for i in range(3):
            r = c.post(f"/api/uploads?session_id={sid}",
                       files={"file": (f"f{i}.jpg", b"\xff\xd8\xff\xe0" + str(i).encode() * 8, "image/jpeg")})
            assert r.status_code == 201
        jid = c.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"]
        for _ in range(400):
            job = c.get(f"/api/jobs/{jid}").json()
            if job["status"] in ("succeeded", "partial", "failed", "cancelled"):
                break
            time.sleep(0.25)
        assert job["status"] == "succeeded", job
        w = c.get(f"/api/worlds/{wid}/worldir").json()
        eid = next(e for e, x in w["entities"].items() if "reconstruction" in (x.get("custom_properties") or {}))
        yield c, wid, eid


def _commit(c, wid, body, *, raw=False):
    if raw:
        return c.post(f"/api/worlds/{wid}/commit", content=body, headers={"content-type": "application/json"})
    if "parent_version_id" not in body:   # the base version is mandatory: say which version these tests are looking at
        body = {**body, "parent_version_id": _head(c, wid)}
    return c.post(f"/api/worlds/{wid}/commit", json=body)


def _head(c, wid):
    return c.get(f"/api/worlds/{wid}").json()["current_version_id"]


GOOD_TRANSFORM = {"position": {"x": 1.0, "y": 2.0, "z": 3.0}, "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def test_a_well_formed_transform_is_accepted(world):
    c, wid, eid = world
    r = _commit(c, wid, {"entity_id": eid, "changes": {"transform": GOOD_TRANSFORM}})
    assert r.status_code == 200, r.text
    got = c.get(f"/api/worlds/{wid}/worldir").json()["entities"][eid]["transform"]
    assert got["position"] == GOOD_TRANSFORM["position"]


@pytest.mark.parametrize(
    "transform",
    [
        {"foo": 1},                                                                        # not a transform
        {"position": {"x": "a", "y": 0, "z": 0}, "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}},   # string coordinate
        {"position": {"x": 0, "y": 0}, "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}},     # missing z
        {"position": {"x": True, "y": 0, "z": 0}, "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}},  # bool is not a number
        {"position": {"x": 0, "y": 0, "z": 0}, "rotation": {"w": 0, "x": 0, "y": 0, "z": 0}},    # zero quaternion
        {"position": {"x": 0, "y": 0, "z": 0}, "rotation": {"w": 5, "x": 0, "y": 0, "z": 0}},    # not unit length
        {"position": {"x": 0, "y": 0, "z": 0}, "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}, "shear": 1},  # unknown key
    ],
    ids=["not-a-transform", "string-coordinate", "missing-z", "bool-coordinate", "zero-quaternion", "non-unit-quaternion",
         "unknown-key"],
)
def test_a_malformed_transform_is_refused_and_head_stays(world, transform):
    c, wid, eid = world
    before = _head(c, wid)
    r = _commit(c, wid, {"entity_id": eid, "changes": {"transform": transform}})
    assert r.status_code == 422, r.text
    assert _head(c, wid) == before


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_refused_anywhere_in_a_correction(world, token):
    c, wid, eid = world
    before = _head(c, wid)
    body = ('{"entity_id": "%s", "changes": {"transform": {"position": {"x": %s, "y": 0, "z": 0}, '
            '"rotation": {"w": 1, "x": 0, "y": 0, "z": 0}}}}') % (eid, token)
    assert _commit(c, wid, body, raw=True).status_code == 422
    body = '{"entity_id": "%s", "changes": {"custom_properties": {"note": {"deep": [1, %s]}}}}' % (eid, token)
    assert _commit(c, wid, body, raw=True).status_code == 422
    assert _head(c, wid) == before
    # and the stored world stays valid JSON a browser can parse
    json.loads(c.get(f"/api/worlds/{wid}/worldir").text, parse_constant=lambda t: pytest.fail(f"stored {t}"))


def test_custom_properties_cannot_erase_the_reconstruction_trace(world):
    c, wid, eid = world
    trace = c.get(f"/api/worlds/{wid}/worldir").json()["entities"][eid]["custom_properties"]["reconstruction"]
    # replacing the properties keeps the pipeline-owned trace
    r = _commit(c, wid, {"entity_id": eid, "changes": {"custom_properties": {"note": "checked on site"}}})
    assert r.status_code == 200, r.text
    props = c.get(f"/api/worlds/{wid}/worldir").json()["entities"][eid]["custom_properties"]
    assert props["note"] == "checked on site" and props["reconstruction"] == trace
    # rewriting the trace itself is refused
    before = _head(c, wid)
    r = _commit(c, wid, {"entity_id": eid, "changes": {"custom_properties": {"reconstruction": {"session_id": "forged"}}}})
    assert r.status_code == 422, r.text
    assert _head(c, wid) == before

def test_invalid_content_is_422_before_version_preconditions(world):
    """A malformed correction can never masquerade as a version-precondition
    failure (428 missing-parent / 409 stale-parent); content validation first."""
    c, wid, eid = world
    before = _head(c, wid)
    # invalid content + missing parent -> 422, not 428
    r = c.post(f"/api/worlds/{wid}/commit", json={"entity_id": eid, "changes": {"transform": {"foo": 1}}})
    assert r.status_code == 422, r.text
    # invalid content + stale parent -> 422, not 409
    r = c.post(f"/api/worlds/{wid}/commit",
               json={"entity_id": eid, "changes": {"transform": {"foo": 1}}, "parent_version_id": "v-bogus"})
    assert r.status_code == 422, r.text
    # invalid content + valid parent still 422
    r = _commit(c, wid, {"entity_id": eid, "changes": {"transform": {"foo": 1}}})
    assert r.status_code == 422, r.text
    assert _head(c, wid) == before


def _versions(c, wid):
    return c.get(f"/api/worlds/{wid}/versions").json()["items"]


def test_byte_identical_retry_is_duplicate_and_mints_no_new_version(world):
    """A byte-identical correction retry returns the existing version with
    duplicate:true and mints nothing (persistence: no duplicate version)."""
    c, wid, eid = world
    before_count = len(_versions(c, wid))

    r1 = _commit(c, wid, {"entity_id": eid, "changes": {"name": "Renamed on site"}})
    assert r1.status_code == 200, r1.text
    v1 = r1.json()["version_id"]
    assert r1.json()["duplicate"] is False
    assert len(_versions(c, wid)) == before_count + 1

    # byte-identical retry: short-circuits to the existing version, no mint
    r2 = _commit(c, wid, {"entity_id": eid, "changes": {"name": "Renamed on site"}})
    assert r2.status_code == 200, r2.text
    assert r2.json()["duplicate"] is True
    assert r2.json()["version_id"] == v1
    assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == v1
    assert len(_versions(c, wid)) == before_count + 1


def test_stale_commit_refused_then_rebased_commit_mints(world):
    """A stale-base correction is refused (409, head unchanged); rebasing onto
    the current head and reapplying is accepted and mints a new version."""
    c, wid, eid = world
    head = c.get(f"/api/worlds/{wid}").json()["current_version_id"]

    r1 = _commit(c, wid, {"entity_id": eid, "changes": {"name": "First"}})
    assert r1.status_code == 200, r1.text
    v1 = r1.json()["version_id"]

    # still naming the old head: stale, refused, nothing minted
    stale = c.post(f"/api/worlds/{wid}/commit", json={
        "entity_id": eid, "changes": {"name": "Against old head"},
        "parent_version_id": head,
    })
    assert stale.status_code == 409, stale.text
    assert v1 in stale.json()["detail"]
    assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == v1
    assert len(_versions(c, wid)) == 2   # base + v1 only

    # rebased onto the current head: accepted, mints v2
    r2 = c.post(f"/api/worlds/{wid}/commit", json={
        "entity_id": eid, "changes": {"name": "Against current head"},
        "parent_version_id": v1,
    })
    assert r2.status_code == 200, r2.text
    v2 = r2.json()["version_id"]
    assert v2 != v1
    assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == v2
    assert len(_versions(c, wid)) == 3   # base + v1 + v2


def test_failed_commit_leaves_head_and_version_count_unchanged(world):
    """A correction that fails validation (422) moves neither HEAD nor the
    version list: no partially applied version is persisted. The stored world
    also remains parseable JSON (no literal NaN leaked into the file)."""
    c, wid, eid = world
    before_head = _head(c, wid)
    before_count = len(_versions(c, wid))

    r = _commit(c, wid, {"entity_id": eid, "changes": {"transform": {"foo": 1}}})
    assert r.status_code == 422, r.text
    assert _head(c, wid) == before_head
    assert len(_versions(c, wid)) == before_count

    # a string coordinate is likewise refused without touching HEAD or the
    # version list
    r = _commit(
        c, wid,
        {"entity_id": eid, "changes": {"transform": {"position": {"x": "a", "y": 0, "z": 0},
                                                      "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}}}},
    )
    assert r.status_code == 422, r.text
    assert _head(c, wid) == before_head
    assert len(_versions(c, wid)) == before_count

    # the stored world still round-trips as valid JSON
    json.loads(c.get(f"/api/worlds/{wid}/worldir").text, parse_constant=lambda t: pytest.fail(f"stored {t}"))

