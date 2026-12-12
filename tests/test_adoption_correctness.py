"""Adoption correctness: evidence-backed candidate and confidence (G1), stale-safe and race-safe commit (G2).

* No fabricated confidence: a missing overlap / feature-inlier / scale figure is a 422, never a tier.
* The candidate is the caller's WorldIR or the session's own reconstructed world, never an empty stand-in.
* A proposal made at V1 cannot be committed once HEAD moved: 409, HEAD / later corrections untouched, not ADOPTED.
* The HEAD move is one conditional UPDATE (``expect_parent``), so a writer slipping in after the check also gets 409.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from tests.test_reconstruction_lifecycle_semantics import _setup, _wait, client  # noqa: F401
from world_ir.schema_v1 import Entity, EntityType
from world_ir.world_v1 import WorldIR

EVIDENCE = {"scale_factor": 1.0, "overlap_ratio": 0.92, "feature_inlier_ratio": 0.9}


def _reconstruct(client: TestClient, sid: str) -> None:  # noqa: F811
    r = client.post(f"/api/sessions/{sid}/reconstruct")
    assert r.status_code == 200, r.text
    job = _wait(client, r.json()["job_id"])
    assert job["status"] in ("succeeded", "partial"), job


def _head(client: TestClient, wid: str) -> str:  # noqa: F811
    return client.get(f"/api/worlds/{wid}").json()["current_version_id"]


def _cand_with_new_room() -> dict:
    cand = WorldIR(id="cand_extra")
    cand.entities["room_extra_01"] = Entity(
        id="room_extra_01", type=EntityType.ROOM, name="Extra", custom_properties={"floor_area_m2": 9.0}
    )
    return cand.to_dict()


def _propose(client: TestClient, wid: str, sid: str, **body):  # noqa: F811
    return client.post(f"/api/worlds/{wid}/adoptions", json={"session_id": sid, **body})


# ---------------------------------------------------------------------------------------------------- G1: evidence
@pytest.mark.parametrize("drop", ["scale_factor", "overlap_ratio", "feature_inlier_ratio"])
def test_a_missing_registration_figure_is_refused_not_defaulted(client, tmp_path, monkeypatch, drop):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)
    head = _head(client, wid)
    evidence = {k: v for k, v in EVIDENCE.items() if k != drop}

    r = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **evidence)

    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert "evidence missing" in detail and drop in detail
    assert _head(client, wid) == head


def test_no_evidence_at_all_never_yields_a_tier(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)

    r = _propose(client, wid, sid, candidate_world=_cand_with_new_room())

    assert r.status_code == 422
    assert "alignment_tier" not in r.json()


def test_supplied_evidence_is_reported_as_caller_supplied(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)

    r = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **EVIDENCE)

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["candidate_source"] == "caller_supplied" and body["candidate_version_id"] is None
    assert set(body["alignment_evidence"]) == set(EVIDENCE)
    for name, value in EVIDENCE.items():
        assert body["alignment_evidence"][name] == {"value": value, "source": "caller_supplied"}
    again = client.get(f"/api/worlds/{wid}/adoptions/{body['adoption_id']}").json()
    assert again["alignment_evidence"] == body["alignment_evidence"] and again["candidate_source"] == "caller_supplied"


def test_a_candidate_that_is_not_a_worldir_is_refused(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)

    r = _propose(client, wid, sid, candidate_world={"not": "a world"}, **EVIDENCE)

    assert r.status_code == 422 and "WorldIR" in r.json()["detail"]


# ------------------------------------------------------------------------------------- G1: real candidate sourcing
def test_the_candidate_is_the_second_sessions_own_reconstruction(client, tmp_path, monkeypatch):  # noqa: F811
    sid_a, wid_a = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid_a)
    sid_b, wid_b = _setup(client, tmp_path, monkeypatch)  # the second session lives in its own world
    _reconstruct(client, sid_b)
    cand_head = _head(client, wid_b)
    base_head = _head(client, wid_a)

    r = _propose(client, wid_a, sid_b, **EVIDENCE)

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["candidate_source"] == "session_reconstruction"
    assert body["candidate_version_id"] == cand_head
    assert body["parent_version_id"] == base_head
    assert _head(client, wid_a) == base_head  # proposing never moves HEAD


def test_a_session_without_a_reconstruction_is_not_given_an_empty_candidate(client, tmp_path, monkeypatch):  # noqa: F811
    sid_a, wid_a = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid_a)
    sid_b, _ = _setup(client, tmp_path, monkeypatch)  # photos uploaded, never reconstructed: its world has no version

    r = _propose(client, wid_a, sid_b, **EVIDENCE)

    assert r.status_code == 422, r.text
    assert "no reconstructed world version" in r.json()["detail"]


def test_a_session_of_the_target_world_has_no_separate_candidate(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)

    r = _propose(client, wid, sid, **EVIDENCE)

    assert r.status_code == 422 and "already belongs" in r.json()["detail"]


def test_an_unknown_session_without_a_candidate_is_not_found(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)

    r = _propose(client, wid, "ses_does_not_exist", **EVIDENCE)

    assert r.status_code == 404


# ----------------------------------------------------------------------------------------- G2: stale-safe commit
def _correct_an_entity(client: TestClient, wid: str) -> tuple[str, str, str]:  # noqa: F811
    """A user correction on the current version: returns (entity_id, new_name, new_version_id)."""
    v1 = _head(client, wid)
    entities = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    eid = next(iter(entities))
    new_name = "Corrected by user after the proposal"
    r = client.post(
        f"/api/worlds/{wid}/commit",
        json={"entity_id": eid, "changes": {"name": new_name}, "parent_version_id": v1, "commit_message": "rename"},
    )
    assert r.status_code == 200, r.text
    v2 = r.json()["version_id"]
    assert v2 != v1 and _head(client, wid) == v2
    return eid, new_name, v2


def test_a_proposal_made_at_v1_cannot_be_committed_after_a_correction_made_v2(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)
    v1 = _head(client, wid)
    prop = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **EVIDENCE)
    assert prop.status_code == 200, prop.text
    aid = prop.json()["adoption_id"]
    assert prop.json()["parent_version_id"] == v1

    eid, new_name, v2 = _correct_an_entity(client, wid)

    r = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={})

    assert r.status_code == 409, r.text
    assert "stale" in r.json()["detail"] and v1 in r.json()["detail"] and v2 in r.json()["detail"]
    assert _head(client, wid) == v2  # HEAD untouched
    wir = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    assert wir[eid]["name"] == new_name  # the later correction is intact
    assert "room_extra_01" not in wir  # nothing from the stale proposal leaked in
    assert client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["status"] == "PROPOSED"  # never marked ADOPTED


def test_a_fresh_proposal_after_the_correction_still_adopts_and_keeps_it(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)
    eid, new_name, v2 = _correct_an_entity(client, wid)

    prop = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **EVIDENCE)
    assert prop.status_code == 200 and prop.json()["parent_version_id"] == v2
    r = client.post(f"/api/worlds/{wid}/adoptions/{prop.json()['adoption_id']}/commit", json={})

    assert r.status_code == 200, r.text
    assert r.json()["parent_version_id"] == v2 and r.json()["status"] == "ADOPTED"
    wir = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    assert "room_extra_01" in wir and wir[eid]["name"] == new_name


def test_committing_the_same_proposal_twice_adopts_once(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)
    aid = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **EVIDENCE).json()["adoption_id"]

    first = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={})
    head = _head(client, wid)
    second = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={})

    assert first.status_code == 200 and second.status_code == 409
    assert _head(client, wid) == head == first.json()["version_id"]


def test_a_writer_that_slips_in_after_the_check_wins_and_the_adoption_is_refused(client, tmp_path, monkeypatch):  # noqa: F811
    """The race the pre-check cannot see: HEAD moves between the stale-check and the HEAD write. The conditional
    UPDATE (expect_parent) refuses the adoption; the competitor's version is HEAD and the proposal stays PROPOSED."""
    import apps.api.db as db_mod
    import apps.api.worldstore_service as ws_svc

    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)
    v1 = _head(client, wid)
    aid = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **EVIDENCE).json()["adoption_id"]

    real_commit = ws_svc.commit_version
    competitor: dict = {}

    async def racing_commit(db, **kwargs):
        if not competitor:
            rival = ws_svc.get_store().load_version(v1)
            rival.entities["rival_wall"] = Entity(id="rival_wall", type=EntityType.WALL, name="Rival")
            async with db_mod.get_sessionmaker()() as other:
                row = await real_commit(other, world_id=wid, world=rival, parent=v1, expect_parent=v1)
            competitor["version"] = row.id
        return await real_commit(db, **kwargs)

    monkeypatch.setattr(ws_svc, "commit_version", racing_commit)

    r = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={})

    assert r.status_code == 409, r.text
    assert "stale" in r.json()["detail"]
    assert _head(client, wid) == competitor["version"] != v1
    wir = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    assert "rival_wall" in wir and "room_extra_01" not in wir
    assert client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["status"] == "PROPOSED"


def test_two_concurrent_commits_of_one_proposal_cannot_both_adopt(client, tmp_path, monkeypatch):  # noqa: F811
    import httpx

    import apps.api.main as main_mod

    sid, wid = _setup(client, tmp_path, monkeypatch)
    _reconstruct(client, sid)
    v1 = _head(client, wid)
    aid = _propose(client, wid, sid, candidate_world=_cand_with_new_room(), **EVIDENCE).json()["adoption_id"]

    async def go():
        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            return await asyncio.gather(
                ac.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={}),
                ac.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={}),
            )

    a, b = asyncio.run(go())

    codes = sorted([a.status_code, b.status_code])
    assert all(c in (200, 409) for c in codes), codes
    assert codes.count(200) == 1, codes  # exactly one adoption of one proposal
    winner = a if a.status_code == 200 else b
    assert _head(client, wid) == winner.json()["version_id"] != v1
