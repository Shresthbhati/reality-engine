"""Adoption evidence + commit safety, end to end through the API with the real registration solver.

The server owns the evidence: a proposal is measured from the persisted point clouds of the session's finished
reconstruction and of the target HEAD, stored content-addressed, and bound to (source session, source reconstruction
version, target world, target HEAD). Request bodies cannot supply or influence any of it.
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta

import numpy as np
import pytest

from tests.adoption_registration_scene import apply, mat, room, rot
from tests.test_reconstruction_lifecycle_semantics import _setup, client  # noqa: F401
from world_ir.geometry_data import PointCloudData
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3
from world_ir.world_v1 import WorldIR

TRUTH = mat(rot(0.3, 0.0), [0.8, -0.5, 0.2])  # session frame -> target frame
INV = np.linalg.inv(TRUTH)
HEAD_PTS = room(1, 4000)  # target HEAD cloud
SESSION_PTS = apply(room(2, 4000), INV)  # the same room seen by the second session, in ITS frame


def _wall(eid: str, pos, geometry_ids=()) -> Entity:
    x, y, z = (float(v) for v in pos)
    return Entity(id=eid, type=EntityType.WALL, name=eid, transform={"position": {"x": x, "y": y, "z": z}},
                  custom_properties={"length_m": 4.0, "position": [x, y, z]}, geometry_ids=list(geometry_ids))


def _ply(points: np.ndarray) -> bytes:
    import apps.api.jobs as jobrunner
    return jobrunner._render_points_ply(points.tolist())


def _commit(world_id: str, mutate, *, points: np.ndarray | None = None, parent_from_head: bool = True) -> str:
    """Commit a new version of `world_id` built by `mutate(world)`; optionally with a persisted point cloud."""
    import apps.api.worldstore_service as ws
    from apps.api.db import get_sessionmaker
    from apps.api.models import World

    async def go() -> str:
        async with get_sessionmaker()() as db:
            head = (await db.get(World, world_id)).current_version_id if parent_from_head else None
            world = ws.get_store().load_version(head) if head else WorldIR(id=world_id)
            mutate(world)
            row = await ws.commit_version(db, world_id=world_id, world=world, parent=head,
                                          points=_ply(points) if points is not None else None)
            return row.id

    return asyncio.run(go())


def _target(client, tmp_path, monkeypatch, *, points=HEAD_PTS, entities=()) -> str:  # noqa: F811
    _, wid = _setup(client, tmp_path, monkeypatch)
    _commit(wid, lambda w: [w.entities.__setitem__(e.id, e) for e in entities], points=points)
    return wid


def _finished_job(session_id: str, version_id: str | None, *, adopted: bool = True, minutes: int = 0) -> str:
    import apps.api.jobs as jobrunner
    from apps.api.db import get_sessionmaker
    from apps.api.models import Job, utcnow

    job_id = f"job_{abs(hash((session_id, version_id, minutes))) % 10**10:010d}"

    async def go() -> None:
        async with get_sessionmaker()() as db:
            db.add(Job(id=job_id, type=jobrunner.RECONSTRUCT_SESSION,
                       entity_type="session", entity_id=session_id, status="succeeded",
                       payload={"world_id": "x", "version_id": version_id, "adopted": adopted},
                       created_at=utcnow() + timedelta(minutes=minutes)))
            await db.commit()

    asyncio.run(go())
    return job_id


def second_session(client, *, entities=(), points=SESSION_PTS, geometries=(), finished=True, name="second visit",  # noqa: F811
                   run_blobs=(), pipeline_blobs=()):
    """A second capture session, attached to its own world, whose finished reconstruction version has `entities`
    (in the SESSION frame) and persisted `points`. Returns (session_id, source_world_id, source_version_id)."""
    sid = client.post("/api/sessions", json={"name": name}).json()["id"]
    wb = client.post("/api/worlds", json={"name": f"{name} world"}).json()["id"]
    assert client.post(f"/api/worlds/{wb}/attach/{sid}").status_code == 200

    def build(w: WorldIR) -> None:
        for e in entities:
            w.entities[e.id] = e
        for g in geometries:
            w.geometries[g.id] = g

    vid = _commit(wb, build, points=points, parent_from_head=False)
    if finished:
        job_id = _finished_job(sid, vid)
        if run_blobs:  # payloads production keeps in the RUN's artifact store (<run>/artifacts), not in the WorldStore's
            from apps.api.db import get_sessionmaker
            from apps.api.evidence_world_stage import evidence_root
            from apps.api.models import World
            from world_ir.artifact_store import FileArtifactStore

            async def team() -> str | None:
                async with get_sessionmaker()() as db:
                    return (await db.get(World, wb)).team_id

            run_store = FileArtifactStore(evidence_root(asyncio.run(team()), wb, job_id) / "artifacts")
            for blob in run_blobs:
                run_store.put(blob)
    if pipeline_blobs:  # where the production reconstruction job actually writes geometry payloads (apps/api/jobs.py)
        import apps.api.worldstore_service as _ws
        from world_ir.artifact_store import FileArtifactStore
        pipe = FileArtifactStore(_ws.worldstore_root() / "pipeline-artifacts")
        for blob in pipeline_blobs:
            pipe.put(blob)
    return sid, wb, vid


def _head(client, wid) -> str:  # noqa: F811
    return client.get(f"/api/worlds/{wid}").json()["current_version_id"]


def _s(pos):  # a target-frame position expressed in the session frame
    return (INV @ np.array([*pos, 1.0]))[:3]


def _propose(client, wid, sid, **kw):  # noqa: F811
    return client.post(f"/api/worlds/{wid}/adoptions", json={"session_id": sid, **kw})


# --------------------------------------------------------------------- client-supplied metrics never count


@pytest.mark.parametrize("field,value", [("overlap_ratio", 0.99), ("feature_inlier_ratio", 0.99), ("scale_factor", 1.0),
                                         ("candidate_world", {"entities": {}})])
def test_request_supplied_metrics_or_candidate_are_rejected(client, tmp_path, monkeypatch, field, value):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    res = _propose(client, wid, sid, **{field: value})
    assert res.status_code == 422, res.text
    assert field in res.text


def test_measured_overlap_and_scale_but_unmeasured_features_means_unknown_non_automatic(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    res = _propose(client, wid, sid, min_confidence=0.0)
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["alignment_tier"] == "UNKNOWN" and out["alignment_confidence"] is None and out["automatic"] is False
    reg = out["registration"]
    assert reg["feature_inlier_ratio"] is None, "never invented"
    assert reg["overlap_ratio"] > 0.9 and abs(reg["scale_factor"] - 1.0) < 0.05
    assert reg["source"]["session_id"] == sid


# ---------------------------------------------------------------- missing / unresolved / unusable evidence


def test_session_without_finished_reconstruction_fails_closed(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", (1, 1, 1))], finished=False)
    res = _propose(client, wid, sid)
    assert res.status_code == 409 and "no persisted reconstruction" in res.json()["detail"]
    import apps.api.worldstore_service as ws
    assert not list((ws.worldstore_root() / "adoption-proposals").glob("*.json")), "nothing persisted on refusal"
    ev = ws.worldstore_root() / "registration-evidence"
    assert not ev.exists() or not any(ev.rglob("*.json"))


def test_unknown_session_fails_closed(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    assert _propose(client, wid, "ses_never_existed").status_code == 409


def test_target_head_without_points_cannot_be_measured(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, points=None)
    sid, *_ = second_session(client, entities=[_wall("w_new", (1, 1, 1))])
    res = _propose(client, wid, sid)
    assert res.status_code == 422 and "target HEAD" in res.json()["detail"]


def test_source_without_points_cannot_be_measured(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", (1, 1, 1))], points=None)
    res = _propose(client, wid, sid)
    assert res.status_code == 422 and "source reconstruction" in res.json()["detail"]


def test_unresolvable_registration_is_refused(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    far = SESSION_PTS + np.array([5000.0, 0.0, 0.0])  # no shared structure: the solver refuses
    sid, *_ = second_session(client, entities=[_wall("w_new", (1, 1, 1))], points=far)
    res = _propose(client, wid, sid, min_confidence=0.0)
    assert res.status_code == 422 and "could not be measured" in res.json()["detail"], res.text


def test_session_reconstruction_already_at_head_has_nothing_to_adopt(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid = client.post("/api/sessions", json={"name": "same world"}).json()["id"]
    client.post(f"/api/worlds/{wid}/attach/{sid}")
    _finished_job(sid, _head(client, wid))
    assert _propose(client, wid, sid).status_code == 409


# ----------------------------------------------- measured evidence is stored, bound and retrievable


def test_measured_registration_is_persisted_and_bound_to_the_exact_versions(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, wb, vs = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    head = _head(client, wid)
    out = _propose(client, wid, sid).json()
    assert (out["source_world_id"], out["source_version_id"], out["parent_version_id"]) == (wb, vs, head)

    from apps.api.adoption_registration import evidence_store
    rec = evidence_store().get(wid, vs, head, out["registration_record_id"])  # tamper-checked read
    assert rec is not None and (rec.world_id, rec.source_version_id, rec.target_version_id) == (wid, vs, head)
    m = rec.measurement
    assert m["source"]["session_id"] == sid and m["source"]["world_version_id"] == vs and m["target"]["world_version_id"] == head
    assert np.asarray(m["transform"])[:3, 3] == pytest.approx(TRUTH[:3, 3], abs=0.2)  # the real solver recovered the truth
    assert evidence_store().latest_for_pair(wid, vs, head).record_id == rec.record_id
    assert evidence_store().latest_for_pair("wld_other", vs, head) is None, "evidence is scoped to the target world"


def _with_scale(monkeypatch, value):
    """Make the real measurement report a given Sim(3) scale (None = unmeasured), everything else untouched."""
    import dataclasses

    import apps.api.adoption_registration as areg
    from adoption.registration.measures import ScaleEstimate

    real = areg.measure_and_store

    def wrapped(*a, **k):
        m, rec = real(*a, **k)
        return dataclasses.replace(m, scale=ScaleEstimate(value, 0.01, 0.01, 100, 5.0, None if value else "not measured")), rec

    monkeypatch.setattr(areg, "measure_and_store", wrapped)


def test_inconsistent_scale_measurement_is_refused_not_applied(client, tmp_path, monkeypatch):  # noqa: F811
    """Real run 49313294633 measured a Sim(3) scale of 1.308 and the rigid adoption went ahead (31% mis-scaled). Since #507 a measured scale is
    APPLIED as a similarity -- but only when the refined transform and the measured scale agree. Here the reported scale (1.308) contradicts the
    refined pose (~1.0): that is an inconsistent measurement, so nothing is adopted and nothing is guessed."""
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    _with_scale(monkeypatch, 1.308)
    res = _propose(client, wid, sid, min_confidence=0.0)
    assert res.status_code == 422, res.text
    d = res.json()["detail"]
    assert "disagrees with the measured scale 1.3080" in d and "Evidence record" in d
    import apps.api.worldstore_service as ws
    assert not list((ws.worldstore_root() / "adoption-proposals").glob("*.json")), "no proposal on an inconsistent scale measurement"


def test_a_scale_that_is_measured_but_too_uncertain_is_refused(client, tmp_path, monkeypatch):  # noqa: F811
    import dataclasses

    import apps.api.adoption_registration as areg
    from adoption.registration.measures import ScaleEstimate

    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    real = areg.measure_and_store

    def loose(*a, **k):
        m, rec = real(*a, **k)
        return dataclasses.replace(m, scale=ScaleEstimate(1.308, 0.5, 0.5, 100, 5.0)), rec

    monkeypatch.setattr(areg, "measure_and_store", loose)
    res = _propose(client, wid, sid, min_confidence=0.0)
    assert res.status_code == 422 and "too uncertain to apply" in res.json()["detail"]


def test_scale_within_tolerance_or_unmeasured_is_not_refused(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    _with_scale(monkeypatch, 1.01)  # inside the 2% contract tolerance
    assert _propose(client, wid, sid).status_code == 200


def test_reproposing_the_same_state_is_idempotent(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    a, b = _propose(client, wid, sid).json(), _propose(client, wid, sid).json()
    assert a["adoption_id"] == b["adoption_id"] and a["registration_record_id"] == b["registration_record_id"]


# ------------------------------------------- candidate entities and geometry come from the source, re-framed


def _source_geometry():
    import apps.api.worldstore_service as ws
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]) + _s((4, 4, 1))
    uri, digest = ws.get_store().artifacts.put(PointCloudData(points=tuple(map(tuple, pts.tolist()))).to_bytes())
    g = Geometry(id="geom-w_new", type=GeometryType.POINTCLOUD, vertex_count=4, data_uri=uri, data_hash=digest,
                 bounds_min=Vector3(*pts.min(axis=0)), bounds_max=Vector3(*pts.max(axis=0)))
    return g, pts


def test_candidate_entities_and_geometry_are_the_sessions_and_reframed_consistently(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("w1", (0.5, 0.5, 1.3))])
    g, pts = _source_geometry()
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((4, 4, 1)), geometry_ids=[g.id])], geometries=[g])
    out = _propose(client, wid, sid).json()
    assert out["change_set"]["new"] == ["w_new"]

    import apps.api.worldstore_service as ws
    stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{out['adoption_id']}.json").read_text("utf-8"))
    cand = stored["candidate_world"]
    pos = cand["entities"]["w_new"]["transform"]["position"]
    assert (pos["x"], pos["y"], pos["z"]) == pytest.approx((4, 4, 1), abs=0.2)  # session-frame position -> target frame
    cg = cand["geometries"]["geom-w_new"]
    assert cg["data_hash"] != g.data_hash, "the point cloud artifact was rewritten, not just relabelled"
    new_pts = np.array(PointCloudData.from_bytes(ws.get_store().artifacts.get(cg["data_uri"])).points)
    assert new_pts == pytest.approx(pts @ TRUTH[:3, :3].T + TRUTH[:3, 3], abs=0.2)
    bmin = np.array([cg["bounds_min"]["x"], cg["bounds_min"]["y"], cg["bounds_min"]["z"]])
    assert bmin == pytest.approx(new_pts.min(axis=0), abs=1e-6)
    assert "w1" not in cand["entities"], "HEAD's own entities are not part of the session's candidate"


def _pc_geometry(pts: np.ndarray, store_uri_only: bool):
    """A point-cloud geometry whose payload is NOT written to the WorldStore (store_uri_only): the uri is computed from content only."""
    import hashlib

    from world_ir.artifact_store import FileArtifactStore

    blob = PointCloudData(points=tuple(map(tuple, pts.tolist()))).to_bytes()
    uri = FileArtifactStore("unused-never-written").uri_for(hashlib.sha256(blob).hexdigest())
    g = Geometry(id="geom-run", type=GeometryType.POINTCLOUD, vertex_count=len(pts), data_uri=uri, data_hash=hashlib.sha256(blob).hexdigest(),
                 bounds_min=Vector3(*pts.min(axis=0)), bounds_max=Vector3(*pts.max(axis=0)))
    return g, blob


def test_geometry_payload_that_lives_only_in_the_source_runs_store_is_resolved_and_adopted(client, tmp_path, monkeypatch):  # noqa: F811
    """Production writes meshes / point clouds to <run>/artifacts, not to the WorldStore's store (hosted run 49307926700: reading
    only the WorldStore raised ArtifactNotFoundError -> 500). The payload must be found there, re-framed, and written to the
    TARGET WorldStore's store so the adopted world does not depend on the source run's directory."""
    import apps.api.worldstore_service as ws

    wid = _target(client, tmp_path, monkeypatch)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]) + _s((4, 4, 1))
    g, blob = _pc_geometry(pts, store_uri_only=True)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((4, 4, 1)), geometry_ids=[g.id])], geometries=[g], run_blobs=[blob])
    assert not ws.get_store().artifacts.has(g.data_hash), "precondition: the payload is NOT in the WorldStore's store"
    res = _propose(client, wid, sid)
    assert res.status_code == 200, res.text
    stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{res.json()['adoption_id']}.json").read_text("utf-8"))
    cg = stored["candidate_world"]["geometries"]["geom-run"]
    assert cg["data_hash"] != g.data_hash and ws.get_store().artifacts.has(cg["data_hash"])
    new_pts = np.array(PointCloudData.from_bytes(ws.get_store().artifacts.get(cg["data_uri"])).points)
    M = np.asarray(res.json()["registration"]["transform"])
    assert new_pts == pytest.approx(pts @ M[:3, :3].T + M[:3, 3], abs=1e-6)


def test_geometry_payload_in_the_production_pipeline_artifact_store_is_resolved_and_adopted(client, tmp_path, monkeypatch):  # noqa: F811
    """The reconstruction job writes geometry payloads to <worldstore>/pipeline-artifacts (hosted run 49311022498: four structural-plane
    walls were refused because that store was not consulted). Same contract as the run-store case."""
    import apps.api.worldstore_service as ws

    wid = _target(client, tmp_path, monkeypatch)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]) + _s((4, 4, 1))
    g, blob = _pc_geometry(pts, store_uri_only=True)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((4, 4, 1)), geometry_ids=[g.id])], geometries=[g], pipeline_blobs=[blob])
    assert not ws.get_store().artifacts.has(g.data_hash)
    res = _propose(client, wid, sid)
    assert res.status_code == 200, res.text
    stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{res.json()['adoption_id']}.json").read_text("utf-8"))
    cg = stored["candidate_world"]["geometries"]["geom-run"]
    assert ws.get_store().artifacts.has(cg["data_hash"]), "the re-framed payload must be written to the TARGET WorldStore's store"


def test_geometry_payload_present_in_no_store_is_a_clean_409_not_a_500(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]) + _s((4, 4, 1))
    g, _blob = _pc_geometry(pts, store_uri_only=True)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((4, 4, 1)), geometry_ids=[g.id])], geometries=[g])  # no run_blobs
    res = _propose(client, wid, sid)
    assert res.status_code == 409 and "not in any artifact store" in res.json()["detail"], res.text
    import apps.api.worldstore_service as ws
    assert not list((ws.worldstore_root() / "adoption-proposals").glob("*.json"))


def test_bounds_only_geometry_is_reframed_as_a_recorded_enclosing_box(client, tmp_path, monkeypatch):  # noqa: F811
    """A bounds-only extent (plane / ROI) cannot be rotated exactly; it becomes the ENCLOSING axis-aligned box of the rotated
    corners, and the geometry says so (quality_metrics.bounds_reframing.tight == False) instead of passing it off as tight."""
    wid = _target(client, tmp_path, monkeypatch)
    plane = Geometry(id="geom-p", type=GeometryType.PLANE, bounds_min=Vector3(0, 0, 0), bounds_max=Vector3(1, 1, 0))
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1)), geometry_ids=["geom-p"])], geometries=[plane])
    res = _propose(client, wid, sid)
    assert res.status_code == 200, res.text
    import apps.api.worldstore_service as ws
    stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{res.json()['adoption_id']}.json").read_text("utf-8"))
    g = stored["candidate_world"]["geometries"]["geom-p"]
    M = np.asarray(res.json()["registration"]["transform"])  # the MEASURED transform that was applied (not the constructed truth)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0,)]) @ M[:3, :3].T + M[:3, 3]
    assert [g["bounds_min"][a] for a in "xyz"] == pytest.approx(corners.min(axis=0).tolist(), abs=1e-6)
    assert [g["bounds_max"][a] for a in "xyz"] == pytest.approx(corners.max(axis=0).tolist(), abs=1e-6)
    assert g["quality_metrics"]["bounds_reframing"]["tight"] is False


# ----------------------------------------------------------------------------------------- commit safety


def test_unknown_alignment_needs_explicit_acceptance_then_adopts_entities_and_geometry(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("w1", (0.5, 0.5, 1.3))])
    g, _ = _source_geometry()
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((4, 4, 1)), geometry_ids=[g.id])], geometries=[g])
    out = _propose(client, wid, sid).json()
    aid, v1 = out["adoption_id"], _head(client, wid)

    refused = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit")
    assert refused.status_code == 409 and "UNKNOWN" in refused.json()["detail"]
    assert _head(client, wid) == v1 and client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["status"] == "PROPOSED"

    ok = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={"accept_unverified_alignment": True})
    assert ok.status_code == 200, ok.text
    assert ok.json()["registration_record_id"] == out["registration_record_id"] and ok.json()["stats"]["geometries"] == 1
    wir = client.get(f"/api/worlds/{wid}/worldir").json()
    assert "w_new" in wir["entities"] and "geom-w_new" in wir["geometries"] and "w1" in wir["entities"]

    import apps.api.worldstore_service as ws
    audit = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{aid}.json").read_text("utf-8"))["audit"]
    assert [a["event"] for a in audit] == ["proposed", "committed"] and audit[-1]["accepted_unverified_alignment"] is True


def test_stale_proposal_cannot_be_committed_after_a_later_correction(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("w1", (0.0, 0.0, 1.3))])
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((7, 3, 1.3)))])
    v1 = _head(client, wid)
    prop = _propose(client, wid, sid)
    assert prop.status_code == 200, prop.text
    aid = prop.json()["adoption_id"]
    assert prop.json()["parent_version_id"] == v1

    fix = client.post(f"/api/worlds/{wid}/commands", json={
        "command_type": "move", "entity_id": "w1", "params": {"position": [2.0, 0.0, 1.3]}, "description": "later correction"})
    assert fix.status_code == 201, fix.text
    v2 = _head(client, wid)
    assert v2 != v1

    res = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={"accept_unverified_alignment": True})
    assert res.status_code == 409 and "stale" in res.json()["detail"], res.text
    assert _head(client, wid) == v2, "HEAD must not move"
    ents = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    assert ents["w1"]["transform"]["position"]["x"] == 2.0, "the later correction must be intact"
    assert "w_new" not in ents, "the stale proposal must not have been merged"
    assert client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["status"] == "PROPOSED"
    import apps.api.worldstore_service as ws
    events = [a["event"] for a in json.loads((ws.worldstore_root() / "adoption-proposals" / f"{aid}.json").read_text("utf-8"))["audit"]]
    assert "committed" not in events


def test_proposal_is_stale_when_the_source_reconstruction_is_superseded(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, wb, _ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    aid = _propose(client, wid, sid).json()["adoption_id"]
    # the session is re-reconstructed: a newer finished version replaces the one the proposal was built from
    v_new = _commit(wb, lambda w: w.entities.__setitem__("w_other", _wall("w_other", (1, 1, 1))), points=SESSION_PTS)
    _finished_job(sid, v_new, minutes=5)
    before = _head(client, wid)
    res = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={"accept_unverified_alignment": True})
    assert res.status_code == 409 and "reconstruction" in res.json()["detail"] and _head(client, wid) == before
    assert client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["status"] == "PROPOSED"


def test_tampered_registration_evidence_blocks_commit(client, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    out = _propose(client, wid, sid).json()
    from apps.api.adoption_registration import evidence_store
    path = next(evidence_store()._root.rglob(f"{out['registration_record_id']}.json"))
    path.write_text(path.read_text("utf-8").replace('"status":"measured"', '"status":"forged"'), encoding="utf-8")
    res = client.post(f"/api/worlds/{wid}/adoptions/{out['adoption_id']}/commit", json={"accept_unverified_alignment": True})
    assert res.status_code == 409 and "evidence" in res.json()["detail"]


def test_a_commit_that_adopts_nothing_is_refused_not_reported_adopted(client, tmp_path, monkeypatch):  # noqa: F811
    """When every candidate entity is CONFLICTING and kept as the existing state, the commit used to mint a new
    version identical to HEAD and report ADOPTED with all-zero stats. It must refuse instead: HEAD unchanged,
    proposal still PROPOSED (so the user can resolve the conflicts and retry)."""
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("w_same", (0.0, 0.0, 1.3))])
    sid, *_ = second_session(client, entities=[_wall("w_same", _s((0.10, 0.0, 1.3)))])  # ambiguous band: same id, 10 cm off
    prop = _propose(client, wid, sid).json()
    assert prop["change_set"]["conflicting"] == ["w_same"], prop["change_set"]
    head = _head(client, wid)
    res = client.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit", json={"accept_unverified_alignment": True})
    assert res.status_code == 409 and "would change nothing" in res.json()["detail"], res.text
    assert _head(client, wid) == head, "a no-op adoption must not move HEAD"
    import apps.api.worldstore_service as ws
    stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
    assert stored["status"] == "PROPOSED" and "committed_version_id" not in stored


def test_commit_claims_the_parent_atomically(client, tmp_path, monkeypatch):  # noqa: F811
    """The HEAD move is claimed against the proposal's parent (expect_parent), and losing that race is a 409 that
    leaves the proposal unadopted. (The conditional-UPDATE semantics are covered by test_adoption_transaction.)"""
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_new", _s((3, 3, 1.3)))])
    prop = _propose(client, wid, sid).json()
    aid, parent = prop["adoption_id"], prop["parent_version_id"]

    import apps.api.worldstore_service as ws
    seen: dict = {}

    async def lose_the_race(*_a, **kw):
        seen.update(kw)
        raise ws.ConcurrentModificationError(expected_parent=kw["expect_parent"], current_head="v-someone-else", orphan_version_id="v-orphan")

    monkeypatch.setattr(ws, "commit_version", lose_the_race)
    res = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={"accept_unverified_alignment": True})
    assert res.status_code == 409, res.text
    assert seen["expect_parent"] == parent and seen["parent"] == parent
    assert client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["status"] == "PROPOSED"
