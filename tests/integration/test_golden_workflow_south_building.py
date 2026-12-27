"""The golden end-to-end test of BUILD_SPEC section 24 §5, on the South Building photographs.

The API and its worker run in their own process (tests/integration/stage_server.py, no freeze boundary) on a free
local port. "Restart" means that process is killed and a new one is started over the same storage, so nothing held
in memory can carry the result across. Nothing is mocked.

Steps 1-14 of §5 are marked below. Step 8 ("opens it in Reality Studio") is checked at the HTTP routes the Studio
reads; no browser is driven here.

The job status is asserted LAST. A degraded ("partial") reconstruction still has to persist, correct, reload and
compare without losing data, and a status failure must not hide whether those steps work.

Run:  python -m pytest -q tests/integration/test_golden_workflow_south_building.py
"""

from __future__ import annotations

import hashlib
import math

import pytest

from tests.integration.test_progressive_product_journey import _OK, _WHY, IMGS, SIX, _ply_vertices
from tests.integration.test_release_gate import (
    _assert_canonical,
    _digest,
    _independent_point_count,
    _stored_world,
    _versions,
    _watch_job,
)
from tests.integration.test_reliability_journey import _StageServer

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytestmark = [
    pytest.mark.slow,
    pytest.mark.e2e,
    pytest.mark.skipif(len(IMGS) < 25, reason="BLOCKED: South Building dataset not present"),
    pytest.mark.skipif(not _OK, reason=f"BLOCKED: real engines required ({_WHY})"),
]

NEW_NAME = "Corrected facade"


def _differences(a, b, path: tuple = ()) -> list[tuple]:
    """Every path at which two JSON documents differ (a missing key is a difference at that key)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[tuple] = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((*path, k))
            else:
                out += _differences(a[k], b[k], (*path, k))
        return out
    return [] if a == b else [path]


def _snapshot(http, root, wid: str, version: str) -> dict:
    """Everything a user can read back about one version."""
    q = {"version": version}
    world = http.get(f"/api/worlds/{wid}/worldir", params=q)
    assert world.status_code == 200, world.text
    points = http.get(f"/api/worlds/{wid}/points", params=q)
    assert points.status_code == 200, points.text
    cameras = http.get(f"/api/worlds/{wid}/cameras", params=q)
    assert cameras.status_code == 200, cameras.text
    provenance = {}
    for eid in sorted(world.json()["entities"]):
        r = http.get(f"/api/worlds/{wid}/entities/{eid}/provenance", params=q)
        assert r.status_code == 200, (eid, r.text)
        body = r.json()
        provenance[eid] = (body["trace_level"], sorted(e["evidence_id"] for e in body["evidence"]))
    assert world.json() == _stored_world(root, version), "/worldir differs from what is on disk"
    return {"world": world.json(), "points_sha256": hashlib.sha256(points.content).hexdigest(),
            "points": _ply_vertices(points.content), "cameras": cameras.json()["cameras"], "provenance": provenance}


def _assert_evidence_intact(http, uploaded: dict[str, bytes]) -> None:
    """``uploaded`` maps evidence id -> the bytes that were sent."""
    for ev_id, raw in uploaded.items():
        ev = http.get(f"/api/evidence/{ev_id}")
        assert ev.status_code == 200, ev.text
        assert ev.json()["checksum"] == hashlib.sha256(raw).hexdigest()
        art = http.get(f"/api/evidence/{ev_id}/artifact")
        assert art.status_code == 200 and art.content == raw, f"evidence {ev_id} bytes changed or lost"


def test_golden_workflow_upload_reconstruct_correct_restart_compare(tmp_path):
    root = tmp_path
    inputs = {p.name: p.read_bytes() for p in SIX}

    server = _StageServer(root)
    try:
        http = server.http
        # 1-2. upload real photographs; a reconstruction job is created
        r = http.post("/api/reconstructions",
                      files=[("files", (name, raw, "image/jpeg")) for name, raw in inputs.items()])
        assert r.status_code == 202, r.text
        body = r.json()
        wid = body["world_id"]
        assert not body["rejected"] and len(body["evidence"]) == len(inputs)
        uploaded = {item["id"]: inputs[http.get(f"/api/evidence/{item['id']}").json()["name"]]
                    for item in body["evidence"]}
        assert len(uploaded) == len(inputs)
        _assert_evidence_intact(http, uploaded)

        # 3. the real pipeline runs
        job, seen = _watch_job(http, body["job_id"])
        assert job["status"] in ("succeeded", "partial"), (job["status"], job.get("error"), seen)
        payload = job["payload"]
        assert payload["adopted"] is True and payload["validated"] is True, payload
        v1 = payload["version_id"]
        model = http.get(f"/api/worlds/{wid}/status").json()["model"]
        assert model["level"] >= 2 and model["images_registered"] >= 4, model["attempts"]

        # 4-7. geometry, evidence + provenance, a valid WorldIR, persisted
        assert http.get(f"/api/worlds/{wid}").json()["current_version_id"] == v1
        assert [(v["id"], v["parent_version_id"]) for v in _versions(http, wid)] == [(v1, None)]
        first = _snapshot(http, root, wid, v1)
        _assert_canonical(first["world"], set(uploaded))
        assert first["points"] > 0 and first["points"] == _independent_point_count(root, first["world"])
        assert len(first["cameras"]) == model["images_registered"]
        for cam in first["cameras"]:
            assert cam["evidence_id"] in uploaded
            assert all(math.isfinite(x) for x in (*cam["position_m"], *cam["rotation_wxyz"]))
        for eid, (level, evidence_ids) in first["provenance"].items():
            assert set(evidence_ids) <= set(uploaded), (eid, evidence_ids)
            if first["world"]["entities"][eid]["provenance"] == "RECONSTRUCTED":
                assert level != "none" and evidence_ids, f"{eid} is RECONSTRUCTED but traces to no photograph"

        # 8-10. open (the routes the Studio reads), correct one thing the viewport draws, save a new version.
        # Not necessarily a wall: an outdoor scene gets no room layout (BUILD_SPEC S.1).
        drawable = sorted(eid for eid, e in first["world"]["entities"].items() if e["geometry_ids"])
        assert drawable, {e["type"] for e in first["world"]["entities"].values()}
        target = drawable[0]
        old_name = first["world"]["entities"][target]["name"]
        res = http.post(f"/api/worlds/{wid}/commit", json={
            "entity_id": target, "changes": {"name": NEW_NAME}, "parent_version_id": v1,
            "commit_message": "golden workflow correction"})
        assert res.status_code == 200, res.text
        v2 = res.json()["version_id"]
        assert v2 != v1 and res.json()["changed_fields"] == ["name"]
        second = _snapshot(http, root, wid, v2)
    finally:
        server.kill()

    # 11. restart: a new process over the same storage
    server = _StageServer(root)
    try:
        http = server.http
        # 12. reopen the saved version
        assert http.get(f"/api/worlds/{wid}").json()["current_version_id"] == v2
        assert [(v["id"], v["parent_version_id"], v["is_current"]) for v in _versions(http, wid)] == [
            (v2, v1, True), (v1, None, False)]
        first_after = _snapshot(http, root, wid, v1)
        second_after = _snapshot(http, root, wid, v2)

        # 13. compare the original and the corrected version
        diff = http.get(f"/api/worlds/{wid}/diff", params={"base": v1, "head": v2})
        assert diff.status_code == 200, diff.text
        diff = diff.json()
        assert [(x["entity_id"], x["kind"]) for x in diff["entity_diffs"]] == [(target, "modified")]
        assert [(c["field"], c["old"], c["new"]) for c in diff["entity_diffs"][0]["changes"]] == [
            ("name", old_name, NEW_NAME)]
        assert diff["geometry_diffs"] == []

        # 14. nothing was silently lost or changed
        assert _digest(first_after) == _digest(first), "V1 changed across the correction and restart"
        assert _digest(second_after) == _digest(second), "V2 did not survive the restart unchanged"
        allowed = {("entities", target, "name"), ("metadata", "correction_log"), ("modified_at",)}
        changed = set(_differences(first["world"], second["world"]))
        assert ("entities", target, "name") in changed
        assert changed <= allowed, f"V2 differs from V1 beyond the correction: {sorted(changed - allowed)}"
        for key in ("points_sha256", "points", "cameras", "provenance"):
            assert second_after[key] == first_after[key], f"{key} differs between V1 and V2"
        assert set(uploaded) >= {u["evidence_id"] for u in second["world"]["metadata"]["evidence"]["used"]}
        _assert_evidence_intact(http, uploaded)
        kept = http.get(f"/api/jobs/{body['job_id']}").json()
        assert (kept["status"], kept["payload"]["version_id"]) == (job["status"], v1)
    finally:
        server.kill()

    # asserted last, see the module docstring
    if job["status"] == "partial":
        assert payload["degraded"], "a partial job must say why"
    assert job["status"] == "succeeded", (job["status"], job.get("error"), payload.get("degraded") or payload)
