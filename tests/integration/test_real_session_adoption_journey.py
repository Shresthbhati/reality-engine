"""REAL-SESSION adoption journey: real photographs -> production reconstruction (real COLMAP / MiDaS via the job runner) ->
persisted reconstruction + point cloud -> adoption proposal (measured registration) -> explicit acceptance -> commit ->
restart -> everything still there.

Two sessions photograph the same building (South Building, datasets/south_building): the target world is reconstructed from
IMGS[15:21]; the second session, in its OWN world, from IMGS[17:23] (four views shared). Nothing is seeded: the point clouds,
reconstruction versions, job payloads and entities are exactly what the production path persisted.

This is the proof that tests/test_adoption_safety.py (synthetic, seeded) deliberately is not. It needs the real engines AND
enough free RAM for the production job's memory admission (RE_MEMORY_ADMISSION=enforce, the default): when either is missing
the test SKIPS with the reason -- the capability is then UNVERIFIED, never assumed.

If the real solver cannot register the two COLMAP gauges the proposal is refused (422), which is a legitimate fail-closed
outcome; the test then FAILS with the recorded reason instead of passing, because there is no adoption to verify.
"""

from __future__ import annotations

import json

import pytest

from tests.integration.test_progressive_product_journey import (
    IMGS,
    _post,
    _settle,
    _worldir,
    app_client,
)

pytestmark = [pytest.mark.slow, pytest.mark.e2e, pytest.mark.skipif(len(IMGS) < 25, reason="South Building dataset not present")]

TARGET, SOURCE = IMGS[15:21], IMGS[17:23]
NEED_FREE_MB = 3500  # the production job needs 2500 MB + 768 MB reserve (StageAdmission)


def _engines_and_memory() -> tuple[bool, str]:
    try:
        from perception.availability import report_real_models

        status = {m.name: m.status for m in report_real_models()}
        missing = [n for n in ("colmap", "midas") if status.get(n) != "available"]
        if missing:
            return False, f"unavailable real engines: {missing}"
        import psutil

        free = psutil.virtual_memory().available / 2**20
        if free < NEED_FREE_MB:
            return False, f"only {free:.0f} MB RAM available; the production job's admission needs ~{NEED_FREE_MB} MB"
    except Exception as exc:  # noqa: BLE001
        return False, f"availability probe failed: {exc}"
    return True, ""


_OK, _WHY = _engines_and_memory()


@pytest.mark.skipif(not _OK, reason=f"real production journey cannot run here -- UNVERIFIED ({_WHY})")
def test_real_second_session_is_registered_proposed_and_adopted_across_a_restart(tmp_path):
    import apps.api.worldstore_service as ws
    from apps.api.adoption_registration import evidence_store

    with app_client(tmp_path) as c:
        a = _post(c, TARGET)
        st_a = _settle(c, a["world_id"])
        b = _post(c, SOURCE)
        st_b = _settle(c, b["world_id"])
        for st in (st_a, st_b):
            assert st["has_model"] and st["model"]["level"] >= 2, st["model"]  # real multi-view geometry in both
        wid, sid = a["world_id"], b["session_id"]
        head = c.get(f"/api/worlds/{wid}").json()["current_version_id"]

        res = c.post(f"/api/worlds/{wid}/adoptions", json={"session_id": sid, "min_confidence": 0.0})
        if res.status_code == 422:  # the real solver could not register the two gauges: record why, do not pretend
            pytest.fail("REFUSED (fail-closed, no adoption to verify): " + res.json()["detail"], pytrace=False)
        assert res.status_code == 200, res.text
        prop = res.json()

        # measured evidence: bound to the exact versions, from persisted data, hash-verified on read-back
        assert prop["alignment_tier"] == "UNKNOWN" and prop["alignment_confidence"] is None and prop["automatic"] is False
        assert prop["parent_version_id"] == head and prop["source_world_id"] == b["world_id"]
        reg = prop["registration"]
        assert reg["status"] == "measured" and reg["feature_inlier_ratio"] is None
        assert reg["overlap_ratio"] is not None and reg["scale_factor"] is not None
        rec = evidence_store().get(wid, prop["source_version_id"], head, prop["registration_record_id"])
        assert rec is not None and rec.measurement["source"]["session_id"] == sid

        # the candidate came from the source session's real reconstruction, re-framed by the measured transform
        stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
        source_ents = _worldir(c, b["world_id"], prop["source_version_id"])["entities"]
        assert set(stored["candidate_world"]["entities"]) == set(source_ents)

        # refused without acknowledgement; adopted with it
        assert c.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit").status_code == 409
        done = c.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit", json={"accept_unverified_alignment": True})
        assert done.status_code == 200, done.text
        new_head = done.json()["version_id"]
        before = _worldir(c, wid)
        assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == new_head != head

    # reload from disk (a fresh app over the same database + WorldStore)
    with app_client(tmp_path) as c2:
        assert c2.get(f"/api/worlds/{wid}").json()["current_version_id"] == new_head
        after = _worldir(c2, wid)
        assert after["entities"].keys() == before["entities"].keys()
        audit = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
        assert [x["event"] for x in audit["audit"]] == ["proposed", "committed"] and audit["status"] == "ADOPTED"
        assert audit["audit"][-1]["accepted_unverified_alignment"] is True
        assert evidence_store().get(wid, prop["source_version_id"], head, prop["registration_record_id"]) is not None
