"""REAL-SESSION adoption journey: real photographs -> production reconstruction (real COLMAP / MiDaS via the job runner) ->
persisted reconstruction + point cloud -> adoption proposal (measured registration) -> explicit acceptance -> commit ->
restart -> everything still there.

Two sessions photograph the same building (South Building, datasets/south_building): the target world is reconstructed from
IMGS[15:21]; the second session, in its OWN world, from IMGS[17:23] (four views shared). Nothing is seeded: the point clouds,
reconstruction versions, job payloads and entities are exactly what the production path persisted.

This is the proof that tests/test_adoption_safety.py (synthetic, seeded) deliberately is not. It needs the real engines AND
enough free RAM for the production job's memory admission (RE_MEMORY_ADMISSION=enforce, the default -- never lowered here):
when either is missing the test SKIPS with the reason -- the capability is then UNVERIFIED, never assumed.

If the real solver refuses to register the two sessions the test FAILS with the refusal AND a diagnosis of the solver's
actual inputs (point counts, extents, spacing, scale ratios), because there is no adoption to verify. Set
JOURNEY_ARTIFACT_DIR to collect ``summary.json`` (measured metrics / diagnosis) for the CI run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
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
NEED_FREE_MB = 3300  # the production job needs 2500 MB + 768 MB reserve (StageAdmission)
TOL_M = 1e-6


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


def _artifact(name: str, data: dict) -> None:
    d = os.environ.get("JOURNEY_ARTIFACT_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / name).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _cloud_stats(pts: np.ndarray) -> dict:
    from scipy.spatial import cKDTree

    sample = pts[np.linspace(0, len(pts) - 1, min(len(pts), 20000)).astype(int)]
    d, _ = cKDTree(sample).query(sample, k=2)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return {"n": int(len(pts)), "extent": (hi - lo).tolist(), "diag": float(np.linalg.norm(hi - lo)),
            "centroid": pts.mean(axis=0).tolist(), "median_nn_spacing": float(np.median(d[:, 1]))}


async def _clouds(wid: str, sid: str, source_world_id: str):
    """The two persisted clouds the solver is given (target HEAD's, nearest ancestor with points; source's newest version)."""
    from apps.api import adoption_registration as areg
    from apps.api.db import get_sessionmaker
    from apps.api.models import World, WorldVersion
    from engine.pipeline.stages.artifacts import get_bytes

    async with get_sessionmaker()() as db:
        head = await db.get(WorldVersion, (await db.get(World, wid)).current_version_id)
        recon = await areg.resolve_session_reconstruction(db, sid)
        trow = await areg.nearest_points_version(db, head)
        return (areg.parse_points_ply(get_bytes(trow.points_artifact_uri)),
                areg.parse_points_ply(get_bytes(recon.version.points_artifact_uri)))


def _diagnose_refusal(wid: str, sid: str, source_world_id: str) -> dict:
    import asyncio

    tgt, src = asyncio.run(_clouds(wid, sid, source_world_id))
    ts, ss = _cloud_stats(tgt), _cloud_stats(src)
    return {"target": ts, "source": ss, "diag_ratio_source_over_target": ss["diag"] / ts["diag"],
            "spacing_ratio_source_over_target": ss["median_nn_spacing"] / ts["median_nn_spacing"],
            "note": "two independent COLMAP models are each in their own arbitrary gauge: a ratio far from 1 means a scale "
                    "mismatch the rigid solver cannot absorb"}


@pytest.mark.skipif(not _OK, reason=f"real production journey cannot run here -- UNVERIFIED ({_WHY})")
def test_real_second_session_is_registered_proposed_and_adopted_across_a_restart(tmp_path):
    import apps.api.worldstore_service as ws
    from apps.api.adoption_registration import evidence_store

    summary: dict = {"dataset": "datasets/south_building", "target_images": [p.name for p in TARGET],
                     "source_images": [p.name for p in SOURCE], "shared_images": sorted({p.name for p in TARGET} & {p.name for p in SOURCE})}
    with app_client(tmp_path) as c:
        a = _post(c, TARGET)
        st_a = _settle(c, a["world_id"])
        b = _post(c, SOURCE)
        st_b = _settle(c, b["world_id"])
        summary["reconstruction"] = {"target": {k: st_a["model"].get(k) for k in ("level", "images_used", "images_registered", "scale")},
                                     "source": {k: st_b["model"].get(k) for k in ("level", "images_used", "images_registered", "scale")}}
        for st in (st_a, st_b):
            assert st["has_model"] and st["model"]["level"] >= 2, st["model"]  # real multi-view geometry in both
        wid, sid = a["world_id"], b["session_id"]
        head = c.get(f"/api/worlds/{wid}").json()["current_version_id"]

        res = c.post(f"/api/worlds/{wid}/adoptions", json={"session_id": sid, "min_confidence": 0.0})
        if res.status_code != 200:
            summary["refusal"] = {"status": res.status_code, "detail": res.json().get("detail")}
            try:
                summary["diagnosis"] = _diagnose_refusal(wid, sid, b["world_id"])
            except Exception as exc:  # noqa: BLE001
                summary["diagnosis"] = {"error": repr(exc)}
            _artifact("summary.json", summary)
            pytest.fail(f"NOT ADOPTED ({res.status_code}, fail-closed): {res.json().get('detail')}\n"
                        f"solver inputs: {json.dumps(summary['diagnosis'], default=str)}", pytrace=False)
        prop = res.json()

        # measured evidence: bound to the exact versions, from persisted data, hash-verified on read-back
        assert prop["alignment_tier"] == "UNKNOWN" and prop["alignment_confidence"] is None and prop["automatic"] is False
        assert prop["parent_version_id"] == head and prop["source_world_id"] == b["world_id"]
        reg = prop["registration"]
        assert reg["status"] == "measured" and reg["feature_inlier_ratio"] is None
        assert reg["overlap_ratio"] is not None and reg["scale_factor"] is not None
        rec = evidence_store().get(wid, prop["source_version_id"], head, prop["registration_record_id"])
        assert rec is not None and rec.measurement["source"]["session_id"] == sid
        M = np.asarray(rec.measurement["transform"], dtype=float)
        summary["registration"] = {k: reg[k] for k in ("overlap_ratio", "scale_factor", "geometric_inlier_fraction", "solver_method", "method")}
        summary["registration"]["transform"] = M.tolist()
        summary["registration"]["record_id"] = prop["registration_record_id"]

        # the candidate is the source session's real reconstruction, every position re-framed by the measured transform
        stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
        source_world = _worldir(c, b["world_id"], prop["source_version_id"])
        cand = stored["candidate_world"]
        assert set(cand["entities"]) == set(source_world["entities"]) and cand["entities"]
        checked = 0
        for eid, se in source_world["entities"].items():
            sp = (se.get("transform") or {}).get("position")
            if isinstance(sp, dict):
                exp = (M @ np.array([sp["x"], sp["y"], sp["z"], 1.0]))[:3]
                cp = cand["entities"][eid]["transform"]["position"]
                assert np.array([cp["x"], cp["y"], cp["z"]]) == pytest.approx(exp, abs=1e-6), eid
                checked += 1
        summary["positions_checked"] = checked
        n_geo = 0
        for gid, cg in cand["geometries"].items():
            sg = source_world["geometries"][gid]
            if cg.get("data_uri") and not np.allclose(M, np.eye(4), atol=1e-9):
                assert cg["data_hash"] != sg["data_hash"], f"geometry {gid} was not re-framed"
            n_geo += 1
        summary["geometries"] = n_geo

        # refused without acknowledgement; adopted with it
        assert c.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit").status_code == 409
        done = c.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit", json={"accept_unverified_alignment": True})
        assert done.status_code == 200, done.text
        new_head = done.json()["version_id"]
        before = _worldir(c, wid)
        assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == new_head != head
        summary["commit"] = {"version_id": new_head, "stats": done.json()["stats"]}

    # reload from disk (a fresh app over the same database + WorldStore)
    with app_client(tmp_path) as c2:
        assert c2.get(f"/api/worlds/{wid}").json()["current_version_id"] == new_head
        after = _worldir(c2, wid)
        assert after["entities"].keys() == before["entities"].keys()
        adopted = [e for e in prop["change_set"]["new"] if e in after["entities"]]
        assert adopted, "no new entity from the source session reached the persisted HEAD"
        for eid in adopted:
            e = after["entities"][eid]
            assert e["provenance"] == "RECONSTRUCTED" and e["transform"]["position"] == cand["entities"][eid]["transform"]["position"]
            trace = (e.get("custom_properties") or {}).get("reconstruction") or {}
            assert trace.get("session_id") == sid, "reconstruction provenance must trace to the source session"
        row = c2.get(f"/api/worlds/{wid}/versions").json() if c2.get(f"/api/worlds/{wid}/versions").status_code == 200 else None
        if row is not None:
            versions = row if isinstance(row, list) else row.get("versions", [])
            top = next((v for v in versions if v.get("id") == new_head or v.get("version_id") == new_head), None)
            if top is not None:
                assert sid in (top.get("source_session_ids") or [])
        audit = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
        assert [x["event"] for x in audit["audit"]] == ["proposed", "committed"] and audit["status"] == "ADOPTED"
        assert audit["audit"][-1]["accepted_unverified_alignment"] is True
        assert evidence_store().get(wid, prop["source_version_id"], head, prop["registration_record_id"]) is not None
        summary["after_reload"] = {"head": new_head, "adopted_entities": len(adopted), "audit": [x["event"] for x in audit["audit"]]}
    summary["result"] = "ADOPTED"
    _artifact("summary.json", summary)
