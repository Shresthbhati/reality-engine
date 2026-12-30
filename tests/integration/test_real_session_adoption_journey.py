"""REAL-SESSION adoption journey: real photographs -> production reconstruction (real COLMAP / MiDaS via the job runner) ->
persisted reconstruction + point cloud -> adoption proposal (measured registration) -> explicit acceptance -> commit ->
restart -> everything still there.

Two sessions photograph the same building (South Building, datasets/south_building): the target world is reconstructed from
IMGS[15:21]; the second session, in its OWN world, from IMGS[17:23] (four views shared). Nothing is seeded: the point clouds,
reconstruction versions, job payloads and entities are exactly what the production path persisted.

This is the proof that tests/test_adoption_safety.py (synthetic, seeded) deliberately is not. It needs the real engines AND
enough free RAM for the production job's memory admission (RE_MEMORY_ADMISSION=enforce, the default -- never lowered here):
when either is missing the test SKIPS with the reason -- the capability is then UNVERIFIED, never assumed.

On EVERY exit path (pass, refusal, early stop, exception) a machine-readable report is written to
$JOURNEY_ARTIFACT_DIR/summary.json: dataset identity, engine availability/versions, memory, per-session reconstruction
(level reached, registration counts, production attempts/diagnostics), cloud extents and scale diagnostics, the adoption
outcome / refusal, the measured transform, and the post-restart checks. A run that silently degraded to the single-image
hypothesis FAILS (level < 2) with the production attempts in the message. No source photo is written to the artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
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

pytestmark = [pytest.mark.slow, pytest.mark.e2e, pytest.mark.requires("dataset:south_building"), pytest.mark.skipif(len(IMGS) < 25, reason="South Building dataset not present")]

TARGET, SOURCE = IMGS[15:21], IMGS[17:23]
NEED_FREE_MB = 3300  # the production job needs 2500 MB + 768 MB reserve (StageAdmission)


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


def _write_report(summary: dict) -> None:
    d = os.environ.get("JOURNEY_ARTIFACT_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


def _dataset_identity() -> dict:
    from PIL import Image

    root = TARGET[0].parent.parent
    manifest = root / "MANIFEST.json"
    out: dict = {"dataset": "datasets/south_building", "images_total": len(IMGS),
                 "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
                 "target": [], "source": []}
    for key, paths in (("target", TARGET), ("source", SOURCE)):
        for p in paths:
            with Image.open(p) as im:
                out[key].append({"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size_px": list(im.size)})
    out["shared"] = sorted({p.name for p in TARGET} & {p.name for p in SOURCE})
    return out


def _peak_rss_mb() -> int | None:
    """Process peak RSS in MiB: ``resource`` on POSIX, ``peak_wset`` (or current RSS) via psutil on Windows."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError:
        pass
    try:
        import psutil

        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss) // 2**20)
    except Exception:  # noqa: BLE001
        return None


def _environment() -> dict:
    import psutil

    from perception.availability import report_real_models

    env: dict = {"commit": os.environ.get("GITHUB_SHA"), "python": sys.version.split()[0], "platform": platform.platform(),
                 "ram_total_mb": psutil.virtual_memory().total // 2**20, "ram_available_mb_at_start": psutil.virtual_memory().available // 2**20,
                 "memory_admission": os.environ.get("RE_MEMORY_ADMISSION", "enforce"),
                 "engines": {m.name: {"status": m.status, "reason": m.reason} for m in report_real_models()
                             if m.name in ("colmap", "midas")}}
    try:
        import torch

        env["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        env["torch"] = None
    return env


def _session_report(c, world_id: str) -> dict:
    """What production recorded for this world's reconstruction: model summary, attempts, per-stage diagnostics."""
    st = c.get(f"/api/worlds/{world_id}/status").json()
    rep = c.get(f"/api/worlds/{world_id}/report")
    out: dict = {"state": st.get("state"), "model": st.get("model"), "guidance": st.get("guidance")}
    if rep.status_code == 200:
        r = rep.json()
        out["report"] = {k: r.get(k) for k in ("level", "model_state", "stages", "evidence", "registration_status")}
    return out


def _cloud_stats(pts: np.ndarray) -> dict:
    from scipy.spatial import cKDTree

    sample = pts[np.linspace(0, len(pts) - 1, min(len(pts), 20000)).astype(int)]
    d, _ = cKDTree(sample).query(sample, k=2)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return {"n": int(len(pts)), "extent": (hi - lo).tolist(), "diag": float(np.linalg.norm(hi - lo)),
            "centroid": pts.mean(axis=0).tolist(), "median_nn_spacing": float(np.median(d[:, 1]))}


async def _clouds(wid: str, sid: str):
    """The two persisted clouds the solver is given (target HEAD's, nearest ancestor with points; source's newest version)."""
    from apps.api import adoption_registration as areg
    from apps.api.db import get_sessionmaker
    from apps.api.models import World, WorldVersion
    from engine.pipeline.stages.artifacts import get_bytes

    async with get_sessionmaker()() as db:
        head = await db.get(WorldVersion, (await db.get(World, wid)).current_version_id)
        recon = await areg.resolve_session_reconstruction(db, sid)
        trow = await areg.nearest_points_version(db, head)
        return (areg.parse_points_ply(get_bytes(trow.points_artifact_uri)), areg.parse_points_ply(get_bytes(recon.version.points_artifact_uri)),
                {"target_points_from_version": trow.id, "source_version": recon.version.id})


def _solver_inputs(wid: str, sid: str) -> dict:
    import asyncio

    tgt, src, ids = asyncio.run(_clouds(wid, sid))
    ts, ss = _cloud_stats(tgt), _cloud_stats(src)
    return {"target": ts, "source": ss, "versions": ids, "diag_ratio_source_over_target": ss["diag"] / ts["diag"],
            "spacing_ratio_source_over_target": ss["median_nn_spacing"] / ts["median_nn_spacing"],
            "note": "two independent COLMAP models are each in their own arbitrary gauge: a ratio far from 1 means a scale "
                    "mismatch the rigid solver cannot absorb"}



def _refusal_survey(wid: str, sid: str, head: str, source_version: str) -> dict:
    """On a refusal AFTER measurement: the stored registration metrics, and EVERYTHING the re-framing would refuse (each entity and
    geometry tried on its own), so one run shows every blocker instead of the first."""
    import numpy as np
    from fastapi import HTTPException

    import apps.api.worldstore_service as ws
    from apps.api.adoption_registration import (
        evidence_store,
        reframe_candidate,
        resolve_session_reconstruction,
        source_artifact_store,
    )
    from apps.api.db import get_sessionmaker
    from world_ir.world_v1 import WorldIR

    out: dict = {}
    rec = evidence_store().latest_for_pair(wid, source_version, head)
    if rec is None:
        return {"registration_record": None}
    m = rec.measurement
    out["registration_record"] = {"record_id": rec.record_id, "status": m.get("status"), "solver": m.get("solver"), "overlap": m.get("overlap"),
                                  "overlap_pose": m.get("overlap_pose"), "scale": m.get("scale"),
                                  "geometric_inlier_fraction": m.get("geometric_inlier_fraction"), "transform": m.get("transform")}
    if m.get("transform") is None:
        return out
    M = np.asarray(m["transform"], dtype=float)
    import asyncio

    store = ws.get_store()
    src = store.load_version(source_version)

    async def _recon():
        async with get_sessionmaker()() as db:
            return await resolve_session_reconstruction(db, sid)

    artifacts = source_artifact_store(asyncio.run(_recon()), store)  # the SAME store chain the server resolves payloads through
    blockers: list = []
    for eid in src.entities:
        one = WorldIR.from_dict(src.to_dict())
        one.entities = {eid: one.entities[eid]}
        try:
            reframe_candidate(one, M, artifacts)
        except HTTPException as exc:
            blockers.append({"entity": eid, "type": str(src.entities[eid].type), "reason": exc.detail})
    out["reframe_blockers"] = blockers
    out["entities_total"] = len(src.entities)
    return out

@pytest.mark.skipif(not _OK, reason=f"real production journey cannot run here -- UNVERIFIED ({_WHY})")
def test_real_second_session_is_registered_proposed_and_adopted_across_a_restart(tmp_path):
    import apps.api.worldstore_service as ws
    from apps.api.adoption_registration import evidence_store

    summary: dict = {"result": "INCOMPLETE", "stage_reached": "start", "inputs": _dataset_identity(), "environment": _environment()}
    try:
        # conftest.py defaults pytest runs to RE_MEMORY_ADMISSION=record; this journey must run under the PRODUCTION guard.
        assert os.environ.get("RE_MEMORY_ADMISSION", "enforce").strip().lower() == "enforce", (
            f"the journey must run with memory admission enforced, got {os.environ.get('RE_MEMORY_ADMISSION')!r}")
        with app_client(tmp_path) as c:
            summary["stage_reached"] = "reconstruct_target"
            a = _post(c, TARGET)
            st_a = _settle(c, a["world_id"])
            summary["stage_reached"] = "reconstruct_source"
            b = _post(c, SOURCE)
            st_b = _settle(c, b["world_id"])
            summary["reconstruction"] = {"target": _session_report(c, a["world_id"]), "source": _session_report(c, b["world_id"])}
            summary["memory"] = {"peak_rss_mb": _peak_rss_mb()}
            levels = {"target": st_a["model"]["level"], "source": st_b["model"]["level"]}
            summary["levels"] = levels
            if min(levels.values()) < 2:  # a silent fall back to the single-image hypothesis is a FAILURE, never a pass
                pytest.fail("production did NOT reach multi-view reconstruction (level < 2): levels=" + json.dumps(levels) + " attempts="
                            + json.dumps({k: (v["model"] or {}).get("attempts") for k, v in summary["reconstruction"].items()}, default=str)[:4000],
                            pytrace=False)
            wid, sid = a["world_id"], b["session_id"]
            head = c.get(f"/api/worlds/{wid}").json()["current_version_id"]

            summary["stage_reached"] = "propose"
            res = c.post(f"/api/worlds/{wid}/adoptions", json={"session_id": sid, "min_confidence": 0.0})
            if res.status_code != 200:
                summary["result"] = "REFUSED"
                summary["refusal"] = {"status": res.status_code, "detail": res.json().get("detail")}
                try:
                    summary["solver_inputs"] = _solver_inputs(wid, sid)
                except Exception as exc:  # noqa: BLE001
                    summary["solver_inputs"] = {"error": repr(exc)}
                try:
                    summary["refusal_survey"] = _refusal_survey(wid, sid, head, summary["solver_inputs"]["versions"]["source_version"])
                except Exception as exc:  # noqa: BLE001
                    summary["refusal_survey"] = {"error": repr(exc)}
                pytest.fail(f"NOT ADOPTED ({res.status_code}, fail-closed): {res.json().get('detail')}\n"
                            f"solver inputs: {json.dumps(summary['solver_inputs'], default=str)}\n"
                            f"survey: {json.dumps(summary.get('refusal_survey'), default=str)[:3000]}", pytrace=False)
            prop = res.json()

            # measured evidence: bound to the exact versions, from persisted data, hash-verified on read-back
            assert prop["alignment_tier"] == "UNKNOWN" and prop["alignment_confidence"] is None and prop["automatic"] is False
            assert prop["parent_version_id"] == head and prop["source_world_id"] == b["world_id"]
            reg = prop["registration"]
            rec = evidence_store().get(wid, prop["source_version_id"], head, prop["registration_record_id"])
            summary["registration"] = {k: reg.get(k) for k in ("overlap_ratio", "scale_factor", "geometric_inlier_fraction",
                                                                  "solver_method", "method", "transform", "source", "target")}
            summary["registration"]["record_id"] = prop["registration_record_id"]
            if rec is not None:
                summary["registration"]["measurement"] = rec.measurement
            try:
                summary["solver_inputs"] = _solver_inputs(wid, sid)
            except Exception as exc:  # noqa: BLE001
                summary["solver_inputs"] = {"error": repr(exc)}
            assert reg["status"] == "measured" and reg["feature_inlier_ratio"] is None
            assert reg["overlap_ratio"] is not None and reg["scale_factor"] is not None
            assert rec is not None and rec.measurement["source"]["session_id"] == sid
            M_rigid = np.asarray(rec.measurement["transform"], dtype=float)
            summary["solver_inputs"] = _solver_inputs(wid, sid)
            summary["registration"].update({"transform": M_rigid.tolist(), "record_id": prop["registration_record_id"],
                                            "alignment_tier": prop["alignment_tier"], "automatic": prop["automatic"]})

            # the candidate is the source session's real reconstruction, every position re-framed by the measured transform
            summary["stage_reached"] = "verify_candidate"
            stored = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
            # Issue #507: when a well-conditioned gauge scale was measured, the candidate is re-expressed by the
            # SIMILARITY (the evidence record keeps the rigid pose separately). Assert against what was applied.
            applied = stored.get("applied_similarity")
            M = np.asarray(applied["matrix"], dtype=float) if applied else M_rigid
            summary["registration"].update({"applied_transform": M.tolist(), "applied_similarity": applied})
            source_world = _worldir(c, b["world_id"], prop["source_version_id"])
            cand = stored["candidate_world"]
            # an id that only repeats a target id is rekeyed for the target world: read the candidate back under source ids
            by_source = {(e.get("custom_properties") or {}).get("source_entity_id", eid): e for eid, e in cand["entities"].items()}
            assert set(by_source) == set(source_world["entities"]) and len(by_source) == len(cand["entities"]) > 0
            checked = 0
            for eid, se in source_world["entities"].items():
                sp = (se.get("transform") or {}).get("position")
                if isinstance(sp, dict):
                    exp = (M @ np.array([sp["x"], sp["y"], sp["z"], 1.0]))[:3]
                    cp = by_source[eid]["transform"]["position"]
                    assert np.array([cp["x"], cp["y"], cp["z"]]) == pytest.approx(exp, abs=1e-6), eid
                    checked += 1
            n_geo = reframed = 0
            for gid, cg in cand["geometries"].items():
                sg = source_world["geometries"][gid.removeprefix(f"s-{sid[:8]}-")]
                if cg.get("data_uri") and not np.allclose(M, np.eye(4), atol=1e-9):
                    assert cg["data_hash"] != sg["data_hash"], f"geometry {gid} was not re-framed"
                    reframed += 1
                n_geo += 1
            summary["candidate"] = {"entities": len(cand["entities"]), "positions_checked_against_transform": checked,
                                    "geometries": n_geo, "geometries_reframed": reframed, "change_set": prop["change_set"]}

            # refused without acknowledgement (no state change); adopted with it
            summary["stage_reached"] = "commit"
            assert c.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit").status_code == 409
            assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == head, "an un-acknowledged commit must not move HEAD"
            done = c.post(f"/api/worlds/{wid}/adoptions/{prop['adoption_id']}/commit", json={"accept_unverified_alignment": True})
            assert done.status_code == 200, done.text
            new_head = done.json()["version_id"]
            before = _worldir(c, wid)
            assert c.get(f"/api/worlds/{wid}").json()["current_version_id"] == new_head != head
            summary["commit"] = {"version_id": new_head, "parent": head, "stats": done.json()["stats"]}

        # reload from disk (a fresh app over the same database + WorldStore)
        summary["stage_reached"] = "restart"
        with app_client(tmp_path) as c2:
            assert c2.get(f"/api/worlds/{wid}").json()["current_version_id"] == new_head
            after = _worldir(c2, wid)
            assert after["entities"].keys() == before["entities"].keys()
            adopted = [e for e in prop["change_set"]["new"] if e in after["entities"]]
            assert adopted, "no new entity from the source session reached the persisted HEAD"
            for eid in adopted:
                e = after["entities"][eid]
                assert e["provenance"] == "RECONSTRUCTED"
                assert e.get("transform") == cand["entities"][eid].get("transform"), eid  # equal incl. entities that have no transform
                trace = (e.get("custom_properties") or {}).get("reconstruction") or {}
                assert trace.get("session_id") == sid, "reconstruction provenance must trace to the source session"
            vr = c2.get(f"/api/worlds/{wid}/versions")
            if vr.status_code == 200:
                versions = vr.json() if isinstance(vr.json(), list) else vr.json().get("versions", [])
                top = next((v for v in versions if new_head in (v.get("id"), v.get("version_id"))), None)
                if top is not None:
                    assert sid in (top.get("source_session_ids") or [])
            audit = json.loads((ws.worldstore_root() / "adoption-proposals" / f"{prop['adoption_id']}.json").read_text("utf-8"))
            assert [x["event"] for x in audit["audit"]] == ["proposed", "committed"] and audit["status"] == "ADOPTED"
            assert audit["audit"][-1]["accepted_unverified_alignment"] is True
            assert evidence_store().get(wid, prop["source_version_id"], head, prop["registration_record_id"]) is not None
            summary["after_restart"] = {"head": new_head, "adopted_entities": len(adopted), "audit_events": [x["event"] for x in audit["audit"]],
                                        "evidence_record_readable": True}
        summary["result"] = "ADOPTED"
        summary["stage_reached"] = "done"
    except BaseException as exc:  # noqa: BLE001 -- recorded, then re-raised: the test still fails
        if summary["result"] == "INCOMPLETE":
            summary["result"] = "FAILED"
        import traceback

        summary["error"] = repr(exc)[:2000]
        summary["traceback"] = traceback.format_exc()[-6000:]
        raise
    finally:
        _write_report(summary)
