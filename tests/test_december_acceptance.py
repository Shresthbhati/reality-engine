"""December 2026 directive acceptance evidence (see docs/audits/DECEMBER_DIRECTIVE_ACCEPTANCE_AUDIT.md).

Passing tests pin behaviour that exists today.
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest

from apps.api import jobs
from world_ir.correction_log import (
    BaseVersionRequired,
    StaleBaseVersion,
    classify_artifacts,
    require_base_version,
)


# ---- honest run state: a failure can never settle as a success ------------------------------------------------------
def test_terminal_stage_vocabulary_keeps_failure_distinct_from_success():
    t = jobs.TERMINAL_STAGE
    assert t[jobs.JOB_FAILED] == "failed" and t[jobs.JOB_CANCELLED] == "cancelled"
    assert t[jobs.JOB_SUCCEEDED] == "done" and t[jobs.JOB_PARTIAL] == "done_with_warnings"
    assert len(set(t.values())) == 4  # no two outcomes share a label
    assert jobs.TERMINAL_STATES == set(t)


# ---- versioned correction: the base version is mandatory and checked ------------------------------------------------
@pytest.mark.parametrize("missing", [None, "", "   "])
def test_correction_without_base_version_is_refused(missing):
    with pytest.raises(BaseVersionRequired):
        require_base_version(missing, "v-head")


def test_correction_against_a_moved_head_is_refused_and_current_head_accepted():
    with pytest.raises(StaleBaseVersion):
        require_base_version("v-old", "v-head")
    assert require_base_version("v-head", "v-head") == "v-head"


# ---- derived artifacts (exports) built from an older version are flagged stale --------------------------------------
def test_exports_from_an_older_version_are_flagged_stale():
    out = classify_artifacts(
        [
            {"artifact_id": "a", "built_from_version_id": "v1"},
            {"artifact_id": "b", "built_from_version_id": "v2"},
            {"artifact_id": "c", "built_from_version_id": None},
        ],
        "v2",
    )
    by_id = {a["artifact_id"]: a for a in out}
    assert by_id["a"]["stale"] is True
    assert by_id["b"]["stale"] is False
    assert by_id["c"]["stale"] is False and by_id["c"]["stale_unknown"] is True  # unknown is said, not assumed fresh


# ---- adoption never invents registration confidence (was G1; fixed, full coverage in test_adoption_correctness.py) ---
@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("aiosqlite")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    import apps.api.worldstore_service as ws

    ws._store = None
    with TestClient(main_mod.app) as c:
        yield c


def test_adoption_without_registration_evidence_is_not_reported_high_confidence(client):
    import apps.api.db as db_mod
    from apps.api import worldstore_service as svc
    from world_ir.world_v1 import WorldIR

    wid = client.post("/api/worlds", json={"name": "W"}).json()["id"]
    sid = client.post("/api/sessions", json={"name": "S2"}).json()["id"]

    async def seed():
        async with db_mod.get_sessionmaker()() as db:
            await svc.commit_version(db, world_id=wid, world=WorldIR(id=wid), parent=None)

    asyncio.run(seed())
    candidate = WorldIR(id="cand").to_dict()
    r = client.post(f"/api/worlds/{wid}/adoptions", json={"session_id": sid, "candidate_world": candidate})
    assert r.status_code == 422, r.text  # fail closed: no tier is invented for unmeasured registration
    assert "alignment_tier" not in r.json() and "evidence missing" in r.json()["detail"]
