"""Tests for concurrent duplicate-upload deduplication in POST /api/uploads."""

from __future__ import annotations

import asyncio
import base64
import importlib
import struct
import zlib

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from apps.api.auth import Role, issue_scoped_token
from apps.api.models import Evidence
from apps.api.routes_misc import _is_evidence_dedup_conflict
from apps.api.storage import verify_artifact

SIGNING_KEY = "concurrent-upload-test-signing-key"

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
)


def _distinct_png(tag: str) -> bytes:
    text_data = b"Comment\x00" + tag.encode("utf-8")
    length = struct.pack(">I", len(text_data))
    chunk_type = b"tEXt"
    crc = struct.pack(">I", zlib.crc32(chunk_type + text_data) & 0xFFFFFFFF)
    chunk = length + chunk_type + text_data + crc
    return TINY_PNG[:-12] + chunk + TINY_PNG[-12:]


@pytest.fixture
def isolated_api(tmp_path, monkeypatch):
    db_file = tmp_path / "concurrent_upload.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "worldstore"))
    monkeypatch.setenv("REALITY_API_TOKEN", "test-token")
    monkeypatch.setenv("REALITY_SIGNING_KEY", SIGNING_KEY)

    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)

    asyncio.run(db_mod.init_db())
    return main_mod.app, db_mod


def test_is_evidence_dedup_conflict_only_matches_evidence_unique_index():
    dup_sqlite = IntegrityError(
        "INSERT INTO evidence ...",
        {},
        Exception("UNIQUE constraint failed: evidence.team_id, evidence.session_id, evidence.checksum"),
    )
    assert _is_evidence_dedup_conflict(dup_sqlite) is True

    dup_pg = IntegrityError(
        "INSERT INTO evidence ...",
        {},
        Exception('duplicate key value violates unique constraint "uq_evidence_team_session_checksum"'),
    )
    assert _is_evidence_dedup_conflict(dup_pg) is True

    unrelated_null = IntegrityError(
        "INSERT INTO evidence ...",
        {},
        Exception("NOT NULL constraint failed: evidence.name"),
    )
    assert _is_evidence_dedup_conflict(unrelated_null) is False

    unrelated_other = IntegrityError(
        "INSERT INTO job_stage_runs ...",
        {},
        Exception("UNIQUE constraint failed: job_stage_runs.job_id, job_stage_runs.name"),
    )
    assert _is_evidence_dedup_conflict(unrelated_other) is False


def test_concurrent_identical_uploads_deduplicate_without_500(isolated_api):
    app, db_mod = isolated_api

    async def _run():
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": "Bearer test-token"}
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", headers=headers) as client:
            ses = await client.post("/api/sessions", json={"name": "Concurrent Dedup"})
            assert ses.status_code == 201, ses.text
            session_id = ses.json()["id"]

            async def _upload(idx: int):
                return await client.post(
                    f"/api/uploads?session_id={session_id}",
                    files={"file": (f"dup_{idx}.png", TINY_PNG, "image/png")},
                )

            responses = await asyncio.gather(*[_upload(i) for i in range(6)])
            for r in responses:
                assert r.status_code == 201, r.text

            bodies = [r.json() for r in responses]
            ev_ids = {b["evidence_id"] for b in bodies}
            assert len(ev_ids) == 1
            canonical_id = next(iter(ev_ids))

            dedup_flags = [bool(b.get("deduplicated")) for b in bodies]
            assert dedup_flags.count(False) == 1
            assert dedup_flags.count(True) == 5

            # Replay after completion also returns deduplicated: True with canonical_id
            replay = await client.post(
                f"/api/uploads?session_id={session_id}",
                files={"file": ("dup_replay.png", TINY_PNG, "image/png")},
            )
            assert replay.status_code == 201, replay.text
            assert replay.json()["evidence_id"] == canonical_id
            assert replay.json()["deduplicated"] is True

            # Verify DB has exactly 1 Evidence row and canonical blob is intact
            async with db_mod.get_sessionmaker()() as db:
                rows = (
                    await db.execute(select(Evidence).where(Evidence.session_id == session_id))
                ).scalars().all()
                assert len(rows) == 1
                assert rows[0].id == canonical_id
                assert verify_artifact(rows[0].artifact_uri) is True

    asyncio.run(_run())


def test_concurrent_mixed_identical_and_distinct_plus_cross_session_isolation(isolated_api):
    app, db_mod = isolated_api

    async def _run():
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": "Bearer test-token"}
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", headers=headers) as client:
            s1 = (await client.post("/api/sessions", json={"name": "Session 1"})).json()["id"]
            s2 = (await client.post("/api/sessions", json={"name": "Session 2"})).json()["id"]

            d1 = _distinct_png("d1")
            d2 = _distinct_png("d2")
            d3 = _distinct_png("d3")

            uploads = [
                ("ident_0.png", TINY_PNG),
                ("ident_1.png", TINY_PNG),
                ("ident_2.png", TINY_PNG),
                ("ident_3.png", TINY_PNG),
                ("d1.png", d1),
                ("d2.png", d2),
                ("d3.png", d3),
            ]

            res_s1 = await asyncio.gather(
                *[
                    client.post(f"/api/uploads?session_id={s1}", files={"file": (name, data, "image/png")})
                    for name, data in uploads
                ]
            )
            for r in res_s1:
                assert r.status_code == 201, r.text

            s1_bodies = [r.json() for r in res_s1]
            s1_unique_ev = {b["evidence_id"] for b in s1_bodies}
            assert len(s1_unique_ev) == 4  # 1 canonical for TINY_PNG + 3 distinct

            # Same bytes in a different session must create a new Evidence row (no cross-session reuse)
            r_s2 = await client.post(
                f"/api/uploads?session_id={s2}",
                files={"file": ("other_session.png", TINY_PNG, "image/png")},
            )
            assert r_s2.status_code == 201, r_s2.text
            s2_body = r_s2.json()
            assert s2_body["evidence_id"] not in s1_unique_ev
            assert not s2_body.get("deduplicated")

            async with db_mod.get_sessionmaker()() as db:
                rows_s1 = (await db.execute(select(Evidence).where(Evidence.session_id == s1))).scalars().all()
                rows_s2 = (await db.execute(select(Evidence).where(Evidence.session_id == s2))).scalars().all()
                assert len(rows_s1) == 4
                assert len(rows_s2) == 1
                assert all(verify_artifact(r.artifact_uri) for r in rows_s1 + rows_s2)

    asyncio.run(_run())


def test_cross_team_identical_uploads_do_not_reuse_evidence(isolated_api):
    app, db_mod = isolated_api
    h_a = {"Authorization": "Bearer " + issue_scoped_token("team-a", "user-a", Role.EDITOR, secret=SIGNING_KEY)}
    h_b = {"Authorization": "Bearer " + issue_scoped_token("team-b", "user-b", Role.EDITOR, secret=SIGNING_KEY)}

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            sa = (await client.post("/api/sessions", json={"name": "Team A"}, headers=h_a)).json()["id"]
            sb = (await client.post("/api/sessions", json={"name": "Team B"}, headers=h_b)).json()["id"]

            ra, rb = await asyncio.gather(
                client.post(f"/api/uploads?session_id={sa}", files={"file": ("a.png", TINY_PNG, "image/png")}, headers=h_a),
                client.post(f"/api/uploads?session_id={sb}", files={"file": ("b.png", TINY_PNG, "image/png")}, headers=h_b),
            )
            assert ra.status_code == 201, ra.text
            assert rb.status_code == 201, rb.text
            ba, bb = ra.json(), rb.json()
            assert ba["evidence_id"] != bb["evidence_id"]
            assert not ba.get("deduplicated")
            assert not bb.get("deduplicated")

            async with db_mod.get_sessionmaker()() as db:
                rows = (await db.execute(select(Evidence).where(Evidence.id.in_([ba["evidence_id"], bb["evidence_id"]])))).scalars().all()
                assert len(rows) == 2
                assert {r.team_id for r in rows} == {"team-a", "team-b"}
                assert all(verify_artifact(r.artifact_uri) for r in rows)

    asyncio.run(_run())
