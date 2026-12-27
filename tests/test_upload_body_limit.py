"""Every upload route refuses an oversized body before Starlette spools it, and keeps the documented limits."""

from __future__ import annotations

import asyncio

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from apps.api.main import app

LIMIT = 200 * 1024  # stands in for the 1 GiB default of UPLOAD_MAX_BYTES
ONE_FILE = [
    "/api/uploads", "/api/uploads/resumable/start", "/api/uploads/resumable/chunk", "/api/geo/terrain",
    "/api/worlds/import/package", "/api/worlds/w/bcf/import", "/api/worlds/w/splats/upload",
]
MANY_FILES = ["/api/uploads/check", "/api/reconstructions"]


@pytest.fixture(autouse=True)
def _limit(monkeypatch):
    monkeypatch.delenv("REALITY_API_TOKEN", raising=False)
    monkeypatch.setenv("UPLOAD_MAX_BYTES", str(LIMIT))


def post(path, **kw):
    async def go():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as c:
            return await c.post(path, **kw)

    return asyncio.run(go())


@pytest.mark.parametrize("kind", ["multipart/form-data; boundary=b", "application/x-www-form-urlencoded"])
@pytest.mark.parametrize("path", ONE_FILE + MANY_FILES)
def test_declared_oversize_is_refused(path, kind):
    most = LIMIT * (300 if path in MANY_FILES else 1) + 300 * 64 * 1024
    res = post(path, content=b"--b--\r\n", headers={"Content-Type": kind, "Content-Length": str(most + 1)})
    assert res.status_code == 413, res.text
    assert res.json()["code"] == "too_large"


def test_undeclared_oversize_stops_being_read():
    sent = []

    async def body():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.bin"\r\n\r\n'
        for _ in range(100):
            sent.append(1)
            yield b"x" * (64 * 1024)

    res = post("/api/uploads", content=body(), headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert res.status_code == 413
    assert len(sent) < 10  # 100 chunks offered; the limit is about 4


def test_a_file_at_the_limit_and_a_set_larger_than_one_file_still_pass():
    files = [("files", (f"{i}.bin", bytes([i]) * LIMIT, "application/octet-stream")) for i in range(3)]
    res = post("/api/uploads/check", files=files)
    assert res.status_code == 200, res.text
