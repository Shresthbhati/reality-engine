"""Upload bounds, the token-less cross-site refusal, and malformed ensemble records."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
import httpx

from apps.api import auth
from apps.api.main import app
from world_ir import WorldIR
from worldstore.store import WorldStore

PROTECTED = "/api/system/verification"  # read-only, no DB
FORM = {"Content-Type": "multipart/form-data; boundary=x"}


def _request(method: str, url: str, base_url: str = "http://127.0.0.1:8100", **kw) -> httpx.Response:
    async def go():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url=base_url) as c:
            return await c.request(method, url, **kw)
    return asyncio.run(go())


@pytest.fixture(autouse=True)
def _no_token(monkeypatch):
    monkeypatch.delenv("REALITY_API_TOKEN", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    auth.rate_limiter.reset()


def test_image_to_3d_stops_reading_an_oversized_body():
    sent = []

    async def body():
        yield b'--x\r\nContent-Disposition: form-data; name="other"; filename="a"\r\n\r\n'
        for i in range(64):
            sent.append(i)
            yield b"0" * (1024 * 1024)
        yield b"\r\n--x--\r\n"

    res = _request("POST", "/api/engines/image-to-3d", content=body(), headers=FORM)  # chunked: no Content-Length
    assert res.status_code == 413
    assert len(sent) <= 17  # 15 MB photo limit plus the chunk that crossed it


def test_image_to_3d_refuses_a_declared_oversized_body_unread():
    sent = []

    async def body():
        sent.append(1)
        yield b"0"

    res = _request("POST", "/api/engines/image-to-3d", content=body(),
                   headers={**FORM, "Content-Length": str(1024**3)})
    assert res.status_code == 413
    assert sent == []


def test_package_import_bounds_the_upload(monkeypatch):
    monkeypatch.setenv("UPLOAD_MAX_BYTES", "1024")
    res = _request("POST", "/api/worlds/import/package", files={"file": ("p.zip", b"0" * 2048, "application/zip")})
    assert res.status_code == 413


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Origin": "http://127.0.0.1.evil.example"},
    {"Host": "rebound.evil.example:8100"},
])
def test_tokenless_refuses_foreign_origin_and_host(headers):
    assert _request("POST", "/api/no-such-route", headers=headers).status_code == 403
    assert _request("GET", PROTECTED, headers=headers).status_code == 403


@pytest.mark.parametrize("headers", [
    {},
    {"Origin": "http://localhost:3000"},
    {"Origin": "http://127.0.0.1:5173"},
    {"Origin": "http://[::1]:3000", "Host": "[::1]:8100"},
    {"Host": "localhost:8100"},
    {"Host": "testserver"},
])
def test_tokenless_keeps_local_callers(headers):
    assert _request("GET", PROTECTED, headers=headers).status_code == 200


def test_tokenless_accepts_a_configured_origin(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://studio.lan:3000")
    assert _request("GET", PROTECTED, headers={"Origin": "http://studio.lan:3000"}).status_code == 200


def test_a_bearer_token_is_not_subject_to_the_origin_check(monkeypatch):
    monkeypatch.setenv("REALITY_API_TOKEN", "t0ken")
    headers = {"Authorization": "Bearer t0ken", "Origin": "https://app.example", "Host": "api.example.com"}
    assert _request("GET", PROTECTED, headers=headers).status_code == 200


@pytest.mark.parametrize("runs", [
    ["not a mapping"],
    {"run-1": "not a mapping"},
    {"run-1": {}},
    {"run-1": {"members": [{"model": "m"}]}},
    {"run-1": {"members": [], "fused": None}},
])
def test_verify_version_reports_a_malformed_run_record(tmp_path, runs):
    store = WorldStore(tmp_path)
    world = WorldIR(id="w1")
    world.metadata["ensemble_runs"] = runs
    version = store.save_version(world, parent=None)

    [failure] = store.verify_version(version.version_id)
    assert "malformed" in failure["reason"]
