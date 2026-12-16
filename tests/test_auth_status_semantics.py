"""HTTP status-code semantics of the auth middleware.

401 = no usable credentials (missing, malformed, wrong scheme, invalid/expired token), with WWW-Authenticate.
403 = the caller is identified but not allowed (viewer mutating, or a local-only endpoint reached from a remote peer).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from apps.api import auth
from apps.api.auth import Role, issue_scoped_token, rate_limiter
from apps.api.db import dispose_db, init_db
from apps.api.main import app

TOKEN = "status-semantics-api-token"
KEY = "status-semantics-signing-key"
REMOTE = "203.0.113.195"
LOOPBACK = "127.0.0.1"
LOCAL_ONLY = [("POST", "/api/reconstructions/from-path"), ("GET", "/api/system/tools"), ("PUT", "/api/system/tools/colmap")]


def _req(method: str, path: str, host: str = REMOTE, headers: dict | None = None) -> httpx.Response:
    async def _run():
        transport = httpx.ASGITransport(app=app, client=(host, 54321))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            return await c.request(method, path, headers=headers, json={} if method != "GET" else None)
    return asyncio.run(_run())


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("REALITY_API_TOKEN", raising=False)
    monkeypatch.setenv("REALITY_SIGNING_KEY", KEY)
    monkeypatch.setattr(auth, "_warned", False)
    rate_limiter.reset()
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'auth.db').as_posix()}")
    asyncio.run(dispose_db())
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_db())


def _assert_401(r: httpx.Response) -> None:
    assert r.status_code == 401, r.text
    assert r.headers.get("www-authenticate") == "Bearer"


def test_remote_without_credentials_is_401_when_no_server_token_is_set():
    _assert_401(_req("DELETE", "/api/account/data"))
    _assert_401(_req("GET", "/api/worlds"))


def test_missing_and_invalid_credentials_are_401_when_a_server_token_is_set(monkeypatch):
    monkeypatch.setenv("REALITY_API_TOKEN", TOKEN)
    _assert_401(_req("GET", "/api/worlds"))
    _assert_401(_req("GET", "/api/worlds", headers={"Authorization": "Bearer wrong-token"}))
    _assert_401(_req("GET", "/api/worlds", headers={"Authorization": f"Basic {TOKEN}"}))


def test_invalid_credentials_are_401_when_no_server_token_is_set():
    _assert_401(_req("GET", "/api/worlds", headers={"Authorization": "Bearer not-a-real-token"}))
    _assert_401(_req("GET", "/api/worlds", headers={"Authorization": "Basic abc"}))


def test_authenticated_viewer_without_permission_is_403(monkeypatch):
    monkeypatch.setenv("REALITY_API_TOKEN", TOKEN)
    viewer = issue_scoped_token("tenant-a", "guest", Role.VIEWER, secret=KEY)
    r = _req("DELETE", "/api/account/data", headers={"Authorization": f"Bearer {viewer}"})
    assert r.status_code == 403
    assert "www-authenticate" not in r.headers


@pytest.mark.parametrize("method,path", LOCAL_ONLY)
def test_local_only_endpoints_stay_403_for_remote_peers_with_or_without_credentials(monkeypatch, method, path):
    assert _req(method, path).status_code == 403
    monkeypatch.setenv("REALITY_API_TOKEN", TOKEN)
    assert _req(method, path, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 403


def test_loopback_without_credentials_is_still_served_when_no_server_token_is_set():
    assert _req("GET", "/api/worlds", host=LOOPBACK).status_code == 200
