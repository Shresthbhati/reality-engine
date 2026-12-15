"""Backend authorization tests for local-only endpoints (/from-path, /system/tools*)."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "worldstore"))
    monkeypatch.setenv("REALITY_SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.delenv("REALITY_COLMAP_PATH", raising=False)
    monkeypatch.setenv("PATH", "")

    import apps.api.db as db_mod
    db_mod._engine = None
    db_mod._sessionmaker = None
    return tmp_path


def _make_photo(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (140, 100), (200, 180, 160), 2)
    path = folder / "p0.jpg"
    cv2.imwrite(str(path), img)
    return folder


def test_local_only_endpoints_allow_loopback_with_api_token_and_reject_remote(isolated_env: Path, monkeypatch):
    import apps.api.main as main_mod

    monkeypatch.setenv("REALITY_API_TOKEN", "local-secret-token")
    folder = _make_photo(isolated_env / "photos")
    headers = {"Authorization": "Bearer local-secret-token"}

    with TestClient(main_mod.app) as local:
        assert local.get("/api/system/tools", headers=headers).status_code == 200
        assert local.put("/api/system/tools/colmap", json={"path": ""}, headers=headers).status_code == 200
        r = local.post("/api/reconstructions/from-path", json={"path": str(folder), "name": "Local"}, headers=headers)
        assert r.status_code == 202, r.text

        # Forwarded non-loopback header over loopback socket must be rejected (defense-in-depth).
        assert local.get("/api/system/tools", headers={**headers, "X-Forwarded-For": "203.0.113.9"}).status_code == 403
        assert local.post(
            "/api/reconstructions/from-path",
            json={"path": str(folder)},
            headers={**headers, "Forwarded": "for=127.0.0.1"},
        ).status_code == 403

    async def remote_app(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "client": ("203.0.113.9", 5555)}
        await main_mod.app(scope, receive, send)

    with TestClient(remote_app) as remote:
        assert remote.get("/api/system/tools", headers=headers).status_code == 403
        assert remote.put("/api/system/tools/colmap", json={"path": ""}, headers=headers).status_code == 403
        assert remote.post("/api/reconstructions/from-path", json={"path": str(folder)}, headers=headers).status_code == 403
