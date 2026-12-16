"""Focused security tests for local-machine trust boundary in apps/api/auth.py."""
from __future__ import annotations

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
    cv2.imwrite(str(folder / "p0.jpg"), img)
    return folder


def test_local_only_rejects_spoofed_and_empty_forwarding_headers_without_leaking(isolated_env: Path, monkeypatch):
    import apps.api.main as main_mod

    monkeypatch.setenv("REALITY_API_TOKEN", "local-secret-token")
    folder = _make_photo(isolated_env / "photos")
    auth_headers = {"Authorization": "Bearer local-secret-token"}

    spoofed_headers_list = [
        {"X-Forwarded-For": "localhost"},
        {"X-Forwarded-For": "testclient"},
        {"X-Forwarded-For": ""},
        {"X-Real-IP": "127.0.0.1, 203.0.113.9"},
        {"CF-Connecting-IP": "203.0.113.9"},
        {"True-Client-IP": "203.0.113.9"},
        {"X-Forwarded-Host": "evil.example.com"},
        {"Forwarded": "for=127.0.0.1"},
    ]

    with TestClient(main_mod.app) as local:
        for extra in spoofed_headers_list:
            r = local.get("/api/system/tools", headers={**auth_headers, **extra})
            assert r.status_code == 403, f"expected 403 for {extra}, got {r.status_code}"
            assert "settings_file" not in r.text
            assert "tried" not in r.text

            r2 = local.post("/api/reconstructions/from-path", json={"path": str(folder)}, headers={**auth_headers, **extra})
            assert r2.status_code == 403, f"expected 403 for {extra}, got {r2.status_code}"


def test_local_only_normalizes_paths_and_rejects_remote_with_spoofed_headers(isolated_env: Path, monkeypatch):
    import apps.api.main as main_mod

    monkeypatch.setenv("REALITY_API_TOKEN", "local-secret-token")
    auth_headers = {"Authorization": "Bearer local-secret-token"}

    async def remote_app(scope, receive, send):
        if scope["type"] == "http":
            scope = {**scope, "client": ("203.0.113.9", 5555)}
        await main_mod.app(scope, receive, send)

    with TestClient(remote_app) as remote:
        for path in ("/api/system/tools", "/api/system/tools/", "/api//system/tools"):
            r = remote.get(
                path,
                headers={**auth_headers, "X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1"},
            )
            assert r.status_code == 403
            assert "settings_file" not in r.text
            assert "tried" not in r.text
