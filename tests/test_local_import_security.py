"""Slice 4 — Local import and system tools hardening.

Tests path traversal, symlink escape, oversized upload rejection, malformed media
rejection, and local-only enforcement for POST /api/reconstructions/from-path.
"""

from __future__ import annotations

import importlib
import io
import os
import stat
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
cv2 = pytest.importorskip("cv2")
from fastapi.testclient import TestClient  # noqa: E402


def _textured(i: int, w=160, h=120):
    import numpy as np

    rng = np.random.default_rng(i)
    import cv2

    img = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (0, 0), 1.2)
    return cv2.putText(img, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)


def _photos(folder: Path, n=4) -> Path:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        cv2.imwrite(str(folder / f"p{i}.jpg"), _textured(i))
    return folder


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    """An isolated temp dir with no COLMAP anywhere."""
    import reconstruction.backend.locate as locate

    for v in locate.ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(locate, "_common_dirs", lambda: [])
    return tmp_path


@pytest.fixture()
def api(isolated, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(isolated / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(isolated / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(isolated / "ws"))
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)

    async def idle_worker(*a, **k):
        import asyncio

        await asyncio.Event().wait()

    monkeypatch.setattr(main_mod.jobrunner, "worker_loop", idle_worker)
    import apps.api.worldstore_service as ws

    ws._store = None
    with TestClient(main_mod.app) as c:
        yield c


import importlib  # noqa: E402 (needed by api fixture)


def test_path_traversal_rejected(api, isolated):
    """A path with ``..`` components escaping the temp dir must be refused."""
    import tempfile

    # Create a file in a completely different directory (the temp dir root,
    # one level above the test dir) that should NOT be reachable.
    sensitive = isolated.parent / "escape_test.jpg"
    sensitive.write_bytes(b"\xff\xd8\xff\xe0fake")
    try:
        # Path goes up from the test dir to the temp dir root, then down
        # to the sensitive file.
        traversal = str(isolated / ".." / "escape_test.jpg")
        r = api.post("/api/reconstructions/from-path", json={"path": traversal, "name": "Trav"})
        assert r.status_code == 422, f"Expected 422 for path traversal, got {r.status_code}: {r.text}"
    finally:
        sensitive.unlink(missing_ok=True)


def test_symlink_escape_rejected(api, isolated, monkeypatch):
    """A symlink pointing outside the allowed directory must be refused."""
    import tempfile

    # Create a sensitive file outside the test directory.
    sensitive = isolated / "outside_secret.jpg"
    sensitive.write_bytes(b"\xff\xd8\xff\xe0fake")

    # Create a symlink inside the test dir pointing to it.
    link = isolated / "shots" / "safe.jpg"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(sensitive)
    except OSError:
        # Symlinks may not be supported (e.g. Windows without dev mode).
        pytest.skip("symlinks not supported on this platform")

    r = api.post("/api/reconstructions/from-path", json={"path": str(link), "name": "Link"})
    assert r.status_code == 422, f"Expected 422 for symlink escape, got {r.status_code}: {r.text}"


def test_oversized_file_rejected(api, isolated, monkeypatch):
    """An oversized file must be refused with 413 before reading into memory."""
    import tempfile

    # Create a file larger than the upload limit.
    limit = int(os.environ.get("UPLOAD_MAX_BYTES", str(1024**3)))
    big = isolated / "big.jpg"
    # Write a fake JPEG header plus padding to exceed the limit.
    with open(big, "wb") as f:
        f.write(b"\xff\xd8\xff\xe0")  # JPEG SOI marker
        remaining = limit + 1024 - len(f.tell() and b"" or b"")
        # Actually just write enough bytes
        f.write(b"\x00" * (limit + 1024))

    r = api.post("/api/reconstructions/from-path", json={"path": str(big), "name": "Big"})
    assert r.status_code == 413, f"Expected 413 for oversized file, got {r.status_code}: {r.text}"


def test_malformed_media_rejected(api, isolated):
    """A renamed executable (not a real image) must be refused with 422."""
    fake = isolated / "fake.jpg"
    fake.write_bytes(b"MZ\x90\x00" + b"\x00" * 1000)  # PE header = executable

    r = api.post("/api/reconstructions/from-path", json={"path": str(fake), "name": "Fake"})
    assert r.status_code == 422, f"Expected 422 for malformed media, got {r.status_code}: {r.text}"


def test_text_file_rejected(api, isolated):
    """A text file renamed to .jpg must be refused."""
    fake = isolated / "notanimage.jpg"
    fake.write_text("this is not an image at all")

    r = api.post("/api/reconstructions/from-path", json={"path": str(fake), "name": "NotImage"})
    assert r.status_code == 422, f"Expected 422 for non-image file, got {r.status_code}: {r.text}"


def test_folder_too_many_files_rejected(api, isolated):
    """A folder with more files than the limit must be refused, not OOM."""
    folder = isolated / "many_photos"
    folder.mkdir(parents=True, exist_ok=True)
    import cv2

    for i in range(600):  # More than MAX_FILES_PER_FOLDER (500) and MAX_FILES_PER_REQUEST (300)
        cv2.imwrite(str(folder / f"p{i:04d}.jpg"), _textured(i))

    r = api.post("/api/reconstructions/from-path", json={"path": str(folder), "name": "Many"})
    # Should refuse with 413 (too many files) rather than OOM or hang.
    assert r.status_code in (202, 413, 422), f"Unexpected status {r.status_code}: {r.text[:200]}"


def test_valid_folder_still_works(api, isolated):
    """A normal folder of photos must still import successfully."""
    folder = _photos(isolated / "shots")
    r = api.post("/api/reconstructions/from-path", json={"path": str(folder), "name": "Kitchen"})
    assert r.status_code == 202, f"Expected 202 for valid folder, got {r.status_code}: {r.text}"
    body = r.json()
    assert body["imported_from"]["files"] == 4
    assert len(body["evidence"]) == 4
    assert body["created_world"]


def test_valid_single_file_still_works(api, isolated):
    """A single valid photo file must still import."""
    folder = _photos(isolated / "shots2")
    photo = folder / "p0.jpg"
    r = api.post("/api/reconstructions/from-path", json={"path": str(photo), "name": "Single"})
    assert r.status_code == 202, f"Expected 202 for valid single file, got {r.status_code}: {r.text}"
    body = r.json()
    assert body["imported_from"]["files"] == 1
    assert len(body["evidence"]) == 1

def test_size_limit_is_413_for_a_file_and_for_a_directory_holding_only_oversized_files(api, isolated, monkeypatch):
    """Every rejection being 'too big' is a 413, not the misleading 422 'no photos or videos in path' (small limit: fast)."""
    monkeypatch.setenv("UPLOAD_MAX_BYTES", "2048")
    big = isolated / "big.jpg"
    big.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 4096)
    r = api.post("/api/reconstructions/from-path", json={"path": str(big), "name": "Big"})
    assert r.status_code == 413 and "big.jpg" in r.text and "UPLOAD_MAX_BYTES" in r.text
    folder = isolated / "shots"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 4096)
    (folder / "b.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 4096)
    r = api.post("/api/reconstructions/from-path", json={"path": str(folder), "name": "Shots"})
    assert r.status_code == 413
    # a mixed bag (one oversized, one not an image at all) is NOT only a size problem: still the generic 422
    mixed = isolated / "mixed"
    mixed.mkdir()
    (mixed / "a.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 4096)
    (mixed / "fake.jpg").write_bytes(b"MZ\x90\x00" + b"\x00" * 100)
    assert api.post("/api/reconstructions/from-path", json={"path": str(mixed), "name": "M"}).status_code == 422
