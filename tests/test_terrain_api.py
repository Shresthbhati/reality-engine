"""GE04: /api/geo/terrain API tests for importing single-band GeoTIFF elevation tiles."""

from __future__ import annotations

import importlib
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
pytest.importorskip("greenlet")
from fastapi.testclient import TestClient

ARR = np.array([[10.5, -9999.0, 12.0], [30.0, 40.25, np.nan]], dtype=np.float32)
META = {
    "source": "Synthetic DEM tile (API test fixture)",
    "licence": "CC0-1.0 (test fixture)",
    "year": "2020",
    "vertical_accuracy_m": "2.5",
}


def _write_geotiff(
    path: Path,
    arr: np.ndarray = ARR,
    *,
    with_geotags: bool = True,
    with_crs: bool = True,
    nodata: str | None = "-9999",
    scale: tuple[float, float, float] = (30.0, 30.0, 0.0),
    mode: str = "F",
    epsg: int = 32633,
) -> Path:
    ifd = ImageFileDirectory_v2()
    if with_geotags:
        ifd[33550] = scale
        ifd.tagtype[33550] = 12
        ifd[33922] = (0, 0, 0, 500000.0, 4000000.0, 0)
        ifd.tagtype[33922] = 12
    if with_crs:
        ifd[34735] = (1, 1, 0, 1, 3072, 0, 1, epsg)
        ifd.tagtype[34735] = 3
    if nodata is not None:
        ifd[42113] = str(nodata)
        ifd.tagtype[42113] = 2
    Image.fromarray(arr, mode=mode).save(str(path), tiffinfo=ifd)
    return path


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    monkeypatch.delenv("REALITY_API_TOKEN", raising=False)
    monkeypatch.delenv("UPLOAD_MAX_BYTES", raising=False)
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    with TestClient(main_mod.app) as c:
        yield c


def test_unauthenticated_refused_401(client, tmp_path, monkeypatch):
    monkeypatch.setenv("REALITY_API_TOKEN", "secret-token-for-test")
    tile = _write_geotiff(tmp_path / "tile.tif")

    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("tile.tif", tile.read_bytes(), "image/tiff")},
    )
    assert r.status_code == 401


def test_viewer_role_refused_403(client, tmp_path):
    tile = _write_geotiff(tmp_path / "tile.tif")

    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("tile.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "viewer"},
    )
    assert r.status_code == 403


def test_valid_geotiff_import_preserves_missing_and_metadata(client, tmp_path):
    tile = _write_geotiff(tmp_path / "tile.tif")

    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("tile.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["shape"] == [2, 3]
    assert j["bounds"] == pytest.approx([500000.0, 3999940.0, 500090.0, 4000000.0])
    assert j["resolution_m"] == pytest.approx(30.0)
    assert j["crs"] == "EPSG:32633"
    assert j["nodata"] == pytest.approx(-9999.0)
    assert j["cell_count"] == 6
    assert j["valid_cell_count"] == 4
    assert j["missing_cell_count"] == 2
    assert j["min_elevation_m"] == pytest.approx(10.5)
    assert j["max_elevation_m"] == pytest.approx(40.25)
    assert j["elevation_source"] == META["source"]
    assert j["elevation_licence"] == META["licence"]
    assert j["elevation_year"] == 2020
    assert j["vertical_accuracy_m"] == pytest.approx(2.5)


def test_all_nodata_tile_reports_null_min_max(client, tmp_path):
    all_missing = np.array([[-9999.0, np.nan], [-9999.0, -9999.0]], dtype=np.float32)
    tile = _write_geotiff(tmp_path / "missing.tif", arr=all_missing)

    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("missing.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["cell_count"] == 4
    assert j["valid_cell_count"] == 0
    assert j["missing_cell_count"] == 4
    assert j["min_elevation_m"] is None
    assert j["max_elevation_m"] is None


def test_oversized_upload_refused_413(client, tmp_path, monkeypatch):
    tile = _write_geotiff(tmp_path / "tile.tif")
    monkeypatch.setenv("UPLOAD_MAX_BYTES", "64")

    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("tile.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 413


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("empty.tif", b""),
        ("not_a_tiff.png", b"\x89PNG\r\n\x1a\nfake"),
        ("corrupt.tif", b"not actually a geotiff"),
    ],
)
def test_invalid_file_refused_422(client, filename, payload):
    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": (filename, payload, "application/octet-stream")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 422


def test_missing_georeferencing_refused_422(client, tmp_path):
    tile = _write_geotiff(tmp_path / "plain.tif", with_geotags=False)

    r = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("plain.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 422


@pytest.mark.parametrize(
    "override",
    [
        {"source": "   "},
        {"licence": ""},
        {"year": "1800"},
        {"vertical_accuracy_m": "-1.0"},
        {"vertical_accuracy_m": "0"},
    ],
)
def test_invalid_metadata_refused_422(client, tmp_path, override):
    tile = _write_geotiff(tmp_path / "tile.tif")
    data = {**META, **override}

    r = client.post(
        "/api/geo/terrain",
        data=data,
        files={"file": ("tile.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 422


@pytest.mark.parametrize("missing_field", ["source", "licence", "year", "vertical_accuracy_m"])
def test_missing_metadata_refused_422(client, tmp_path, missing_field):
    tile = _write_geotiff(tmp_path / "tile.tif")
    data = {k: v for k, v in META.items() if k != missing_field}

    r = client.post(
        "/api/geo/terrain",
        data=data,
        files={"file": ("tile.tif", tile.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r.status_code == 422


def test_temp_dir_cleaned_up_on_success_and_failure(client, tmp_path, monkeypatch):
    created_dirs: list[Path] = []
    real_tmpdir = tempfile.TemporaryDirectory

    class TrackingTempDir(real_tmpdir):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_dirs.append(Path(self.name))

    import apps.api.routes_geo as routes_geo

    monkeypatch.setattr(routes_geo.tempfile, "TemporaryDirectory", TrackingTempDir)

    good = _write_geotiff(tmp_path / "good.tif")
    r_ok = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("good.tif", good.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r_ok.status_code == 200
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()

    bad = _write_geotiff(tmp_path / "bad.tif", with_geotags=False)
    r_err = client.post(
        "/api/geo/terrain",
        data=META,
        files={"file": ("bad.tif", bad.read_bytes(), "image/tiff")},
        headers={"X-Role": "editor"},
    )
    assert r_err.status_code == 422
    assert len(created_dirs) == 2
    assert not created_dirs[1].exists()
