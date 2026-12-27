"""The reconstruct job writes the lighting record (and, when asked, the water record) into the world."""
# ruff: noqa: F811 -- `client` is the pytest fixture imported below

from __future__ import annotations

import hashlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from tests.test_application_api import _attach, _upload_photo, _wait_job, client  # noqa: F401  (fixture)

PHOTOS = [b"\xff\xd8\xff\xe0jpeg-" + f"{i}".encode() * 8 for i in range(3)]  # what the upload helper stores


def _reconstructed_world(client, tmp_path, monkeypatch):
    monkeypatch.setenv("REALITY_TEST_BACKEND", "tests.test_cli_compile:_TwoViewBackend")
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.worldstore_service as ws_svc

    ws_svc._store = None
    sid = client.post("/api/sessions", json={"name": "Records"}).json()["id"]
    wid = client.post("/api/worlds", json={"name": "Records world"}).json()["id"]
    _attach(client, wid, sid)
    for i, data in enumerate(PHOTOS):
        _upload_photo(client, sid, f"frame_{i:02d}.jpg", data)
    job = _wait_job(client, client.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"], timeout=90.0)
    assert job["status"] in ("succeeded", "partial"), job.get("error")  # the fake backend's grade is not this test
    return client.get(f"/api/worlds/{wid}/worldir").json()


def test_job_records_lighting_from_the_original_photo_bytes(client, tmp_path, monkeypatch):
    world = _reconstructed_world(client, tmp_path, monkeypatch)
    record = world["environment"]["lighting_record"]
    assert {v["sha256"] for v in record["captured_appearance"].values()} == {hashlib.sha256(d).hexdigest() for d in PHOTOS}
    assert {v["status"] for v in record["estimated_illumination"]["sun"].values()} == {"unknown"}
    assert "water" not in world["metadata"]  # opt-in: nothing runs and nothing is written


def _fake_detector(monkeypatch, tmp_path, mask_of):
    """No model: the segmenter is replaced; the GPU lock lives in the test folder, not the machine's."""
    from engine.core import gpu_lock
    from engine.multiengine import hub_models

    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(gpu_lock, "LOCK", lock)
    monkeypatch.setattr(hub_models, "load", lambda key, *a, **k: object())

    def detect(image, key, loaded=None):
        assert lock.is_dir(), "the model ran without the GPU lock"
        mask = mask_of(image)
        return {"mask": mask, "shoreline": mask, "labels": ["water"] if mask.any() else [],
                "area_fraction": float(mask.mean()), "prediction": {"model": key, "confidence": None}}

    monkeypatch.setattr("perception.water.detect_water", detect)
    return lock


def test_water_record_level_comes_from_the_points_and_up(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    from engine.pipeline.photo_records import record_water
    from world_ir.world_v1 import WorldIR

    photo = tmp_path / "a.png"
    Image.new("RGB", (100, 100), (10, 60, 90)).save(photo)
    lock = _fake_detector(monkeypatch, tmp_path, lambda image: np.ones(image.size[::-1], bool))
    xy = np.array([[x, y] for x in range(5, 95, 10) for y in range(5, 95, 10)], float)
    xyz = np.column_stack([xy[:, 0] / 10, np.full(len(xy), 2.0), xy[:, 1] / 10])  # a flat surface at y = 2
    obs = {str(photo): {"xy": xy, "xyz": xyz}}

    world = WorldIR(id="w")
    record_water(world, {"a": photo}, obs, model_key="m", up=(0, 1, 0), units="sfm_units", metric_status="relative")
    (entity,) = world.entities.values()
    water = entity.custom_properties["water"]
    assert water["water_level"]["level"] == pytest.approx(2.0) and water["depth"] is None
    assert world.metadata["water"]["photos_with_water"] == 1 and not lock.exists()

    unknown_up = WorldIR(id="w2")
    record_water(unknown_up, {"a": photo}, obs, model_key="m", up=None, units="sfm_units", metric_status="relative")
    (entity,) = unknown_up.entities.values()
    assert entity.custom_properties["water"]["water_level"]["level"] is None and not unknown_up.geometries


def test_water_step_leaves_a_held_gpu_lock_alone(tmp_path, monkeypatch):
    from engine.core import gpu_lock
    from engine.pipeline.photo_records import record_water
    from world_ir.world_v1 import WorldIR

    lock = _fake_detector(monkeypatch, tmp_path, lambda image: None)
    lock.mkdir()
    monkeypatch.setattr(gpu_lock, "WAIT_S", 0)
    world = WorldIR(id="w")
    record_water(world, {}, {}, model_key="m", up=None, units="sfm_units", metric_status="relative")
    assert world.metadata["water"]["available"] is False and "gpu.lock" in world.metadata["water"]["reason"]
    assert lock.is_dir() and not world.entities


def test_job_records_water_only_when_asked(client, tmp_path, monkeypatch):
    import numpy as np

    lock = _fake_detector(monkeypatch, tmp_path, lambda image: np.ones((4, 4), bool))
    monkeypatch.setattr("PIL.Image.open", lambda *a, **k: __import__("PIL.Image").Image.new("RGB", (4, 4)))
    monkeypatch.setenv("REALITY_WATER_SEGMENTER", "oneformer_ade")
    world = _reconstructed_world(client, tmp_path, monkeypatch)
    (water,) = [e for e in world["entities"].values() if e["type"] == "water"]
    assert water["custom_properties"]["water"]["water_level"]["level"] is None  # the fake backend has no observations
    assert not lock.exists()


def test_one_water_pixel_is_not_a_water_body(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    from engine.pipeline.photo_records import record_water
    from world_ir.world_v1 import WorldIR

    photo = tmp_path / "a.png"
    Image.new("RGB", (100, 100)).save(photo)

    def one_pixel(image):
        mask = np.zeros(image.size[::-1], bool)
        mask[0, 0] = True
        return mask

    _fake_detector(monkeypatch, tmp_path, one_pixel)
    world = WorldIR(id="w")
    record_water(world, {"a": photo}, {}, model_key="m", up=None, units="sfm_units", metric_status="relative")
    assert not world.entities and not world.materials
    assert world.metadata["water"]["available"] and world.metadata["water"]["photos_with_water"] == 0
