from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.routes_engines import engines_router
from engine.multiengine.recommend import DOWNLOADS, recommend


def _ids(result, bucket):
    return {e["slot_id"] for e in result["engines"][bucket]}


def test_bigger_device_gets_more_and_nothing_is_dropped():
    small, big = recommend(vram_mb=2048), recommend(vram_mb=24576)
    assert sum(map(len, small["engines"].values())) == sum(map(len, big["engines"].values())) == 125
    assert small["engines"]["needs_bigger_device"] and not big["engines"]["needs_bigger_device"]
    assert not big["engines"]["cpu_only_slow"]


def test_commercial_only_hides_restricted_engines():
    r = recommend(vram_mb=24576, commercial_only=True)
    assert all(e["commercial_use_ok"] for items in r["engines"].values() for e in items)
    assert all(e["licence_class"] == "P" for e in r["unrated_extras"])


def test_every_download_slot_exists_and_is_offered():
    r = recommend(vram_mb=24576)
    assert set(DOWNLOADS) <= _ids(r, "download") | _ids(r, "downloaded")


def test_recommendations_route():
    app = FastAPI()
    app.include_router(engines_router)
    body = TestClient(app).get("/api/engines/recommendations", params={"vram_mb": 2048}).json()
    assert body["vram_mb"] == 2048 and body["engines"]["needs_bigger_device"]
