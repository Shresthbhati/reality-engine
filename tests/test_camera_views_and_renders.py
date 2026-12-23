"""T-4b.6: Still renders (PNG) from saved camera views for client decks.

Verification:
1. Saving camera views (position, target, fov_deg, name) via POST /api/worlds/{id}/views.
2. Listing saved camera views via GET /api/worlds/{id}/views.
3. Deleting saved views via DELETE /api/worlds/{id}/views/{view_id}.
4. Rendering still PNG image for a saved view via GET /api/worlds/{id}/render?view_id=...
5. Rendering for a specific named design option (e.g. Option A).
6. Validating image/png content type, valid PNG magic header, and exact resolution.
"""

from __future__ import annotations

import io
import pytest
from PIL import Image, ImageDraw, ImageFont
from fastapi.testclient import TestClient
from apps.api.render_service import render_still_png
from tests.test_adoption_safety import _target, _wall
from tests.test_reconstruction_lifecycle_semantics import _setup, _wait, client  # noqa: F401
from world_ir.world_v1 import WorldIR


def test_saved_camera_views_crud(client: TestClient, tmp_path, monkeypatch):
    """CRUD lifecycle for saved camera views."""
    sid, wid = _setup(client, tmp_path, monkeypatch)

    # 1. Create two saved views
    v1_res = client.post(
        f"/api/worlds/{wid}/views",
        json={
            "name": "Living Room Overview",
            "position": {"x": 1.5, "y": 1.6, "z": -3.0},
            "target": {"x": 0.0, "y": 1.2, "z": 1.0},
            "fov_deg": 65.0,
        },
    )
    assert v1_res.status_code == 200
    v1_data = v1_res.json()
    assert v1_data["name"] == "Living Room Overview"
    assert v1_data["fov_deg"] == 65.0
    v1_id = v1_data["id"]

    v2_res = client.post(
        f"/api/worlds/{wid}/views",
        json={
            "name": "Kitchen Eye Level",
            "position": {"x": -2.0, "y": 1.6, "z": 0.0},
            "target": {"x": 1.0, "y": 1.4, "z": 0.5},
            "fov_deg": 55.0,
        },
    )
    assert v2_res.status_code == 200
    v2_id = v2_res.json()["id"]

    # 2. List views
    list_res = client.get(f"/api/worlds/{wid}/views")
    assert list_res.status_code == 200
    items = list_res.json()["items"]
    assert len(items) == 2
    names = [v["name"] for v in items]
    assert "Living Room Overview" in names
    assert "Kitchen Eye Level" in names

    # 3. Delete one view
    del_res = client.delete(f"/api/worlds/{wid}/views/{v1_id}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    # Confirm remaining
    list_res_2 = client.get(f"/api/worlds/{wid}/views")
    assert len(list_res_2.json()["items"]) == 1
    assert list_res_2.json()["items"][0]["id"] == v2_id


def test_render_endpoint_returns_png_for_saved_view(client: TestClient, tmp_path, monkeypatch):
    """T-4b.6: Render endpoint returns high-resolution still PNG for a saved camera view."""
    sid, wid = _setup(client, tmp_path, monkeypatch)

    # 1. Run reconstruction so world has a version and entities
    r = client.post(f"/api/sessions/{sid}/reconstruct")
    assert r.status_code == 200
    _wait(client, r.json()["job_id"])

    # 2. Save a client deck camera view
    view_res = client.post(
        f"/api/worlds/{wid}/views",
        json={
            "name": "Deck Hero Perspective",
            "position": {"x": 0.0, "y": 1.6, "z": -4.0},
            "target": {"x": 0.0, "y": 1.2, "z": 0.0},
            "fov_deg": 60.0,
        },
    )
    assert view_res.status_code == 200
    view_id = view_res.json()["id"]

    # 3. Request still render for saved view
    render_res = client.get(
        f"/api/worlds/{wid}/render",
        params={"view_id": view_id, "width": 1280, "height": 720},
    )
    assert render_res.status_code == 200
    assert render_res.headers["content-type"] == "image/png"
    assert "filename=" in render_res.headers.get("content-disposition", "")

    # Validate raw bytes: PNG magic signature
    png_bytes = render_res.content
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "Rendered output must be a valid PNG image"

    # Decode with Pillow to confirm exact dimensions and validity
    img = Image.open(io.BytesIO(png_bytes))
    assert img.format == "PNG"
    assert img.size == (1280, 720)
    assert img.mode == "RGB"

    # 4. Request still render for a named design option
    opt_res = client.post(
        f"/api/worlds/{wid}/options",
        json={
            "label": "Option A - Chantilly Paint",
            "base_version": "as-built",
        },
    )
    assert opt_res.status_code == 200

    render_opt = client.get(
        f"/api/worlds/{wid}/render",
        params={"view_id": view_id, "version": "Option A - Chantilly Paint", "width": 640, "height": 360},
    )
    assert render_opt.status_code == 200
    assert render_opt.headers["content-type"] == "image/png"
    img_opt = Image.open(io.BytesIO(render_opt.content))
    assert img_opt.size == (640, 360)


@pytest.fixture()
def wall_wid(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    return _target(client, tmp_path, monkeypatch, entities=[_wall("wall-1", (0.0, 0.0, 1.3))])


@pytest.mark.parametrize("params", [
    {"eye": "1,2,nan", "look_at": "0,0,0"},
    {"eye": "1,2,3", "look_at": "0,inf,0"},
    {"eye": "1,2", "look_at": "0,0,0"},
    {"eye": "1,2,three", "look_at": "0,0,0"},
    {"eye": "1e308,2,3", "look_at": "0,0,0"},
    {"eye": "1,2,3"},
    {"look_at": "0,0,0"},
    {"eye": "1,2,3", "look_at": "1,2,3"},
    {"fov": "9"},
    {"fov": "121"},
    {"fov": "nan"},
    {"eye": "1,2,3", "look_at": "0,0,0", "view_id": "any"},
])
def test_render_rejects_a_bad_fixed_camera(client: TestClient, wall_wid, params):  # noqa: F811
    assert client.get(f"/api/worlds/{wall_wid}/render", params=params).status_code == 422


def _scene(img):
    """The drawn scene without the header and camera cards, whose text differs between any two cameras."""
    return img.crop((0, 110, img.width, img.height - 70)).tobytes()


def test_render_takes_a_fixed_camera_and_caps_the_size_at_2048(client: TestClient, wall_wid):  # noqa: F811
    def draw(**params):
        res = client.get(f"/api/worlds/{wall_wid}/render", params=params)
        assert res.status_code == 200, res.text
        return Image.open(io.BytesIO(res.content))

    default = draw(width=640, height=360)
    moved = draw(width=640, height=360, eye="6,4,-6", look_at="0,0,1.3", fov=10)
    assert _scene(default) != _scene(moved)
    assert draw(width=640, height=360, fov=120).size == (640, 360)
    assert draw(width=4000, height=4000).size == (2048, 2048)


def test_render_of_an_empty_world_says_so_instead_of_drawing_nothing(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, entities=[])
    res = client.get(f"/api/worlds/{wid}/render")
    assert res.status_code == 422
    assert "no objects" in res.json()["detail"]


def _card(monkeypatch, *, metadata=None, fov=60.0):
    """Render one wall straight through the service; return (every string drawn on it, the scene without cards)."""
    world = WorldIR(id="card", metadata=metadata or {})
    world.entities["w"] = _wall("w", (0.0, 1.2, 0.0))
    texts: list[str] = []
    draw_text = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        texts.append(text)
        return draw_text(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    png = render_still_png(world, "v", {"x": 0.0, "y": 1.6, "z": -30.0}, {"x": 0.0, "y": 1.2, "z": 0.0},
                           fov_deg=fov, width=640, height=360)
    return texts, _scene(Image.open(io.BytesIO(png)))


@pytest.mark.parametrize("metadata, suffix", [
    ({"scale": {"state": "metric"}}, ")m"),
    ({"scale": {"state": "relative"}}, ") model units"),
    ({}, ") model units"),
])
def test_render_card_says_metres_only_for_a_metric_world(monkeypatch, metadata, suffix):
    texts, _ = _card(monkeypatch, metadata=metadata)
    eye = next(t for t in texts if t.startswith("Eye:"))
    assert eye.split("  |  ")[0].endswith(suffix), eye


@pytest.mark.parametrize("asked, old_limit", [(10.0, 15.0), (150.0, 140.0)])
def test_render_draws_the_fov_that_was_asked_for(monkeypatch, asked, old_limit):
    assert _card(monkeypatch, fov=asked)[1] != _card(monkeypatch, fov=old_limit)[1]


def test_render_card_has_no_character_the_font_cannot_draw(monkeypatch):
    texts, _ = _card(monkeypatch)
    font = ImageFont.load_default()
    missing = bytes(font.getmask("\uffff"))
    assert [c for t in texts for c in t if c != " " and bytes(font.getmask(c)) == missing] == []
