"""Anchored room views: one camera per anchor (chair, curtain, door, bed) framing the same room.

The pure function is ``apps.mcp.server.anchored_view(world, anchor_id)``; the snapshot tool exposes it as
``view="anchor"``. A missing anchor is an error, never a guessed position.
"""

from __future__ import annotations

import math

import httpx
import pytest

pytest.importorskip("mcp")

from apps.mcp.server import anchored_view, build_server  # noqa: E402

ROOM_MIN = (0.0, 0.0, 0.0)
ROOM_MAX = (4.0, 2.7, 3.0)
ROOM_CENTRE = (2.0, 1.35, 1.5)


def _entity(eid, position, *, etype="furniture", geometry=None):
    entity = {"id": eid, "type": etype, "name": eid, "geometry_ids": [geometry] if geometry else []}
    if position is not None:
        entity["transform"] = {"position": {"x": position[0], "y": position[1], "z": position[2]}}
    return entity


def _box(gid, lo, hi):
    return gid, {"id": gid, "bounds_min": dict(zip("xyz", lo)), "bounds_max": dict(zip("xyz", hi))}


def _world(*, metric=True, entities=(), geometries=None, room=True):
    ents = {e["id"]: e for e in entities}
    geos = dict(geometries or {})
    if room:
        gid, geo = _box("room-geo", ROOM_MIN, ROOM_MAX)
        geos[gid] = geo
        ents["room-1"] = _entity("room-1", None, etype="room", geometry="room-geo")
    world = {"entities": ents, "geometries": geos}
    world["metadata"] = {"scale": {"state": "metric" if metric else "unknown"}}
    return world


def _room_world(metric=True):
    return _world(metric=metric, entities=[
        _entity("chair-1", (1.0, 0.45, 2.0)),
        _entity("curtain-1", (0.0, 1.5, 1.0)),       # on the x=0 wall
        _entity("door-1", (2.0, 1.0, 3.0)),          # on the z=3 wall
        _entity("bed-1", (3.5, 0.3, 0.5)),
    ])


def _basis(eye, look):
    """Independent camera basis (forward, right, up) for the check below; Y is up."""
    def sub(a, b):
        return [x - y for x, y in zip(a, b)]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def norm(a):
        n = math.sqrt(dot(a, a))
        return [x / n for x in a]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    f = norm(sub(look, eye))
    r = norm(cross(f, [0.0, 1.0, 0.0]))
    return f, r, cross(r, f), sub, dot


def _in_front(eye, look, corner):
    f, _, _, sub, dot = _basis(eye, look)
    return dot(sub(corner, eye), f) > 1e-3


def _fits(eye, look, fov_deg, corner, aspect=16 / 9):
    """Does this corner fall inside the vertical fov (and aspect-scaled horizontal)?"""
    f, r, u, sub, dot = _basis(eye, look)
    d = sub(corner, eye)
    z = dot(d, f)
    tan_v = math.tan(math.radians(fov_deg) / 2)
    return abs(dot(d, u)) / z <= tan_v + 1e-9 and abs(dot(d, r)) / z <= tan_v * aspect + 1e-9


def test_missing_anchor_is_a_clear_error_not_a_guess():
    with pytest.raises(ValueError, match="no entity 'chair-404'"):
        anchored_view(_room_world(), "chair-404")


def test_anchor_without_a_position_or_bounds_is_refused():
    world = _world(entities=[_entity("bed-1", None)])
    with pytest.raises(ValueError, match="bed-1.*no position"):
        anchored_view(world, "bed-1")


def test_world_without_any_bounds_is_refused():
    world = _world(entities=[_entity("chair-1", (1.0, 0.45, 2.0))], room=False)
    with pytest.raises(ValueError, match="no bounds"):
        anchored_view(world, "chair-1")


def test_eye_sits_at_the_anchor_xz_and_the_target_is_the_room_centre():
    view = anchored_view(_room_world(), "chair-1")
    assert view["eye"][0] == pytest.approx(1.0) and view["eye"][2] == pytest.approx(2.0)
    assert view["look_at"] == pytest.approx(list(ROOM_CENTRE))


def test_metric_world_uses_a_real_eye_height_above_the_floor():
    view = anchored_view(_room_world(metric=True), "chair-1")
    assert view["eye"][1] == pytest.approx(1.6)
    assert "metric" in view["eye_height_basis"]


def test_unknown_scale_world_puts_the_eye_proportional_to_room_height():
    view = anchored_view(_room_world(metric=False), "chair-1")
    assert view["eye"][1] == pytest.approx(0.5 * ROOM_MAX[1])  # floor at 0, half the room height
    assert "room height" in view["eye_height_basis"]


def test_proportional_eye_scales_with_the_room_not_with_metres():
    small = _world(metric=False, entities=[_entity("chair-1", (1.0, 0.45, 2.0))])
    gid, geo = _box("room-geo", ROOM_MIN, (4.0, 5.4, 3.0))
    tall = _world(metric=False, room=False, entities=[_entity("chair-1", (1.0, 0.45, 2.0)),
                                                       _entity("room-1", None, etype="room", geometry=gid)],
                  geometries={gid: geo})
    assert anchored_view(tall, "chair-1")["eye"][1] == pytest.approx(2 * anchored_view(small, "chair-1")["eye"][1])


@pytest.mark.parametrize("anchor", ["chair-1", "curtain-1", "door-1", "bed-1"])
def test_every_room_corner_in_front_of_the_camera_fits_the_returned_fov(anchor):
    view = anchored_view(_room_world(), anchor)
    corners = [[x, y, z] for x in (ROOM_MIN[0], ROOM_MAX[0]) for y in (ROOM_MIN[1], ROOM_MAX[1])
               for z in (ROOM_MIN[2], ROOM_MAX[2])]
    in_front = [c for c in corners if _in_front(view["eye"], view["look_at"], c)]
    assert view["corners_in_view"] == len(in_front)
    assert view["corners_behind"] == len(corners) - len(in_front)
    assert 10.0 <= view["fov_deg"] <= 120.0
    if view["framed"]:
        assert all(_fits(view["eye"], view["look_at"], view["fov_deg"], c) for c in in_front)
    else:
        assert view["fov_deg"] == 120.0  # it says it cannot, and uses the widest allowed lens


def test_a_view_from_the_near_side_frames_the_far_side_and_reports_the_corners_behind():
    world = _world(entities=[_entity("chair-1", (0.5, 0.45, 1.5))])
    view = anchored_view(world, "chair-1")
    assert view["framed"] is True
    assert view["corners_behind"] == 4          # the four corners on the chair's own wall are behind it
    assert view["fov_deg"] < 120.0


def test_a_curtain_on_the_wall_sees_the_far_side_only():
    view = anchored_view(_room_world(), "curtain-1")
    assert view["corners_behind"] == 2   # the two corners on the curtain's own wall
    assert view["corners_in_view"] == 6


def test_anchor_over_the_room_centre_has_no_horizon_to_frame():
    world = _world(entities=[_entity("chair-1", ROOM_CENTRE)])
    with pytest.raises(ValueError, match="over the room centre"):
        anchored_view(world, "chair-1")


def test_room_bounds_fall_back_to_all_geometry_when_there_is_no_room_entity():
    world = _world(room=False, entities=[_entity("chair-1", (1.0, 0.45, 2.0), geometry="g1")],
                   geometries=dict([_box("g1", (0.0, 0.0, 0.0), (4.0, 2.7, 3.0))]))
    assert anchored_view(world, "chair-1")["look_at"] == pytest.approx(list(ROOM_CENTRE))


async def test_snapshot_view_anchor_sends_the_anchored_camera_to_the_render_route():
    seen = {}
    world = _room_world()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/worldir"):
            return httpx.Response(200, json=world)
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, content=_png(), headers={"content-type": "image/png"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        await build_server(client=http).call_tool(
            "snapshot", {"world_id": "w1", "view": "anchor", "anchor_id": "door-1"})
    expected = anchored_view(world, "door-1")
    assert seen["params"]["eye"] == ",".join(map(str, expected["eye"]))
    assert seen["params"]["look_at"] == ",".join(map(str, expected["look_at"]))
    assert float(seen["params"]["fov"]) == pytest.approx(expected["fov_deg"])


async def test_snapshot_anchor_that_is_not_in_the_world_renders_nothing():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json=_room_world())

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        with pytest.raises(Exception, match="no entity 'sofa-9'"):
            await build_server(client=http).call_tool(
                "snapshot", {"world_id": "w1", "view": "anchor", "anchor_id": "sofa-9"})
    assert not any(path.endswith("/render") for path in calls)


def _png() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()
