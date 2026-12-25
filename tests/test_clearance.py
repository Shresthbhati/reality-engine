"""'How far is A from B': surface gap + centre distance, never metres without a metric scale, unknown stays unknown."""
import asyncio

import pytest

from assistant import tools
from world_ir.clearance import clearance_table
from world_ir.schema_v1 import Entity, EntityType, Geometry, Vector3
from world_ir.world_v1 import WorldIR


def _add(w, eid, name, lo=None, hi=None, pos=None, frame=None, unc=None, type=EntityType.FURNITURE):
    gids = []
    if lo is not None:
        g = Geometry(id=f"g-{eid}", bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                     quality_metrics={"uncertainty": unc} if unc else None)
        w.geometries[g.id] = g
        gids = [g.id]
    t = None
    if pos is not None:
        t = {"position": dict(zip("xyz", pos))}
    if frame:
        t = {**(t or {}), "frame_id": frame}
    w.entities[eid] = Entity(id=eid, name=name, type=type, geometry_ids=gids, transform=t)


def _room(metric=True):
    w = WorldIR(id="w", name="w")
    if metric:
        w.metadata = {"scale": {"state": "metric"}}
    _add(w, "bed", "Bed", (0, 0, 0), (2, 0.5, 1.5))
    _add(w, "wardrobe", "Wardrobe", (5, 0, 0), (6, 2, 0.5))
    _add(w, "room", "Bedroom", (-1, 0, -1), (7, 3, 4), type=EntityType.ROOM)
    return w


def test_gap_and_centre_distance_in_metres_when_metric():
    out = clearance_table(_room(), "bed", "wardrobe")
    (r,) = out["rows"]  # "bed" must not match "Bedroom"
    assert out["unit"] == r["unit"] == "m"
    assert r["gap"] == pytest.approx(3.0) and r["gap_bound"] == "lower_bound"  # boxes only over-cover
    assert r["centre_distance"] == pytest.approx((4.5**2 + 0.75**2 + 0.5**2) ** 0.5)
    assert r["gap_uncertainty"] is None and r["centre_uncertainty"] is None


def test_no_metric_scale_is_never_metres():
    out = clearance_table(_room(metric=False), "bed", "wardrobe")
    assert out["unit"] == out["rows"][0]["unit"] == "relative"


def test_recorded_uncertainty_is_combined():
    w = _room()
    _add(w, "bed", "Bed", (0, 0, 0), (2, 0.5, 1.5), unc={"position": 0.03, "dimensions": [0.08, 0.02, 0.02]})
    _add(w, "wardrobe", "Wardrobe", (5, 0, 0), (6, 2, 0.5), unc={"position": [0.03, 0.01, 0.01], "dimensions": 0.08})
    (r,) = clearance_table(w, "bed", "wardrobe")["rows"]
    assert r["centre_uncertainty"] == pytest.approx((2 * 0.03**2) ** 0.5)
    assert r["gap_uncertainty"] == pytest.approx((2 * (0.03**2 + 0.04**2)) ** 0.5)


def test_unknown_stays_unknown():
    w = _room()
    _add(w, "pc", "PC cabinet", pos=(2, 0, 0))
    _add(w, "ghost", "Ghost")
    (r,) = clearance_table(w, "bed", "pc cabinet")["rows"]
    assert r["gap"] is None and r["centre_distance"] is not None and "geometry" in r["reason"]
    (r,) = clearance_table(w, "bed", "ghost")["rows"]
    assert r["gap"] is None and r["centre_distance"] is None
    out = clearance_table(w, "bed", "sofa")
    assert out["rows"] == [] and out["unmatched"] == ["sofa"]


def test_different_frames_are_not_compared():
    w = _room()
    _add(w, "bed", "Bed", (0, 0, 0), (2, 0.5, 1.5), frame="sfm-0")
    _add(w, "wardrobe", "Wardrobe", (5, 0, 0), (6, 2, 0.5), frame="sfm-1")
    (r,) = clearance_table(w, "bed", "wardrobe")["rows"]
    assert r["gap"] is None and r["centre_distance"] is None and "frame" in r["reason"]


def test_table_without_names_skips_structure_and_is_capped():
    w = _room()
    _add(w, "door", "Door", (7, 0, 0), (8, 2, 0.1), type=EntityType.DOOR)
    out = clearance_table(w, limit=2)
    assert out["total"] == 3 and len(out["rows"]) == 2 and out["truncated"]
    assert all("room" not in (r["a"]["id"], r["b"]["id"]) for r in out["rows"])


def test_assistant_tool():
    out = tools.call_read_tool("clearance", {"a": "bed", "b": "wardrobe"}, tools.Context(world=_room(False)))
    assert out["unit"] == "relative" and out["rows"][0]["gap"] == pytest.approx(3.0)


def test_route_and_mcp_tool_are_exposed():
    pytest.importorskip("mcp")
    from apps.api.main import app
    from apps.mcp.server import build_server

    assert "/api/worlds/{world_id}/query/clearance" in app.openapi()["paths"]
    assert "clearance" in [t.name for t in asyncio.run(build_server(client=object()).list_tools())]


from tests.test_assistant_tools import _shell_world, client  # noqa: E402,F401


def test_route_and_assistant_call_on_a_committed_world(client):  # noqa: F811
    wid = _shell_world(client)
    r = client.get(f"/api/worlds/{wid}/query/clearance")
    assert r.status_code == 200, r.text
    assert r.json()["version_id"] and r.json()["unit"] in ("m", "relative")
    r = client.post(f"/api/worlds/{wid}/assistant/call", json={"tool": "clearance", "args": {"a": "nothing"}})
    assert r.status_code == 200 and r.json()["result"]["unmatched"] == ["nothing"]
