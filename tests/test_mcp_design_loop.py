"""MC04: design with numbers -- generators, check, and the look / change / check / undo loop over MCP."""

from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")

from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from apps.api.routes_worlds_commands import apply_command  # noqa: E402
from apps.mcp.server import build_server  # noqa: E402
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Vector3  # noqa: E402
from world_ir.world_v1 import WorldIR  # noqa: E402
from tests.test_mcp_server import _Harness, wall_world  # noqa: F401,E402
from tests.test_reconstruction_lifecycle_semantics import client  # noqa: F401,E402

GENERATORS = {"create_room", "create_corridor", "create_city", "create_apartment",
              "create_building", "create_district"}
ROOM = {"name": "study", "width_m": 4.0, "depth_m": 3.0, "height_m": 2.7}


@pytest.fixture()
def empty_world(client, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    monkeypatch.setenv("REALITY_MCP_WRITE", "1")
    import apps.api.worldstore_service as ws_svc

    ws_svc._store = None
    return client.post("/api/worlds", json={"name": "Design"}).json()["id"]


async def test_full_design_loop(client, empty_world):  # noqa: F811
    w = empty_world
    async with _Harness(client) as h:
        made = await h.call("create_room", {"world_id": w, **ROOM})
        assert made["room_entity_id"] == "study-room"
        # A generator records no scale measurement; a person (here the test) does.
        assert client.post(f"/api/worlds/{w}/measurements", json={
            "kind": "distance", "points": [[0, 0, 0], [4, 0, 0]], "scale_state": "authored",
            "method": "authored room width"}).status_code == 201
        picture = await h.server.call_tool("snapshot", {"world_id": w, "view": "top"})
        assert picture

        async def edit(command, **kwargs):
            plan = await h.call("propose_edit", {"world_id": w, "command_type": command, **kwargs})
            await h.call("confirm_edit", {"world_id": w, "plan_id": plan["plan_id"]})
            return plan["operation"]["entity_id"]

        table = await edit("create", params={"catalog_id": "cc0-table-dining", "position": [2, 0, -1.5]})

        async def table_clashes():
            out = await h.call("check", {"world_id": w})
            assert "automated" in out["note"]
            return [r for r in out["results"] if r["source"] == "clash"
                    and table in (r["entity_a_id"], r["entity_b_id"])]

        assert await table_clashes() == []
        await edit("move", entity_id=table, params={"position": [0, 0, -1.5]})  # into the west wall
        found = await table_clashes()
        assert found and found[0]["penetration_depth_m"] > 0
        await h.call("undo", {"world_id": w})
        assert await table_clashes() == []


async def test_check_without_metric_scale_yields_no_metres_and_says_unknown(client, empty_world):  # noqa: F811
    async with _Harness(client) as h:
        await h.call("create_room", {"world_id": empty_world, **ROOM})
        await h.call("create_room", {"world_id": empty_world, **ROOM, "name": "twin"})  # same spot: overlaps
        out = await h.call("check", {"world_id": empty_world})
    assert out["scale_state"] == "unknown"
    assert any(r["source"] == "clash" for r in out["results"])
    text = json.dumps(out)
    for metres in ("_m\"", "_m2", "_m3", "\"m\"", "m³"):
        assert metres not in text, metres
    assert {"life_safety", "clearance", "validation"} <= {u["source"] for u in out["unknown"]}


async def test_a_generator_refuses_metres_on_a_captured_world_without_scale(client, wall_world, monkeypatch):  # noqa: F811
    monkeypatch.setenv("REALITY_MCP_WRITE", "1")
    before = client.get(f"/api/worlds/{wall_world}").json()["current_version_id"]
    async with _Harness(client) as h:
        with pytest.raises(ToolError, match="metric scale"):
            await h.call("create_room", {"world_id": wall_world, **ROOM})
    assert client.get(f"/api/worlds/{wall_world}").json()["current_version_id"] == before


async def test_generator_limits_come_from_the_api(client, empty_world):  # noqa: F811
    async with _Harness(client) as h:
        with pytest.raises(ToolError, match="API 422.*positive"):
            await h.call("create_room", {"world_id": empty_world, **ROOM, "width_m": -1})


async def test_generators_are_write_tools_and_check_is_not(monkeypatch):
    sent = []
    transport = httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200, json={}))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        monkeypatch.delenv("REALITY_MCP_WRITE", raising=False)
        names = {t.name for t in await build_server(client=http).list_tools()}
        assert "check" in names and not GENERATORS & names
        monkeypatch.setenv("REALITY_MCP_WRITE", "1")
        server = build_server(client=http)
        listed = {t.name: " ".join(t.description.split()) for t in await server.list_tools()}
        assert all("Changes the world at once" in listed[name] for name in GENERATORS)
        for tool, args in (("check", {}), ("create_room", ROOM)):
            with pytest.raises(ToolError, match="world_id"):
                await server.call_tool(tool, {"world_id": "wld_1/archive#", **args})
    assert sent == []


async def test_unreachable_api_does_not_reveal_the_server_address():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse), base_url="http://secret-host:9000") as http:
        with pytest.raises(ToolError, match="unreachable") as caught:
            await build_server(client=http).call_tool("list_worlds", {})
    assert "secret-host" not in str(caught.value) and "9000" not in str(caught.value)


# ------------------------------------------------------------------ an edit moves the stored box, not only the position

TABLE = {"catalog_id": "cc0-table-dining"}  # 1.8 wide, 0.9 deep, 0.76 high


def _box(world, eid="e"):
    (gid,) = world.entities[eid].geometry_ids
    g = world.geometries[gid]
    return [*(round(getattr(g.bounds_min, a), 6) for a in "xyz"), *(round(getattr(g.bounds_max, a), 6) for a in "xyz")]


def _thing(lo, hi, position=None, **geometry) -> WorldIR:
    world = WorldIR(id="w")
    world.geometries["g"] = Geometry(id="g", type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                                     **geometry)
    world.entities["e"] = Entity(id="e", name="e", type=EntityType.UNKNOWN, geometry_ids=["g"],
                                 transform={"position": dict(zip("xyz", position))} if position else None)
    return world


def test_create_puts_the_base_centre_at_the_position_and_turns_the_box():
    world = WorldIR(id="w")
    apply_command(world, "create", "e", {**TABLE, "position": [2, 0, -1.5]})
    assert _box(world) == [1.1, 0, -1.95, 2.9, 0.76, -1.05]
    apply_command(world, "create", "t", {**TABLE, "position": [2, 0, -1.5], "yaw_deg": 90})
    assert _box(world, "t") == [1.55, 0, -2.4, 2.45, 0.76, -0.6]


@pytest.mark.parametrize("up,want", [([0, 0, 1], [1.1, 2.55, 0, 2.9, 3.45, 0.76]),
                                     ([0, -1, 0], [1.1, 2.24, -0.45, 2.9, 3.0, 0.45])])
def test_create_stands_the_box_along_the_worlds_up_axis(up, want):
    world = WorldIR(id="w", metadata={"compiled_from": {"up": up}})
    apply_command(world, "create", "e", {**TABLE, "position": [2, 3, 0]})
    assert _box(world) == want


@pytest.mark.parametrize("command", ["move", "transform"])
def test_move_shifts_the_box_and_leaves_the_old_geometry_as_it_was(command):
    world = _thing((2.5, 0.7, 1.8), (3.5, 1.3, 2.2), position=(3, 1, 2))
    world.entities["other"] = Entity(id="other", name="o", type=EntityType.UNKNOWN, geometry_ids=["g"])
    apply_command(world, command, "e", {"position": [4, 1, 0]})
    assert _box(world) == [3.5, 0.7, -0.2, 4.5, 1.3, 0.2]
    assert world.entities["e"].geometry_ids != ["g"] and _box(world, "other") == [2.5, 0.7, 1.8, 3.5, 1.3, 2.2]


def test_move_without_a_recorded_position_measures_from_the_box_centre():
    world = _thing((0, 0, 0), (2, 1, 2))
    apply_command(world, "move", "e", {"position": [5, 0.5, 5]})
    assert _box(world) == [4, 0, 4, 6, 1, 6]


def test_rotate_takes_the_hull_and_does_not_grow():
    world = _thing((0, 0, 0), (2, 1, 1), position=(1, 0.5, 0.5))
    apply_command(world, "rotate", "e", {"yaw_deg": 45})
    half = 1.5 * math.cos(math.pi / 4)
    assert _box(world) == pytest.approx([1 - half, 0, 0.5 - half, 1 + half, 1, 0.5 + half], abs=1e-5)
    apply_command(world, "rotate", "e", {"yaw_deg": 45})
    apply_command(world, "move", "e", {"position": [11, 0.5, 0.5]})
    apply_command(world, "rotate", "e", {"yaw_deg": 0})
    assert _box(world) == [10, 0, 0, 12, 1, 1]


def test_replace_stands_the_new_item_where_the_old_one_stood():
    world = _thing((2.5, 0.0, 1.8), (3.5, 1.0, 2.2), position=(3, 0.5, 2))  # scanned: position is the centre
    apply_command(world, "replace", "e", TABLE)
    assert world.entities["e"].transform["position"] == {"x": 3.0, "y": 0.0, "z": 2.0}
    assert _box(world) == [2.1, 0, 1.55, 3.9, 0.76, 2.45]


def test_a_mesh_or_point_geometry_is_left_where_it_is():
    world = _thing((0, 0, 0), (1, 1, 1), position=(0.5, 0.5, 0.5), data_uri="sha256://abc")
    apply_command(world, "move", "e", {"position": [9, 0.5, 0.5]})
    apply_command(world, "rotate", "e", {"yaw_deg": 45})
    assert world.entities["e"].geometry_ids == ["g"] and _box(world) == [0, 0, 0, 1, 1, 1]


async def test_undo_and_redo_bring_the_box_back_and_forth(client, empty_world):  # noqa: F811
    async with _Harness(client) as h:
        await h.call("create_room", {"world_id": empty_world, **ROOM})
    assert client.post(f"/api/worlds/{empty_world}/measurements", json={
        "kind": "distance", "points": [[0, 0, 0], [4, 0, 0]], "scale_state": "authored",
        "method": "authored room width"}).status_code == 201

    def boxes():
        world = client.get(f"/api/worlds/{empty_world}/worldir").json()
        return [world["geometries"][g]["bounds_min"] for g in world["entities"]["ent_t"]["geometry_ids"]]

    def run(command, params):
        assert client.post(f"/api/worlds/{empty_world}/commands", json={
            "command_type": command, "entity_id": "ent_t", "params": params}).status_code == 201
        return boxes()

    seen = [run("create", {**TABLE, "position": [2, 0, -1.5]}), run("move", {"position": [1, 0, -1.5]}),
            run("rotate", {"yaw_deg": 90})]
    assert seen[0] != seen[1] != seen[2]
    for want in (seen[1], seen[0]):
        assert client.post(f"/api/worlds/{empty_world}/undo").status_code == 200
        assert boxes() == want
    for want in (seen[1], seen[2]):
        assert client.post(f"/api/worlds/{empty_world}/redo").status_code == 200
        assert boxes() == want


async def test_a_preview_says_when_stored_points_will_not_move(client, wall_world, monkeypatch):  # noqa: F811
    from tests.test_adoption_safety import _commit

    monkeypatch.setenv("REALITY_MCP_WRITE", "1")

    def add(world):
        scan = _thing((0, 0, 0), (1, 1, 1), position=(0.5, 0.5, 0.5), data_uri="sha256://abc")
        world.entities.update(scan.entities)
        world.geometries.update(scan.geometries)

    await asyncio.to_thread(_commit, wall_world, add)
    async with _Harness(client) as h:
        plan = await h.call("propose_edit", {"world_id": wall_world, "command_type": "move", "entity_id": "e",
                                             "params": {"position": [2, 0.5, 0.5]}})
    assert any("not moved" in w for w in plan["warnings"])
