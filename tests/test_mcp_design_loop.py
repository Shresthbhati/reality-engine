"""MC04: design with numbers -- generators, check, and the look / change / check / undo loop over MCP."""

from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")

from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from apps.mcp.server import build_server  # noqa: E402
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


@pytest.mark.xfail(strict=True, reason="clash engine reads stored boxes, which ignore an entity's position and "
                                       "moves; needs engine/pipeline/clash_detection.py, outside MC04's files")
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


async def test_check_withholds_clashes_it_cannot_place(client, empty_world):  # noqa: F811
    async with _Harness(client) as h:
        await h.call("create_room", {"world_id": empty_world, **ROOM})
        assert client.post(f"/api/worlds/{empty_world}/measurements", json={
            "kind": "distance", "points": [[0, 0, 0], [4, 0, 0]], "scale_state": "authored",
            "method": "authored room width"}).status_code == 201
        plan = await h.call("propose_edit", {"world_id": empty_world, "command_type": "create",
                                             "params": {"catalog_id": "cc0-table-dining", "position": [2, 0, -1.5]}})
        await h.call("confirm_edit", {"world_id": empty_world, "plan_id": plan["plan_id"]})
        table = plan["operation"]["entity_id"]
        out = await h.call("check", {"world_id": empty_world})
    assert not [r for r in out["results"] if table in (r.get("entity_a_id"), r.get("entity_b_id"))]
    assert any(u["source"] == "clash" and table in u["entity_ids"] for u in out["unknown"])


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
