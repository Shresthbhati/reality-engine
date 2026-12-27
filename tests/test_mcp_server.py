"""MC01: the read-only MCP server over the HTTP API.

Every tool is exercised through the REAL FastAPI app behind httpx.ASGITransport --
no live server, no fixed ports, no models. The tools are thin: the API owns
permissions, versions and world access, and its own error text is what a caller
must see.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import traceback
from pathlib import Path

import httpx
import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")

from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402
from PIL import Image  # noqa: E402

from apps.mcp.server import anchored_view, build_server  # noqa: E402
from tests.test_adoption_safety import _target, _wall  # noqa: E402
from tests.test_reconstruction_lifecycle_semantics import client  # noqa: F401,E402


def _payload(res):
    """FastMCP returns (content, structured) for a typed tool; the structured dict is the result."""
    if isinstance(res, tuple):
        return res[1]
    if isinstance(res, list):
        return json.loads(res[0].text)
    return res


class _Harness:
    """The MCP server wired to the in-process API app."""

    def __init__(self, test_client):
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=test_client.app), base_url="http://testserver"
        )
        self.server = build_server(client=self.http)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.http.aclose()

    async def call(self, name: str, args: dict):
        return _payload(await self.server.call_tool(name, args))


@pytest.fixture()
def wall_world(client, tmp_path, monkeypatch):  # noqa: F811
    """A committed world holding one wall (no scale measurement recorded)."""
    return _target(client, tmp_path, monkeypatch, entities=[_wall("wall-1", (0.0, 0.0, 1.3))])


@pytest.fixture()
def many_world(client, tmp_path, monkeypatch):  # noqa: F811
    return _target(client, tmp_path, monkeypatch,
                   entities=[_wall(f"w{i:03d}", (float(i), 0.0, 1.3)) for i in range(60)])


async def test_list_entities_returns_the_seeded_wall(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("list_entities", {"world_id": wall_world})
    assert [e["id"] for e in out["entities"]] == ["wall-1"]
    assert out["truncated"] is False and out["total"] == 1


async def test_unknown_world_is_a_readable_error_with_the_api_message(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        with pytest.raises(ToolError, match="World not found"):
            await h.call("list_entities", {"world_id": "wld_does_not_exist"})


async def test_measure_without_scale_reports_unknown_and_no_metre_unit(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("measure", {"world_id": wall_world, "kind": "distance",
                                       "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]})
    assert out["scale_state"] == "unknown"
    assert out["unit"] != "m", "a world without a metric scale must never report metres"


@pytest.mark.parametrize("kind, points, expected_unit", [
    ("distance", [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], "model_units"),
    ("height", [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], "model_units"),
    ("elevation_difference", [[0.0, 0.0, 0.0], [0.0, 1.5, 0.0]], "model_units"),
    ("area", [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 2.0]], "model_units2"),
])
async def test_measure_all_kinds_without_scale_never_label_metres(client, wall_world, kind, points, expected_unit):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("measure", {"world_id": wall_world, "kind": kind, "points": points})
    assert out["scale_state"] == "unknown"
    assert out["unit"] == expected_unit
    assert "model units" in out["note"]
    for forbidden in ("metre", "meter", "sq m", "cubic m"):
        assert forbidden not in json.dumps(out).lower()


async def test_clearance_without_scale_reports_relative_not_metres(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("clearance", {"world_id": wall_world})
    assert out["unit"] == "relative"
    for row in out["rows"]:
        assert row["unit"] == "relative"
    for forbidden in ("metre", "meter", "sq m", "cubic m", '"m"'):
        assert forbidden not in json.dumps(out).lower()


def test_anchored_view_without_metric_scale_claims_no_metres():
    world = {
        "metadata": {"scale": {"state": "relative"}},
        "geometries": {"g1": {"bounds_min": [0.0, 0.0, 0.0], "bounds_max": [6.0, 3.0, 4.0]}},
        "entities": {
            "room": {"type": "room", "geometry_ids": ["g1"]},
            "chair": {"type": "furniture", "transform": {"position": {"x": 0.5, "y": 0.0, "z": 2.0}}},
        },
    }
    view = anchored_view(world, "chair")
    assert "model units" in view["eye_height_basis"]
    assert view["eye"][1] == pytest.approx(1.5)
    for forbidden in ("metre", "meter", " m "):
        assert forbidden not in view["eye_height_basis"].lower()


async def test_results_over_fifty_are_cut_with_truncated_and_the_total(client, many_world):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("list_entities", {"world_id": many_world})
    assert out["truncated"] is True and out["total"] == 60
    assert len(out["entities"]) == 50


async def test_list_worlds_returns_id_name_and_version(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("list_worlds", {})
    row = next(w for w in out["items"] if w["id"] == wall_world)
    assert row["name"] and "version" in row


async def test_the_api_token_never_appears_in_output_or_errors(monkeypatch):
    monkeypatch.setenv("REALITY_API_TOKEN", "tok-secret-do-not-leak")
    monkeypatch.setenv("REALITY_API_URL", "http://127.0.0.1:1")  # nothing listens: a fast, real connection error
    server = build_server()
    with pytest.raises(ToolError) as ei:
        await server.call_tool("list_worlds", {})
    assert "tok-secret-do-not-leak" not in str(ei.value)


def _one_shot_server():
    """A real socket that records one request and hangs up, so the real HTTP stack builds real headers."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    seen: list[bytes] = []

    def serve():
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(2)
            try:
                seen.append(conn.recv(65536))
            except OSError:
                pass

    threading.Thread(target=serve, daemon=True).start()
    return listener, seen


async def test_a_token_with_a_trailing_newline_is_stripped_and_never_reaches_a_traceback(monkeypatch):
    listener, seen = _one_shot_server()
    monkeypatch.setenv("REALITY_API_TOKEN", "tok-secret-do-not-leak\n")
    monkeypatch.setenv("REALITY_API_URL", f"http://127.0.0.1:{listener.getsockname()[1]}")
    try:
        with pytest.raises(ToolError) as ei:
            await build_server().call_tool("list_worlds", {})
    finally:
        listener.close()
    text = "".join(traceback.format_exception(ei.value))
    assert "tok-secret-do-not-leak" not in text
    assert "httpx." not in text, "the httpx error must not be chained"
    assert b"Bearer tok-secret-do-not-leak\r\n" in b"".join(seen)


@pytest.mark.parametrize("token", ["tok-secret\ndo-not-leak", "tok-secret-é-do-not-leak"])
def test_a_token_that_is_not_a_header_value_is_refused_without_its_value(monkeypatch, token):
    monkeypatch.setenv("REALITY_API_TOKEN", token)
    with pytest.raises(RuntimeError, match="REALITY_API_TOKEN") as ei:
        build_server()
    text = "".join(traceback.format_exception(ei.value))
    assert "tok-secret" not in text and "do-not-leak" not in text


async def test_measure_cannot_be_told_the_world_is_metric(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        tool = next(t for t in await h.server.list_tools() if t.name == "measure")
        out = await h.call("measure", {"world_id": wall_world, "kind": "distance", "scale_state": "metric",
                                       "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]})
    assert "scale_state" not in tool.inputSchema["properties"]
    assert out["scale_state"] == "unknown" and out["unit"] != "m"


@pytest.mark.parametrize("rows, total, truncated", [(199, 199, True), (200, None, True), (3, 3, False)])
async def test_list_worlds_never_reports_the_api_row_limit_as_the_total(rows, total, truncated):
    body = {"items": [{"id": f"w{i}", "name": "n", "current_version_id": None} for i in range(rows)]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        out = _payload(await build_server(client=http).call_tool("list_worlds", {}))
    assert out["total"] == total and out["truncated"] is truncated


async def _snap(h, world_id, **args):
    result = await h.server.call_tool("snapshot", {"world_id": world_id, **args})
    content = result[0] if isinstance(result, tuple) else result
    assert content[0].type == "image" and content[0].mimeType == "image/png"
    return Image.open(io.BytesIO(base64.b64decode(content[0].data))).convert("RGB")


def _scene(img):
    """The drawn scene without the header and camera cards, whose text differs between any two cameras."""
    return img.crop((0, 110, img.width, img.height - 70))


def _has_shapes(img):
    """The backdrop is one colour per row, so any row with two colours holds geometry."""
    scene = _scene(img)
    return any(len(set(scene.crop((0, y, scene.width, y + 1)).getdata())) > 1 for y in range(scene.height))


@pytest.fixture()
def far_world(client, tmp_path, monkeypatch):  # noqa: F811
    # far from the default camera: the presets have to come from the world's bounds
    return _target(client, tmp_path, monkeypatch, entities=[_wall("far", (100.0, 0.0, 50.0))])


@pytest.fixture()
def empty_world(client, tmp_path, monkeypatch):  # noqa: F811
    return _target(client, tmp_path, monkeypatch, entities=[])


async def test_snapshot_top_and_front_are_different_pictures_of_the_world(client, far_world):  # noqa: F811
    wid = far_world
    async with _Harness(client) as h:
        shots = {view: await _snap(h, wid, view=view) for view in ("iso", "top", "front", "side")}
        custom = await _snap(h, wid, view="custom", eye=[100.0, 2.0, 40.0], look_at=[100.0, 0.0, 50.0])
    assert all(_has_shapes(img) for img in [*shots.values(), custom])
    assert _scene(shots["top"]).tobytes() != _scene(shots["front"]).tobytes()


async def test_snapshot_of_an_empty_world_is_a_message_not_a_blank_picture(client, empty_world):  # noqa: F811
    async with _Harness(client) as h:
        with pytest.raises(ToolError, match="no objects"):
            await _snap(h, empty_world)


@pytest.mark.parametrize("args, message", [
    ({"view": "custom", "eye": [1.0, 2.0, float("nan")], "look_at": [0.0, 0.0, 0.0]}, "three finite numbers"),
    ({"view": "custom"}, "needs eye and look_at"),
    ({"view": "top", "eye": [1.0, 2.0, 3.0]}, "only used with view='custom'"),
    ({"version": "ver_nope"}, "not found"),
])
async def test_snapshot_bad_requests_are_readable(client, wall_world, args, message):  # noqa: F811
    async with _Harness(client) as h:
        with pytest.raises(ToolError, match=message):
            await _snap(h, wall_world, **args)


async def test_snapshot_says_what_it_does_not_show(client):  # noqa: F811
    async with _Harness(client) as h:
        tool = next(t for t in await h.server.list_tools() if t.name == "snapshot")
    assert "simplified shapes; textures and curves are not shown" in tool.description


WORLD_TOOLS = {
    "list_entities": {}, "get_entity": {"entity_id": "e"}, "find": {"name": "n"},
    "measure": {"kind": "distance", "points": [[0, 0, 0], [1, 0, 0]]}, "explain": {"entity_id": "e"},
    "snapshot": {},
}


@pytest.mark.parametrize("world_id", [
    "wld_1/archive#", "wld_1/archive?x=", "wld_1/duplicate#", "wld_1#", "wld_1?a", "a/b", "wld_1%2Farchive",
    "..", "../x", "wld 1", " wld_1", "wld_1\n", "",
])
async def test_a_world_id_that_could_change_the_path_sends_no_request(world_id):
    sent = []
    transport = httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200, json={"result": {}}))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        server = build_server(client=http)
        for tool, args in WORLD_TOOLS.items():
            with pytest.raises(ToolError, match="world_id"):
                await server.call_tool(tool, {"world_id": world_id, **args})
    assert sent == []


async def test_a_real_world_id_still_reaches_the_api(client, wall_world):  # noqa: F811
    async with _Harness(client) as h:
        out = await h.call("list_entities", {"world_id": wall_world})
    assert wall_world.startswith("wld_") and out["total"] == 1


@pytest.mark.parametrize("reply", [
    lambda echo: httpx.Response(401, json={"detail": f"bad token {echo}"}),
    lambda echo: httpx.Response(422, json={"detail": [{"input": echo}]}),
    lambda echo: httpx.Response(502, text=f"proxy saw Authorization: {echo}"),
    lambda echo: httpx.Response(502, text="x" * 490 + echo + "y" * 5000),
])
async def test_a_token_echoed_back_is_replaced_and_the_text_is_capped(reply):
    token = 'tok-secret-"do-not-leak'
    transport = httpx.MockTransport(lambda request: reply(request.headers["authorization"]))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver",
                                 headers={"Authorization": f"Bearer {token}"}) as http:
        with pytest.raises(ToolError) as ei:
            await build_server(client=http).call_tool("list_worlds", {})
    text = "".join(traceback.format_exception(ei.value))
    assert "tok-secret" not in text and "do-not-leak" not in str(ei.value)
    assert len(str(ei.value)) < 700


@pytest.mark.parametrize("url", [
    "http://someuser:pw-do-not-leak@127.0.0.1:1",
    "http://someuser@127.0.0.1:1",
    "http://someuser:pw-do-not-leak/x@127.0.0.1:1",  # unescaped "/": the parser would quote part of it as a port
])
def test_an_api_url_with_a_user_or_password_is_refused_without_printing_it(monkeypatch, url):
    monkeypatch.delenv("REALITY_API_TOKEN", raising=False)
    monkeypatch.setenv("REALITY_API_URL", url)
    with pytest.raises(RuntimeError, match="REALITY_API_URL") as ei:
        build_server()
    text = "".join(traceback.format_exception(ei.value))
    assert "pw-do-not-leak" not in text and "someuser" not in text


async def test_the_docs_list_every_tool(client):  # noqa: F811
    doc = (Path(__file__).resolve().parents[1] / "docs" / "MCP.md").read_text(encoding="utf-8")
    async with _Harness(client) as h:
        tools = await h.server.list_tools()
    assert [t.name for t in tools if f"| `{t.name}` |" not in doc] == []


# ---------------------------------------------------------------- MC03: the writing half

WRITE_TOOLS = {"propose_edit", "confirm_edit", "undo"}


async def test_write_tools_are_listed_only_when_switched_on(client, monkeypatch):  # noqa: F811
    monkeypatch.delenv("REALITY_MCP_WRITE", raising=False)
    async with _Harness(client) as h:
        assert not WRITE_TOOLS & {t.name for t in await h.server.list_tools()}
    monkeypatch.setenv("REALITY_MCP_WRITE", "1")
    async with _Harness(client) as h:
        assert WRITE_TOOLS <= {t.name for t in await h.server.list_tools()}


async def test_propose_confirm_undo_over_mcp(client, wall_world, monkeypatch):  # noqa: F811
    monkeypatch.setenv("REALITY_MCP_WRITE", "1")

    def pos():
        return client.get(f"/api/worlds/{wall_world}/worldir").json()["entities"]["wall-1"]["transform"]["position"]

    start = pos()
    async with _Harness(client) as h:
        plan = await h.call("propose_edit", {"world_id": wall_world, "command_type": "move",
                                             "entity_id": "wall-1", "params": {"position": [2, 0, 2]}})
        assert plan["preview"]["units"] == "model_units"
        assert pos() == start
        await h.call("confirm_edit", {"world_id": wall_world, "plan_id": plan["plan_id"]})
        assert pos() == {"x": 2.0, "y": 0.0, "z": 2.0}
        await h.call("undo", {"world_id": wall_world})
        assert pos() == start
        with pytest.raises(ToolError, match="API 422"):
            await h.call("propose_edit", {"world_id": wall_world, "command_type": "move",
                                          "entity_id": "ghost", "params": {"position": [1, 0, 1]}})


async def test_two_confirms_at_once_apply_at_most_one(client, wall_world, monkeypatch):  # noqa: F811
    monkeypatch.setenv("REALITY_MCP_WRITE", "1")
    async with _Harness(client) as h:
        plans = [await h.call("propose_edit", {"world_id": wall_world, "command_type": "move",
                                               "entity_id": "wall-1", "params": {"position": [n, 0, 0]}})
                 for n in (3, 4)]
        for ids in ([plans[0]["plan_id"]] * 2, [plans[0]["plan_id"], plans[1]["plan_id"]]):
            replies = await asyncio.gather(*(h.http.post(
                f"/api/worlds/{wall_world}/assistant/confirm", json={"plan_id": i}) for i in ids))
            assert sorted(r.status_code for r in replies).count(200) <= 1
            assert all(r.status_code in (200, 409) for r in replies)
    assert len(client.get(f"/api/worlds/{wall_world}/commands").json()["commands"]) == 1


async def test_write_tools_refuse_ids_that_could_change_the_path(monkeypatch):
    monkeypatch.setenv("REALITY_MCP_WRITE", "1")
    sent = []
    transport = httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200, json={"result": {}}))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        server = build_server(client=http)
        for tool, args in (("propose_edit", {"command_type": "delete", "entity_id": "e"}),
                           ("confirm_edit", {"plan_id": "p"}), ("undo", {})):
            with pytest.raises(ToolError, match="world_id"):
                await server.call_tool(tool, {"world_id": "wld_1/archive#", **args})
    assert sent == []
