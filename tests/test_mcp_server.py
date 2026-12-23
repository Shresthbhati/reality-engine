"""MC01: the read-only MCP server over the HTTP API.

Every tool is exercised through the REAL FastAPI app behind httpx.ASGITransport --
no live server, no fixed ports, no models. The tools are thin: the API owns
permissions, versions and world access, and its own error text is what a caller
must see.
"""

from __future__ import annotations

import json
import socket
import threading
import traceback

import httpx
import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")

from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from apps.mcp.server import build_server  # noqa: E402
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


WORLD_TOOLS = {
    "list_entities": {}, "get_entity": {"entity_id": "e"}, "find": {"name": "n"},
    "measure": {"kind": "distance", "points": [[0, 0, 0], [1, 0, 0]]}, "explain": {"entity_id": "e"},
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


async def test_a_password_in_the_api_url_is_not_in_the_unreachable_error(monkeypatch):
    monkeypatch.delenv("REALITY_API_TOKEN", raising=False)
    monkeypatch.setenv("REALITY_API_URL", "http://someuser:pw-do-not-leak@127.0.0.1:1")
    with pytest.raises(ToolError) as ei:
        await build_server().call_tool("list_worlds", {})
    text = "".join(traceback.format_exception(ei.value))
    assert "127.0.0.1:1" in str(ei.value)
    assert "pw-do-not-leak" not in text and "someuser" not in text
