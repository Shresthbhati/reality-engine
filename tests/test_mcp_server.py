"""MC01: the read-only MCP server over the HTTP API.

Every tool is exercised through the REAL FastAPI app behind httpx.ASGITransport --
no live server, no fixed ports, no models. The tools are thin: the API owns
permissions, versions and world access, and its own error text is what a caller
must see.
"""

from __future__ import annotations

import json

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
