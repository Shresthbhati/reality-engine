"""MC01: an MCP server over the Reality Engine HTTP API, read-only unless writing is switched on.

The server is a thin layer: permissions, versions and world access stay the
API's job. Every tool either reads a world through the API or asks the API's
own assistant endpoint to run one of its read tools, so an agent sees exactly
what the API would answer a person.

    python -m apps.mcp.server            # stdio transport

Settings (environment):
    REALITY_API_URL    base URL of the API (default http://127.0.0.1:8000); no user name or password in it
    REALITY_API_TOKEN  bearer token, sent as Authorization; never printed
    REALITY_MCP_WRITE  "1" adds propose_edit, confirm_edit and undo (MC03)

The working loop for an agent is look -> propose -> preview -> confirm -> look
again. Only confirm_edit changes a world, and only with a plan the API stored.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Literal

import httpx
from mcp.server.fastmcp import FastMCP, Image

#: The API this server talks to when REALITY_API_URL is unset.
DEFAULT_API_URL = "http://127.0.0.1:8000"
#: Every list-shaped answer is cut here (with ``truncated: true`` and the total).
MAX_ITEMS = 50
#: A tool call is a local HTTP round trip; a long reconstruction is NOT done here, so this is generous.
REQUEST_TIMEOUT_S = 60.0
#: GET /api/worlds returns at most this many rows and gives no count or next page.
API_WORLD_LIMIT = 200
#: An API error text is cut here; a proxy can answer with a whole page.
MAX_ERROR_CHARS = 500


def api_url() -> str:
    url = (os.environ.get("REALITY_API_URL") or DEFAULT_API_URL).rstrip("/")
    # Checked on the raw text: a password with an unescaped "/" parses as a port, and the parser's error quotes it.
    if "@" in url:
        raise RuntimeError("REALITY_API_URL must not contain a user name or password ('@'); "
                           "use REALITY_API_TOKEN")
    return url


def api_token() -> str | None:
    token = (os.environ.get("REALITY_API_TOKEN") or "").strip()
    if not (token.isascii() and token.isprintable()):
        # Say what is wrong, never the value: the HTTP stack's own error would quote it.
        raise RuntimeError("REALITY_API_TOKEN is not a valid header value (control or non-ASCII characters)")
    return token or None


def default_client() -> httpx.AsyncClient:
    """The real HTTP client. The token lives only in the header, never in a return value or an error."""
    token = api_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.AsyncClient(base_url=api_url(), headers=headers, timeout=REQUEST_TIMEOUT_S)


def _world_path(world_id: str, tail: str) -> str:
    """The API path of one world. An id that could change the path ("x/archive#") is refused before any request."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", world_id):
        raise RuntimeError("world_id may only contain letters, digits, '_' and '-'")
    return f"/api/worlds/{world_id}{tail}"


def _safe_error(text: str, authorization: str) -> str:
    """API/proxy error text with our credential removed (they can echo it), then cut."""
    secret = authorization.partition(" ")[2] or authorization
    if secret:
        for form in (secret, json.dumps(secret)[1:-1], repr(secret)[1:-1]):
            text = text.replace(form, "[redacted]")
    return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS] + "..."


def _capped(items: list, total: int | None = None) -> dict:
    """Cut a list to MAX_ITEMS, saying so and keeping the real total."""
    total = len(items) if total is None else total
    return {"items": items[:MAX_ITEMS], "truncated": total > MAX_ITEMS, "total": total}


#: Direction from the middle of the world to the camera for each preset (Y is up).
#: render_service takes its sideways axis from world up, so "top" leans slightly instead of looking straight down.
PRESET_DIRECTIONS = {"iso": (1.0, 1.0, -1.0), "top": (0.0, 1.0, -0.02),
                     "front": (0.0, 0.0, -1.0), "side": (1.0, 0.0, 0.0)}


def _vec(value) -> list[float]:
    if isinstance(value, dict):
        return [float(value.get(axis) or 0.0) for axis in "xyz"]
    return [float(c) for c in value]


def _preset_camera(world: dict, view: str) -> dict:
    """eye/look_at framing the world's bounds; {} for an empty world (the render route then says why)."""
    geometries = world.get("geometries") or {}
    points: list[list[float]] = []
    for entity in (world.get("entities") or {}).values():
        box = next((g for g in (geometries.get(i) for i in entity.get("geometry_ids") or [])
                    if g and g.get("bounds_min") and g.get("bounds_max")), None)
        if box:
            points += [_vec(box["bounds_min"]), _vec(box["bounds_max"])]
        else:
            # ponytail: no stored bounds, so frame 1.5 units around the position the renderer draws it at
            at = _vec((entity.get("transform") or {}).get("position") or {})
            points += [[c - 1.5 for c in at], [c + 1.5 for c in at]]
    if not points:
        return {}
    low = [min(p[i] for p in points) for i in range(3)]
    high = [max(p[i] for p in points) for i in range(3)]
    middle = [(a + b) / 2 for a, b in zip(low, high)]
    distance = max(1.0, 1.1 * math.dist(low, high))  # 2.2 bounding radii: the whole sphere fits a 60 degree view
    direction = PRESET_DIRECTIONS[view]
    length = math.hypot(*direction)
    eye = [m + d / length * distance for m, d in zip(middle, direction)]
    return {"eye": ",".join(map(str, eye)), "look_at": ",".join(map(str, middle))}


def build_server(client: httpx.AsyncClient | None = None) -> FastMCP:
    """The MCP server. ``client`` is injected by tests (an ASGI transport over the app)."""
    http = client if client is not None else default_client()
    mcp = FastMCP("reality-engine")

    async def _request(method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = await http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            # Never echo headers (the token), and drop the chain: the httpx error can carry them.
            raise RuntimeError(
                f"Reality Engine API is unreachable at {http.base_url} ({type(exc).__name__})"
            ) from None
        if response.status_code >= 400:
            # The API's own message is the one the caller must see (404 "World not found", 422 ...).
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            message = str(detail if detail is not None else response.text)
            raise RuntimeError(f"API {response.status_code}: "
                               f"{_safe_error(message, http.headers.get('authorization', ''))}")
        return response

    async def _api(method: str, path: str, **kwargs) -> dict:
        return (await _request(method, path, **kwargs)).json()

    async def _assistant(world_id: str, tool: str, args: dict) -> dict:
        body = await _api("POST", _world_path(world_id, "/assistant/call"), json={"tool": tool, "args": args})
        return body["result"]

    @mcp.tool()
    async def list_worlds() -> dict:
        """List the worlds on this machine: id, name and current version. Read-only."""
        body = await _api("GET", "/api/worlds")
        rows = [{"id": w.get("id"), "name": w.get("name"), "version": w.get("current_version_id")}
                for w in body.get("items", [])]
        if len(rows) >= API_WORLD_LIMIT:
            return {"items": rows[:MAX_ITEMS], "truncated": True, "total": None}
        return _capped(rows)

    @mcp.tool()
    async def list_entities(world_id: str, type: str | None = None, limit: int = MAX_ITEMS) -> dict:
        """List a world's entities, optionally filtered by entity type (e.g. "wall"). Cut at 50."""
        effective = max(1, min(int(limit), MAX_ITEMS))
        args: dict = {"limit": effective, "offset": 0}
        if type is not None:
            args["kind"] = type
        out = await _assistant(world_id, "list_entities", args)
        entities = out.get("entities", [])
        total = int(out.get("total", len(entities)))
        return {"entities": entities, "total": total,
                "truncated": total > int(out.get("offset", 0)) + len(entities),
                "offset": out.get("offset", 0), "limit": out.get("limit", effective)}

    @mcp.tool()
    async def get_entity(world_id: str, entity_id: str) -> dict:
        """One entity's full record: provenance, confidence, evidence, bounds and stored spec."""
        return await _assistant(world_id, "get_entity", {"entity_id": entity_id})

    @mcp.tool()
    async def find(world_id: str, name: str) -> dict:
        """Find entities by exact or partial name (case-insensitive). Matches are cut at 50."""
        out = await _assistant(world_id, "find_by_name", {"name": name})
        matches = out.get("matches", [])
        return {"query": out.get("query", name), "exact": out.get("exact", 0),
                **_capped(matches)}

    @mcp.tool()
    async def measure(world_id: str, kind: str, points: list) -> dict:
        """Measure distance/height/area/elevation_difference between points: value, unit and scale_state.

        The unit is metres ONLY when the world's own scale is metric; a caller cannot declare it.
        Otherwise the value is in model units and scale_state says so.
        """
        return await _assistant(world_id, "measure", {"kind": kind, "points": points})

    @mcp.tool()
    async def explain(world_id: str, entity_id: str) -> dict:
        """Plain-text account of where an entity's facts came from (unrecorded facts stay unknown)."""
        return await _assistant(world_id, "explain_provenance", {"entity_id": entity_id})

    @mcp.tool()
    async def snapshot(world_id: str, view: Literal["iso", "top", "front", "side", "custom"] = "iso",
                       eye: list[float] | None = None, look_at: list[float] | None = None,
                       version: str | None = None):
        """A PNG picture of a world: simplified shapes; textures and curves are not shown, so do not judge colour from it.

        view is a preset framed on the world's bounds, or "custom" with eye and look_at as [x, y, z] (Y is up).
        """
        if view == "custom":
            if eye is None or look_at is None:
                raise RuntimeError("view='custom' needs eye and look_at, each [x, y, z]")
        elif eye is not None or look_at is not None:
            raise RuntimeError("eye and look_at are only used with view='custom'")
        params: dict = {} if version is None else {"version": version}
        if view == "custom":
            params.update(eye=",".join(map(str, eye)), look_at=",".join(map(str, look_at)))
        else:
            world = await _api("GET", _world_path(world_id, "/worldir"), params=params)
            params.update(_preset_camera(world, view))
        response = await _request("GET", _world_path(world_id, "/render"), params=params)
        return Image(data=response.content, format="png")

    if os.environ.get("REALITY_MCP_WRITE") != "1":
        return mcp

    @mcp.tool()
    async def propose_edit(world_id: str,
                           command_type: Literal["move", "rotate", "transform", "replace", "surface_finish",
                                                 "delete", "create"],
                           entity_id: str | None = None, params: dict | None = None) -> dict:
        """Preview one edit and get a plan_id. Changes nothing until confirm_edit.

        params: move {position:[x,y,z]} or {dx,dy,dz}; rotate {yaw_deg}; replace {catalog_id};
        create {catalog_id, position, yaw_deg} (no entity_id). Lengths are world units: metres
        only if the preview says units "m".
        """
        op = {"op": "entity_command", "command_type": command_type, "params": params or {}}
        if entity_id is not None:
            op["entity_id"] = entity_id
        return await _assistant(world_id, "propose_edit", {"operation": op})

    @mcp.tool()
    async def confirm_edit(world_id: str, plan_id: str) -> dict:
        """Apply a proposed plan as a new version. A plan works once, and only while the world is unchanged."""
        return await _api("POST", _world_path(world_id, "/assistant/confirm"), json={"plan_id": plan_id})

    @mcp.tool()
    async def undo(world_id: str) -> dict:
        """Undo the latest edit if an agent made it; a person's edit is left alone."""
        return await _api("POST", _world_path(world_id, "/undo"), params={"agent_only": "true"})

    return mcp


def main() -> None:
    """Run over stdio (the transport a desktop MCP client launches)."""
    build_server().run()


if __name__ == "__main__":
    main()
