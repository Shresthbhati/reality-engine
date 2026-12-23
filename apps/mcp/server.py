"""MC01: a READ-ONLY MCP server over the Reality Engine HTTP API.

The server is a thin layer: permissions, versions and world access stay the
API's job. Every tool either reads a world through the API or asks the API's
own assistant endpoint to run one of its read tools, so an agent sees exactly
what the API would answer a person.

    python -m apps.mcp.server            # stdio transport

Settings (environment):
    REALITY_API_URL    base URL of the API (default http://127.0.0.1:8000)
    REALITY_API_TOKEN  bearer token, sent as Authorization; never printed

The working loop for an agent is look -> propose -> preview -> confirm -> look
again; this card only exposes the read half (MC03 adds the writing half).
"""

from __future__ import annotations

import json
import os
import re

import httpx
from mcp.server.fastmcp import FastMCP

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
    return (os.environ.get("REALITY_API_URL") or DEFAULT_API_URL).rstrip("/")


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
    # A password in the URL is sent the same way (Basic auth) but kept out of base_url, which errors and logs print.
    url = httpx.URL(api_url())
    auth = (url.username, url.password) if url.userinfo else None
    return httpx.AsyncClient(base_url=url.copy_with(userinfo=b""), headers=headers, auth=auth,
                             timeout=REQUEST_TIMEOUT_S)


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


def build_server(client: httpx.AsyncClient | None = None) -> FastMCP:
    """The MCP server. ``client`` is injected by tests (an ASGI transport over the app)."""
    http = client if client is not None else default_client()
    mcp = FastMCP("reality-engine")

    async def _api(method: str, path: str, **kwargs) -> dict:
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
        return response.json()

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

    return mcp


def main() -> None:
    """Run over stdio (the transport a desktop MCP client launches)."""
    build_server().run()


if __name__ == "__main__":
    main()
