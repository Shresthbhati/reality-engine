# MCP server (AI agents drive Reality Engine)

`apps/mcp/server.py` is a **read-only** [MCP](https://modelcontextprotocol.io) server over the Reality Engine
HTTP API. It is a thin layer: permissions, versions and world access stay the API's job.

## Start

```powershell
pip install -e ".[agent]"          # mcp 1.x (FastMCP)
python -m apps.mcp.server         # stdio transport; the client launches it
```

The API must be running (it is what the tools call):

```powershell
uvicorn apps.api.main:app --port 8000
```

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `REALITY_API_URL` | API base URL; refused if it contains a user name or password (`@`) | `http://127.0.0.1:8000` |
| `REALITY_API_TOKEN` | bearer token sent to the API | unset |

The token is only ever sent in the `Authorization` header; it is not printed in tool results or errors.

## Client configuration (ready to paste)

Claude Desktop / any MCP client that reads a JSON config:

```json
{
  "mcpServers": {
    "reality-engine": {
      "command": "python",
      "args": ["-m", "apps.mcp.server"],
      "cwd": "C:/path/to/reality-engine",
      "env": {
        "REALITY_API_URL": "http://127.0.0.1:8000",
        "REALITY_API_TOKEN": ""
      }
    }
  }
}
```

## Tools (read-only)

| Tool | Arguments | Returns |
|---|---|---|
| `list_worlds` | - | id, name, current version per world (cut at 50; `total` is `null` when the API's 200-row limit is reached) |
| `list_entities` | `world_id`, `type?`, `limit=50` | entities, total, `truncated` (cut at 50) |
| `get_entity` | `world_id`, `entity_id` | full record: provenance, confidence, evidence, bounds, spec |
| `find` | `world_id`, `name` | exact/partial name matches (cut at 50) |
| `measure` | `world_id`, `kind`, `points` | value, unit, `scale_state` (metres only when the world's scale is metric) |
| `explain` | `world_id`, `entity_id` | plain-text provenance account |
| `snapshot` | `world_id`, `view="iso"` (`iso`, `top`, `front`, `side`, `custom`), `eye?`, `look_at?`, `version?` | a 1280x720 PNG |

`snapshot` limits: simplified shapes, so textures and curves are not shown and colour should not be judged
from it. The field of view is 60 degrees. `eye` and `look_at` (`[x, y, z]`, Y up, finite, two different
points) are required with `view="custom"` and rejected otherwise. A version with no objects is an error.

Unknown data stays unknown: a world without a metric scale answers with `scale_state: "unknown"` and a
non-metre unit, never a guessed number.
