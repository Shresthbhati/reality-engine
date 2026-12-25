# MCP server (AI agents drive Reality Engine)

`apps/mcp/server.py` is an [MCP](https://modelcontextprotocol.io) server, read-only unless you turn writes on, over the Reality Engine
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
| `REALITY_MCP_WRITE` | exactly `1` adds the write tools below; anything else leaves them out | unset |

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
| `clearance` | `world_id`, `a?`, `b?` | surface gap and centre distance per object pair; unit `relative` without a metric scale, `null` = unknown |
| `explain` | `world_id`, `entity_id` | plain-text provenance account |
| `check` | `world_id` | automated clash, life-safety and recorded-validation results in one list (cut at 50), and `unknown` |
| `snapshot` | `world_id`, `view="iso"` (`iso`, `top`, `front`, `side`, `custom`), `eye?`, `look_at?`, `version?` | a 1280x720 PNG |

`snapshot` limits: simplified shapes, so textures and curves are not shown and colour should not be judged
from it. The field of view is 60 degrees. `eye` and `look_at` (`[x, y, z]`, Y up, finite, two different
points) are required with `view="custom"` and rejected otherwise. A version with no objects is an error.

`check` is automated, on simplified boxes: not a professional or code-compliance review. What it could not
check is listed under `unknown`. Without a metric scale it gives no lengths and no clearance or life-safety
results. Validation results exist only where a reconstruction recorded them.

Clashes compare boxes, so no clash is not proof that an edit fits. A scanned object with stored mesh or points is
not moved by `move` or `rotate` (the preview says so). Furniture added before this change may be stored at the world
origin: its geometry ids start `geom-cat-` and its box does not surround its position. Moving it repairs that item;
nothing is migrated.

Unknown data stays unknown: a world without a metric scale answers with `scale_state: "unknown"` and a
non-metre unit, never a guessed number.

## Write tools (only with `REALITY_MCP_WRITE=1`)

| Tool | Arguments | Returns |
|---|---|---|
| `propose_edit` | `world_id`, `command_type`, `entity_id?`, `params?` | a preview and a `plan_id`; the world is not changed |
| `confirm_edit` | `world_id`, `plan_id` | the edit is applied as a new version |
| `undo` | `world_id` | the latest edit is reverted, only if an agent made it |

| `command_type` | `entity_id` | `params` |
|---|---|---|
| `move` | required | `position` `[x, y, z]`, or `dx`/`dy`/`dz` |
| `rotate` | required | `yaw_deg`, `yaw_rad` or `rotation` |
| `transform` | required | `position` and/or a rotation as above |
| `replace` | required | `catalog_id` (needs a metric world) |
| `surface_finish` | required | `surface_finish`, `color_rgb`, `name`, `class_name`, `design_layer` |
| `delete` | required | none |
| `create` | omitted (the server picks it) | `catalog_id`, `position`, `yaw_deg`/`yaw_rad` (needs a metric world) |

A plan works once, for 30 minutes, for the user who proposed it, and only while the world is at the version it
was proposed against; otherwise propose again. Unknown params and numbers that are not finite or are out of range
are refused. Lengths are metres only when the preview says `units: "m"`. Agent edits are recorded as `GENERATED`
with unknown confidence; no tool can mark anything observed. `undo` never reverts a person's edit.

## Generators (only with `REALITY_MCP_WRITE=1`)

`create_room`, `create_corridor`, `create_city`, `create_apartment`, `create_building`, `create_district`.
Sizes are metres; each tool's description lists its limits, which the API enforces. They commit a new version
at once: there is no preview, and `undo` does not revert them. A world holding captured geometry without a
metric scale is refused. A world built only by generators still reports `scale_state: "unknown"` until a scale
measurement is recorded, so `create` (furniture) is refused there until then.

## Instructions for agents

Look first (`list_entities`, `snapshot`). Make one change at a time. Run `check` after each. Never state a size
that `measure` did not return.
