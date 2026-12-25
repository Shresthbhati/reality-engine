# Reality Engine — Remaining Work (OpenCode-owned cards)

## Done (committed on `fix/restore-places-and-anchor-source` @ `1522ac24`)

| Card | Status | Evidence |
|------|--------|----------|
| FX04 IG-A10 | Done | `perception/entities/attributes.py` — `material_confidence` is `None` when no classifier; tests pass |
| FX04 (all rows) | Done | IG-A2, IG-A3, IG-A4, IG-A6, IG-A8, IG-A11 already done; IG-A10 just finished |
| FX06 | Done | `docs/STATUS.md` regenerated; RELEASE.md, KNOWN_LIMITATIONS, IG register verified |
| MC01 | Done | `apps/mcp/server.py` read-only MCP server; 46 tests pass |
| MC02 | Done | `GET /{world_id}/render` with eye/look_at/fov, 2048 limit |
| MC03 | Done | propose_edit/confirm_edit/undo implemented |
| MC04 | Done | create_room/corridor/city/apartment/building/district + check tool; 17 tests pass |

## Blocked (cannot proceed without external input)

| Card | Blocker | Who can unblock |
|------|---------|-----------------|
| FX03 | Owner's yes on 18-commit cherry-pick list | Owner |
| FX05 | Needs FX03 merged first | Owner → FX03 |
| MC05 | Blender two-way editing decision (a/b/c) | Owner |
| PL02 | Needs PL01 (`world_ir/places.py`) | Claude (world model owner) |
| PL04 | Needs PL02 | Claude → PL01, then OpenCode |
| PL08 | Needs PL04 | Claude → PL01, then OpenCode |

## Cards owned by other agents (OpenCode OFF LIMITS: frontend/, perception/, reconstruction/)

| Wave | Cards | Owner |
|------|-------|-------|
| Wave 1 | VW01–VW07 | Antigravity |
| Wave 1b | TX01–TX06 | FreeBuff |
| Wave 2 | UI01–UI10 | Cline |
| Wave 3 | GM01–GM05 | Claude / FreeBuff |
| Wave 5 | PL01, PL05–PL07 | Claude / Cline / Antigravity |
| Wave 6 | QA01–QA04 | FreeBuff / KiloCode (needs owner's six rooms) |
| Wave 7 | EN01, EN02, GE01–GE04 | Various |

## Nothing actionable for OpenCode right now

All OpenCode-assigned cards that are unblocked are complete. The remaining OpenCode cards (FX05, MC05, PL02, PL04, PL08) are all blocked on external decisions or other agents' work.
