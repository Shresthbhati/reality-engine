"""Assistant tool layer (Phase F first slice): deterministic read tools, propose/confirm edits, HTTP surface."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")

from fastapi.testclient import TestClient

from provenance import Provenance
from world_ir import Entity, EntityType
from world_ir.schema_v1 import Geometry, GeometryType, Vector3
from world_ir.world_v1 import WorldIR


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod

    importlib.reload(db_mod)
    import apps.api.main as main_mod

    importlib.reload(main_mod)
    with TestClient(main_mod.app) as c:
        yield c


def _shell() -> WorldIR:
    wir = WorldIR(id="x")
    for name, hi in {"floor": (6, 0.1, 5), "wall-n": (6, 2.6, 0.2)}.items():
        gid = f"g-{name}"
        wir.geometries[gid] = Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(0, 0, 0),
                                       bounds_max=Vector3(*hi), provenance=Provenance.RECONSTRUCTED)
        wir.entities[name] = Entity(id=name, type=EntityType.FLOOR if name == "floor" else EntityType.WALL,
                                    name=name, geometry_ids=[gid], provenance=Provenance.RECONSTRUCTED,
                                    confidence=0.8)
    # nothing recorded about this one: default confidence, no evidence, UNKNOWN provenance
    wir.entities["mystery"] = Entity(id="mystery", type=EntityType.UNKNOWN, name="mystery thing")
    return wir


def _shell_world(client) -> str:
    wid = client.post("/api/worlds", json={"name": "Shell"}).json()["id"]
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    async def go():
        async with db_mod.get_sessionmaker()() as db:
            await svc.commit_version(db, world_id=wid, world=_shell(), parent=None)

    asyncio.run(go())
    return wid


def _proc_world(client) -> str:
    wid = client.post("/api/worlds", json={"name": "Proc"}).json()["id"]
    assert client.post(f"/api/worlds/{wid}/rooms", json={"name": "A", "width": 4, "depth": 4, "height": 2.6}).status_code == 201
    r = client.post(f"/api/worlds/{wid}/corridors", json={"name": "c", "length": 5, "attach": {"to": "A-room", "side": "east"}})
    assert r.status_code == 201, r.text
    return wid


def _head(client, wid) -> str:
    return client.get(f"/api/worlds/{wid}").json()["current_version_id"]


def _call(client, wid, tool, **args):
    return client.post(f"/api/worlds/{wid}/assistant/call", json={"tool": tool, "args": args})


def _ok(client, wid, tool, **args):
    r = _call(client, wid, tool, **args)
    assert r.status_code == 200, r.text
    return r.json()["result"]


def _op(**kw):
    return {"operation": kw}


# ---------------------------------------------------------------------------- registry


def test_assistant_tools_listing_is_json_schema_style(client):
    tools = client.get("/api/assistant/tools").json()["tools"]
    names = {t["name"] for t in tools}
    assert {"list_entities", "get_entity", "find_by_name", "measure", "explain_provenance", "search", "propose_edit"} <= names
    for t in tools:
        assert t["parameters"]["type"] == "object" and "properties" in t["parameters"]
    assert [t["name"] for t in tools if t["mutating"]] == ["propose_edit"]


# ------------------------------------------------------------------- read tools: procedural


def test_assistant_read_tools_on_procedural_world(client):
    wid = _proc_world(client)
    proc = _ok(client, wid, "list_entities", provenance="PROCEDURAL")
    assert proc["total"] > 0 and all(e["provenance"] == "PROCEDURAL" for e in proc["entities"])
    walls = _ok(client, wid, "list_entities", kind="wall")
    assert walls["total"] > 0 and all(e["type"] == "wall" for e in walls["entities"])
    assert _ok(client, wid, "list_entities", provenance="OBSERVED")["total"] == 0

    ent = _ok(client, wid, "get_entity", entity_id="A-room")
    assert ent["spec"]["kind"] == "room" and ent["spec"]["params"]["width"] == 4
    assert ent["provenance"] == "PROCEDURAL"

    name = ent["name"]
    found = _ok(client, wid, "find_by_name", name=name.upper())
    assert any(m["id"] == "A-room" for m in found["matches"]), (name, found)
    assert found["exact"] >= 1 and found["matches"][0]["name"] == name

    s1, s2 = _ok(client, wid, "search", query="corridor c"), _ok(client, wid, "search", query="corridor c")
    assert s1 == s2 and s1["results"][0]["id"] == "c-corridor"  # name+id hit outranks the rest, stable order

    expl = _ok(client, wid, "explain_provenance", entity_id="A-room")
    assert "PROCEDURAL" in expl["text"] and "room_grammar" in expl["text"] and "seed 0" in expl["text"]


def test_assistant_measure_unit_honesty(client):
    wid = _proc_world(client)
    m = _ok(client, wid, "measure", kind="distance", points=[[0, 0, 0], [3, 4, 0]])
    assert m["value"] == 5.0 and m["unit"] == "model_units" and m["scale_state"] == "unknown"
    m = _ok(client, wid, "measure", kind="distance", points=[[0, 0, 0], [3, 4, 0]], scale_state="metric")
    assert m["unit"] == "m"
    assert _call(client, wid, "measure", kind="distance", points=[[0, 0, 0]]).status_code == 422


# ------------------------------------------------------------ read tools: reconstructed shell


def test_assistant_read_tools_on_reconstructed_shell(client):
    wid = _shell_world(client)
    rec = _ok(client, wid, "list_entities", provenance="reconstructed")
    assert {e["id"] for e in rec["entities"]} == {"floor", "wall-n"}
    wall = _ok(client, wid, "get_entity", entity_id="wall-n")
    assert wall["confidence"] == 0.8 and wall["bounds"][0]["max"] == [6, 2.6, 0.2] and wall["spec"] is None
    assert _ok(client, wid, "search", query="wall")["results"][0]["id"] == "wall-n"
    assert _call(client, wid, "get_entity", entity_id="nope").status_code == 422


def test_assistant_explain_never_states_unrecorded_values(client):
    wid = _shell_world(client)
    text = _ok(client, wid, "explain_provenance", entity_id="mystery")["text"]
    assert "Provenance: Unknown" in text
    assert "Evidence: Not recorded" in text and "Confidence: Not recorded" in text
    assert "Uncertainty note: Not recorded" in text
    assert "0.5" not in text  # the 0.5 placeholder default must not be presented as a confidence
    wall = _ok(client, wid, "explain_provenance", entity_id="wall-n")
    assert "RECONSTRUCTED" in wall["text"] and "Confidence: 0.8" in wall["text"]
    assert "Evidence: Not recorded" in wall["text"]  # no evidence ids on this fixture: say so, do not invent
    assert wall["evidence"] == {"observations": [], "external_references": [], "evidence_ids": []}


# ------------------------------------------------------------------------ propose / confirm


def test_assistant_propose_does_not_change_head_and_confirm_applies(client):
    wid = _proc_world(client)
    head = _head(client, wid)
    r = _call(client, wid, "propose_edit", **_op(op="update_generated", kind="room", name="A", patch={"width": 7}))
    assert r.status_code == 200, r.text
    plan = r.json()["result"]
    assert plan["requires_confirmation"] is True and plan["preview"]["entities_changed"] > 0
    assert plan["preview"]["entities_added"] == 0 and plan["preview"]["entities_removed"] == 0
    assert _head(client, wid) == head
    assert _ok(client, wid, "get_entity", entity_id="A-room")["spec"]["params"]["width"] == 4

    c = client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan["plan_id"]})
    assert c.status_code == 200, c.text
    assert c.json()["version_id"] == _head(client, wid) != head
    assert _ok(client, wid, "get_entity", entity_id="A-room")["spec"]["params"]["width"] == 7
    # a confirmed plan cannot be replayed
    assert client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan["plan_id"]}).status_code == 409


def test_assistant_stale_plan_is_409_and_stays_stale(client):
    wid = _proc_world(client)
    plan = _call(client, wid, "propose_edit", **_op(op="update_generated", kind="room", name="A", patch={"width": 7})).json()["result"]
    other = client.put(f"/api/worlds/{wid}/rooms/A", json={"depth": 6})  # HEAD moves under the plan
    assert other.status_code == 200, other.text
    moved = _head(client, wid)
    c = client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan["plan_id"]})
    assert c.status_code == 409 and "changed" in c.text
    assert _head(client, wid) == moved
    again = client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan["plan_id"]})
    assert again.status_code == 409 and "stale" in again.text


def test_assistant_delete_with_dependents_and_cascade(client):
    wid = _proc_world(client)
    head = _head(client, wid)
    r = _call(client, wid, "propose_edit", **_op(op="delete_generated", kind="room", name="A"))
    assert r.status_code == 422 and "dependents" in r.text and _head(client, wid) == head
    plan = _call(client, wid, "propose_edit", **_op(op="delete_generated", kind="room", name="A", cascade=True)).json()["result"]
    assert plan["preview"]["entities_removed"] > 0 and any("c" in w for w in plan["warnings"])
    assert _head(client, wid) == head
    assert client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan["plan_id"]}).status_code == 200
    assert _ok(client, wid, "list_entities")["total"] == 0


@pytest.mark.parametrize("args", [
    _op(op="rename", kind="room", name="A"),
    _op(op="explode", kind="room", name="A"),
    _op(op="update_generated", kind="room", name="A", patch={"name": "B"}),      # rename via patch
    _op(op="update_generated", kind="room", name="A", patch={"width": -1}),     # grammar rejects
    _op(op="update_generated", kind="room", name="A", patch={}),                # empty
    _op(op="update_generated", kind="room", name="missing", patch={"width": 5}),
    _op(op="update_generated", kind="spaceship", name="A", patch={"width": 5}),
    {"operation": "delete everything"},
])
def test_assistant_invalid_operations_are_422_and_leave_head(client, args):
    wid = _proc_world(client)
    head = _head(client, wid)
    r = _call(client, wid, "propose_edit", **args)
    assert r.status_code == 422, r.text
    assert _head(client, wid) == head


def test_assistant_unknown_tool_and_bad_args_are_422(client):
    wid = _proc_world(client)
    assert _call(client, wid, "delete_world").status_code == 422
    assert _call(client, wid, "list_entities", limit=0).status_code == 422
    assert _call(client, wid, "list_entities", bogus=1).status_code == 422
    assert client.post("/api/worlds/nope/assistant/call", json={"tool": "search", "args": {"query": "x"}}).status_code == 404
    assert client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": "plan_missing"}).status_code == 404


# ---------------------------------------------------------------- MC03: entity edits, create, undo

def _metric(client, wid) -> None:
    """Give the world a real scale record (a metric claim alone is refused), then measure in metres."""
    from apps.api import worldstore_service as svc
    from apps.api.routes_worlds import _load_world_or_409, _version_row
    import apps.api.db as db_mod

    async def go():
        async with db_mod.get_sessionmaker()() as db:
            row = await _version_row(db, wid, None)
            world = _load_world_or_409(row)
            world.metadata["scale"] = {"state": "metric"}
            await svc.commit_version(db, world_id=wid, world=world, parent=row.id)

    asyncio.run(go())
    r = client.post(f"/api/worlds/{wid}/measurements", json={
        "kind": "distance", "points": [[0, 0, 0], [1, 0, 0]], "scale_state": "metric", "method": "tape"})
    assert r.status_code in (200, 201), r.text


def _state(client, wid) -> dict:
    d = client.get(f"/api/worlds/{wid}/worldir").json()
    return {k: d.get(k) for k in ("entities", "geometries", "materials")}


def _edit(client, wid, command_type, entity_id=None, params=None, headers=None):
    op = {"op": "entity_command", "command_type": command_type, "params": params or {}}
    if entity_id is not None:
        op["entity_id"] = entity_id
    return client.post(f"/api/worlds/{wid}/assistant/call", headers=headers or {},
                       json={"tool": "propose_edit", "args": {"operation": op}})


def _confirm(client, wid, plan_id, headers=None):
    return client.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan_id}, headers=headers or {})


def _plan(client, wid, command_type, entity_id=None, params=None) -> dict:
    r = _edit(client, wid, command_type, entity_id, params)
    assert r.status_code == 200, r.text
    return r.json()["result"]


MOVE = {"position": [1, 0, 2]}


def test_propose_changes_nothing_and_confirm_makes_one_agent_version(client):
    wid = _shell_world(client)
    head, before = _head(client, wid), _state(client, wid)
    plan = _plan(client, wid, "move", "wall-n", MOVE)
    assert _head(client, wid) == head and _state(client, wid) == before
    assert plan["preview"]["units"] == "model_units" and plan["preview"]["after"]["position"] == {"x": 1, "y": 0, "z": 2}
    r = _confirm(client, wid, plan["plan_id"])
    assert r.status_code == 200, r.text
    assert _head(client, wid) == r.json()["version_id"] != head
    ent = _state(client, wid)["entities"]["wall-n"]
    assert ent["provenance"] == "GENERATED" and ent.get("confidence") is None
    log = client.get(f"/api/worlds/{wid}/commands").json()
    assert "Agent: " in str(log)
    undo = client.post(f"/api/worlds/{wid}/undo?agent_only=true")
    assert undo.status_code == 200, undo.text
    assert _state(client, wid) == before


def test_confirm_is_refused_when_reused_moved_or_foreign(client):
    wid, other = _shell_world(client), _shell_world(client)
    plan = _plan(client, wid, "move", "wall-n", MOVE)["plan_id"]
    stale = _plan(client, wid, "move", "wall-n", {"position": [9, 0, 9]})["plan_id"]
    assert _confirm(client, other, plan).status_code == 404
    foreign = _confirm(client, wid, plan, headers={"x-user-id": "someone-else"})
    assert foreign.status_code == 403 and "propose the edit again" in foreign.text
    assert _confirm(client, wid, plan).status_code == 200
    again = _confirm(client, wid, plan)
    assert again.status_code == 409 and "already confirmed" in again.text
    moved = _confirm(client, wid, stale)
    assert moved.status_code == 409 and "propose the edit again" in moved.text


@pytest.mark.parametrize("command_type,entity_id,params", [
    ("move", "nope", MOVE),
    ("move", "wall-n", {"dx": 1}),                       # no recorded position to add to
    ("move", "wall-n", {"position": [1e12, 0, 0]}),
    ("move", "wall-n", {"position": ["nan", 0, 0]}),
    ("move", "wall-n", {"position_m": [1, 0, 0]}),
    ("rotate", "wall-n", {"yaw_deg": "inf"}),
    ("replace", "wall-n", {"catalog_id": "cc0-desk-office"}),   # catalogue sizes are metres; world is unscaled
    ("create", None, {"catalog_id": "cc0-desk-office", "position": [0, 0, 0]}),
    ("explode", "wall-n", {}),
])
def test_bad_entity_commands_are_422_and_save_no_plan(client, command_type, entity_id, params):
    wid = _shell_world(client)
    head = _head(client, wid)
    r = _edit(client, wid, command_type, entity_id, params)
    assert r.status_code == 422 and "plan_id" not in r.text, r.text
    assert _head(client, wid) == head


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e400", "1" + "0" * 400])
def test_non_finite_numbers_in_raw_json_are_422(client, number):
    wid = _shell_world(client)
    body = ('{"tool":"propose_edit","args":{"operation":{"op":"entity_command","command_type":"move",'
            '"entity_id":"wall-n","params":{"position":[%s,0,0]}}}}' % number)
    r = client.post(f"/api/worlds/{wid}/assistant/call", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("width", [0, 1e12])
def test_zero_and_huge_generated_sizes_are_422(client, width):
    wid = _proc_world(client)
    r = _call(client, wid, "propose_edit", **_op(op="update_generated", kind="room", name="A", patch={"width": width}))
    assert r.status_code == 422, r.text


def test_generated_edit_is_an_agent_version_and_undo_restores_it(client):
    wid = _proc_world(client)
    before = _state(client, wid)
    plan = _call(client, wid, "propose_edit", **_op(op="update_generated", kind="room", name="A", patch={"width": 6}))
    assert _confirm(client, wid, plan.json()["result"]["plan_id"]).status_code == 200
    r = client.post(f"/api/worlds/{wid}/undo?agent_only=true")
    assert r.status_code == 200, r.text
    assert _state(client, wid) == before


def test_create_adds_one_generated_entity_and_undo_removes_it(client):
    wid = _shell_world(client)
    _metric(client, wid)
    before = _state(client, wid)
    plan = _plan(client, wid, "create", None, {"catalog_id": "cc0-desk-office", "position": [1, 0, 1]})
    assert _state(client, wid) == before
    r = _confirm(client, wid, plan["plan_id"])
    assert r.status_code == 200, r.text
    added = set(_state(client, wid)["entities"]) - set(before["entities"])
    assert len(added) == 1
    assert _state(client, wid)["entities"][added.pop()]["provenance"] == "GENERATED"
    assert client.post(f"/api/worlds/{wid}/undo").status_code == 200
    assert _state(client, wid) == before


def test_command_route_create_and_unknown_catalogue_id(client):
    wid = _shell_world(client)
    body = {"command_type": "create", "entity_id": "desk-1",
            "params": {"catalog_id": "no-such-item", "position": [0, 0, 0]}}
    assert client.post(f"/api/worlds/{wid}/commands", json=body).status_code == 422
    body["params"]["catalog_id"] = "cc0-desk-office"
    assert client.post(f"/api/worlds/{wid}/commands", json=body).status_code == 201
    assert "desk-1" in _state(client, wid)["entities"]


def test_agent_undo_leaves_a_persons_edit_alone(client):
    wid = _shell_world(client)
    body = {"command_type": "move", "entity_id": "wall-n", "params": MOVE}
    assert client.post(f"/api/worlds/{wid}/commands", json=body).status_code == 201
    head = _head(client, wid)
    assert client.post(f"/api/worlds/{wid}/undo?agent_only=true").status_code == 409
    assert _head(client, wid) == head


def _history(client, wid) -> list:
    return client.get(f"/api/worlds/{wid}/commands").json()["commands"]


def test_two_confirms_at_once_of_an_edit_that_changes_no_bytes(client):
    # the version check cannot tell these two apart: only the single-use claim can
    import httpx

    import apps.api.main as main_mod

    wid = _shell_world(client)
    assert _confirm(client, wid, _plan(client, wid, "move", "wall-n", MOVE)["plan_id"]).status_code == 200
    plan_id = _plan(client, wid, "move", "wall-n", MOVE)["plan_id"]

    async def both():
        transport = httpx.ASGITransport(app=main_mod.app, client=("127.0.0.1", 1))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            call = lambda: http.post(f"/api/worlds/{wid}/assistant/confirm", json={"plan_id": plan_id})
            return await asyncio.gather(call(), call())

    assert sorted(r.status_code for r in asyncio.run(both())) == [200, 409]
    assert len(_history(client, wid)) == 2


def test_a_failure_during_confirm_changes_neither_plan_nor_world(client, monkeypatch):
    import apps.api.routes_worlds_commands as commands

    wid = _shell_world(client)
    plan_id = _plan(client, wid, "move", "wall-n", MOVE)["plan_id"]
    head = _head(client, wid)

    def boom():
        raise RuntimeError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(commands, "utcnow", boom)  # fails while the history row is being written
        with pytest.raises(RuntimeError):
            _confirm(client, wid, plan_id)
    assert _head(client, wid) == head and _history(client, wid) == []
    assert _confirm(client, wid, plan_id).status_code == 200


def test_undo_keeps_a_later_reclassification(client):
    wid = _shell_world(client)
    body = {"command_type": "move", "entity_id": "wall-n", "params": MOVE}
    assert client.post(f"/api/worlds/{wid}/commands", json=body).status_code == 201
    assert client.post(f"/api/worlds/{wid}/corrections/reclassify", json={
        "entity_id": "wall-n", "new_class": "column", "note": "n", "parent_version_id": _head(client, wid)}).status_code == 200
    corrected = _state(client, wid)["entities"]["wall-n"]
    assert client.post(f"/api/worlds/{wid}/undo").status_code == 200
    ent = _state(client, wid)["entities"]["wall-n"]
    assert not (ent["transform"] or {}).get("position"), ent  # the move is undone
    assert ent["name"] == "Column", ent  # the correction made after it is not
    assert all(ent[k] == corrected[k] for k in ("name", "type", "semantic_labels", "custom_properties")), (ent, corrected)


def test_undo_of_a_move_does_not_bring_back_an_entity_removed_since(client):
    from apps.api import worldstore_service as svc
    import apps.api.db as db_mod

    wid = _shell_world(client)
    body = {"command_type": "move", "entity_id": "wall-n", "params": MOVE}
    assert client.post(f"/api/worlds/{wid}/commands", json=body).status_code == 201

    async def remove():  # as a re-scan does: a new version, no edit command
        async with db_mod.get_sessionmaker()() as db:
            world = await svc.get_current_worldir(db, wid)
            del world.entities["wall-n"]
            await svc.commit_version(db, world_id=wid, world=world, parent=_head(client, wid))

    asyncio.run(remove())
    head = _head(client, wid)
    assert client.post(f"/api/worlds/{wid}/undo").status_code == 409
    assert _head(client, wid) == head and "wall-n" not in _state(client, wid)["entities"]


def test_agent_can_undo_again_after_a_redo(client):
    wid = _shell_world(client)
    _metric(client, wid)
    plan = _plan(client, wid, "create", None, {"catalog_id": "cc0-desk-office", "position": [1, 0, 1]})
    assert _confirm(client, wid, plan["plan_id"]).status_code == 200
    assert client.post(f"/api/worlds/{wid}/undo?agent_only=true").status_code == 200
    before = _state(client, wid)
    assert client.post(f"/api/worlds/{wid}/redo").status_code == 200
    assert client.post(f"/api/worlds/{wid}/undo?agent_only=true").status_code == 200
    assert _state(client, wid) == before


@pytest.mark.parametrize("entity_id", ["a/b", "..", "", "x" * 65])
def test_command_route_refuses_a_new_id_that_is_not_a_path_segment(client, entity_id):
    wid = _shell_world(client)
    body = {"command_type": "create", "entity_id": entity_id,
            "params": {"catalog_id": "cc0-desk-office", "position": [0, 0, 0]}}
    assert client.post(f"/api/worlds/{wid}/commands", json=body).status_code == 422
