"""Unit tests for the Studio inspection/correction/quality API.

Covers:
  * GET  /api/studio/worlds/{world_id}/inspection      -- entity data with provenance/uncertainty
  * POST /api/studio/worlds/{world_id}/corrections     -- corrections persist
  * GET  /api/studio/worlds/{world_id}/corrections     -- corrections reflected on re-read
  * GET  /api/studio/worlds/{world_id}/quality-summary  -- quality aggregation
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("aiosqlite")
pytest.importorskip("greenlet")
from fastapi.testclient import TestClient

from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Provenance,
    Vector3,
)
from world_ir.world_v1 import WorldIR


def _run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _mesh_bytes(verts, faces) -> bytes:
    m = MeshData(vertices=[tuple(v) for v in verts], faces=[tuple(f) for f in faces])
    return m.to_bytes()


def _make_worldir() -> WorldIR:
    """Build a WorldIR with two entities (a wall and a window), geometries,
    a mesh payload, observations and a relationship."""
    g_wall = Geometry(
        id="geom-wall",
        type=GeometryType.MESH,
        vertex_count=12,
        triangle_count=8,
        data_uri="",
        data_hash="",
        bounds_min=Vector3(0.0, 0.0, 0.0),
        bounds_max=Vector3(3.0, 3.0, 0.2),
        quality_metrics={"reconstruction_quality": {"points_count": 12, "reprojection_error_median_px": 0.75}},
        provenance=Provenance.RECONSTRUCTED,
        confidence=0.9,
    )
    g_win = Geometry(
        id="geom-win",
        type=GeometryType.BOX,
        vertex_count=8,
        triangle_count=12,
        data_uri="",
        data_hash="",
        bounds_min=Vector3(1.0, 1.0, 1.0),
        bounds_max=Vector3(1.5, 1.5, 2.0),
        provenance=Provenance.RECONSTRUCTED,
        confidence=0.8,
    )

    e_wall = Entity(
        id="ent-wall",
        type=EntityType.WALL,
        name="North wall",
        geometry_ids=["geom-wall"],
        semantic_labels=["wall", "exterior"],
        provenance=Provenance.RECONSTRUCTED,
        confidence=0.88,
    )
    e_win = Entity(
        id="ent-window",
        type=EntityType.WALL,
        name="Window 1",
        geometry_ids=["geom-win"],
        semantic_labels=["window", "opening"],
        provenance=Provenance.INFERRED,
        confidence=0.6,
        custom_properties={"entity_class": "window", "classification_basis": "inferred"},
    )

    return WorldIR(
        id="world-test",
        name="Test World",
        entities={"ent-wall": e_wall, "ent-window": e_win},
        geometries={"geom-wall": g_wall, "geom-win": g_win},
        global_provenance=Provenance.RECONSTRUCTED,
        global_confidence=0.75,
        metadata={"scale": {"state": "metric"}},
    )


def _write_geometry_blobs(store, world: WorldIR) -> None:
    """Write decodable mesh blobs so geometry_quality can assess them."""
    wall_payload = _mesh_bytes(
        [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 3.0, 0.2), (0.0, 3.0, 0.2)],
        [(0, 1, 2), (0, 2, 3)],
    )
    win_payload = _mesh_bytes(
        [(1.0, 1.0, 1.0), (1.5, 1.0, 1.0), (1.5, 1.5, 2.0), (1.0, 1.5, 2.0)],
        [(0, 1, 2), (0, 2, 3)],
    )
    for gid, payload in (("geom-wall", wall_payload), ("geom-win", win_payload)):
        uri, digest = store._store.put(payload)
        g = world.geometries[gid]
        g.data_uri = uri
        g.data_hash = digest


@pytest.fixture()
def env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)
    store = __import__("apps.api.worldstore_service", fromlist=["get_store"]).get_store()
    _write_geometry_blobs(store, _make_worldir())
    with TestClient(main_mod.app) as c:
        yield SimpleNamespace(client=c, db=db_mod, store=store, tmp_path=tmp_path)


async def _save_worldir(env, world: WorldIR, version_id: str) -> None:
    """Persist a WorldIR to WorldStore and return nothing."""
    store = env.store
    stored = store.save_version(world, parent=None, version_id=version_id)
    problems = store.verify_version(stored.version_id)
    assert not problems, f"version failed verification: {problems}"


async def _setup_world_with_version(env, world_id: str, version_id: str) -> str:
    """Create a world row, save a WorldIR version, and wire HEAD."""
    from apps.api.models import World, WorldVersion, utcnow

    # Create the world via API so auth/tenancy paths are exercised.
    r = env.client.post("/api/worlds", json={"name": world_id})
    assert r.status_code == 201, r.text
    wid = r.json()["id"]

    world = _make_worldir()
    world.id = world_id
    _write_geometry_blobs(env.store, world)
    await _save_worldir(env, world, version_id)

    async def go():
        async with env.db.get_sessionmaker()() as s:
            w = await s.get(World, wid)
            v = WorldVersion(id=version_id, world_id=wid, parent_version_id=None)
            s.add(v)
            await s.flush()
            w.current_version_id = version_id
            w.updated_at = utcnow()
            await s.commit()

    await go()
    return wid


def test_inspection_returns_entity_data_with_provenance_and_uncertainty(env):
    world_id = "world-inspect"
    version_id = "v-inspect-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    r = env.client.get(f"/api/studio/worlds/{wid}/inspection")
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["world_id"] == world_id
    assert body["name"] == "Test World"
    assert body["version_id"] == version_id
    assert body["global_provenance"] == "RECONSTRUCTED"
    assert body["global_confidence"] == 0.75

    # Two entities returned, each with provenance + uncertainty.
    ents = {e["entity_id"]: e for e in body["entities"]}
    assert set(ents) == {"ent-wall", "ent-window"}

    wall = ents["ent-wall"]
    assert wall["type"] == "wall"
    assert wall["provenance"] == "RECONSTRUCTED"
    assert wall["confidence"] == 0.88
    assert wall["geometry_ids"] == ["geom-wall"]
    assert wall["semantic_labels"] == ["wall", "exterior"]
    assert "uncertainty" in wall and "existence" in wall["uncertainty"]
    assert "geometry_quality" in wall and wall["geometry_quality"] is not None
    assert wall["geometry_quality"]["status"] == "ok"

    win = ents["ent-window"]
    assert win["type"] == "wall"
    assert win["provenance"] == "INFERRED"
    assert win["confidence"] == 0.6

    # Geometry summary present.
    geoms = {g["geometry_id"]: g for g in body["geometry_summary"]}
    assert set(geoms) == {"geom-wall", "geom-win"}
    assert geoms["geom-wall"]["n_vertices"] is not None
    assert geoms["geom-wall"]["n_triangles"] is not None

    # Evidence ledger present.
    assert "evidence_ledger" in body
    assert body["evidence_ledger"]["observation_count"] >= 0

    # Quality issues list.
    assert isinstance(body["quality_issues"], list)


def test_correction_reclassify_persists_and_is_reflected_on_reread(env):
    world_id = "world-correct"
    version_id = "v-correct-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    r = env.client.post(
        f"/api/studio/worlds/{wid}/corrections",
        json={
            "entity_id": "window",
            "operation": "reclassify",
            "new_class": "door",
            "note": "this is actually a door",
            "expected_version_id": version_id,
        },
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["version_id"] != version_id  # new immutable version
    new_version_id = body["version_id"]

    # Re-read inspection: the entity now reports the corrected class.
    r2 = env.client.get(f"/api/studio/worlds/{wid}/inspection")
    assert r2.status_code == 200, r2.text
    ents = {e["entity_id"]: e for e in r2.json()["entities"]}
    win = ents["ent-window"]
    assert "door" in win["semantic_labels"]
    assert win["name"] == "Door"

    # Corrections list contains the record.
    r3 = env.client.get(f"/api/studio/worlds/{wid}/corrections")
    assert r3.status_code == 200, r3.text
    corr_body = r3.json()
    assert corr_body["version_id"] == new_version_id
    assert len(corr_body["corrections"]) == 1
    assert corr_body["corrections"][0]["operation"] == "reclassify"
    assert corr_body["corrections"][0]["entity_ids"] == ["ent-window"]
    assert corr_body["corrections"][0]["record_id"].startswith("corr-")


def test_correction_dimension_persists_and_is_reflected_on_reread(env):
    world_id = "world-dim"
    version_id = "v-dim-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    r = env.client.post(
        f"/api/studio/worlds/{wid}/corrections",
        json={
            "entity_id": "wall",
            "operation": "dimension",
            "property": "length_m",
            "value": 4.2,
            "note": "measured with tape",
            "expected_version_id": version_id,
        },
    )
    assert r.status_code == 201, r.text
    body = r.json()
    new_version_id = body["version_id"]

    # Re-read: inspection reflects the new HEAD version.
    r2 = env.client.get(f"/api/studio/worlds/{wid}/inspection")
    assert r2.status_code == 200, r2.text
    assert r2.json()["version_id"] == new_version_id

    # Corrections list contains the dimension record.
    r3 = env.client.get(f"/api/studio/worlds/{wid}/corrections")
    assert r3.status_code == 200, r3.text
    corr_body = r3.json()
    dim_rec = next(c for c in corr_body["corrections"] if c["operation"] == "dimension")
    assert dim_rec["entity_ids"] == ["ent-wall"]


def test_quality_summary_aggregates_correctly(env):
    world_id = "world-quality"
    version_id = "v-quality-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    r = env.client.get(f"/api/studio/worlds/{wid}/quality-summary")
    assert r.status_code == 200, r.text
    body = r.json()

    assert body["world_id"] == world_id
    assert body["version_id"] == version_id
    assert body["geometry_count"] == 2
    assert body["ok_count"] == 2
    assert body["total_vertices"] == 8  # 4 + 4 (actual payload, not declared counts)
    assert body["total_triangles"] == 4  # 2 + 2 (actual payload, not declared counts)

    # Per-region entries for both geometries.
    regions = {p["geometry_id"]: p for p in body["per_region"]}
    assert set(regions) == {"geom-wall", "geom-win"}
    assert regions["geom-wall"]["n_vertices"] == 4
    assert regions["geom-wall"]["n_triangles"] == 2

    # Solver-measured quality is served as stored; where nothing was measured it is null, not a number.
    assert regions["geom-wall"]["reconstruction_quality"]["reprojection_error_median_px"] == 0.75
    assert regions["geom-win"]["reconstruction_quality"] is None
    assert body["reconstruction_quality"] is None

    # Watertightness and non-manifold aggregates are real counts (not invented).
    assert isinstance(body["non_manifold_edges"], int)
    assert isinstance(body["boundary_edges"], int)
    assert isinstance(body["watertightness_ratio"], (type(None), float))


def test_inspection_404_for_unknown_world(env):
    r = env.client.get("/api/studio/worlds/does-not-exist/inspection")
    assert r.status_code == 404


def test_correction_404_for_unknown_entity(env):
    world_id = "world-noent"
    version_id = "v-noent-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    r = env.client.post(
        f"/api/studio/worlds/{wid}/corrections",
        json={
            "entity_id": "ghost",
            "operation": "reclassify",
            "new_class": "door",
            "expected_version_id": version_id,
        },
    )
    assert r.status_code == 404, r.text


def test_correction_rejects_unknown_operation(env):
    world_id = "world-badop"
    version_id = "v-badop-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    r = env.client.post(
        f"/api/studio/worlds/{wid}/corrections",
        json={
            "entity_id": "wall",
            "operation": "teleport",
            "new_class": "door",
            "expected_version_id": version_id,
        },
    )
    assert r.status_code == 422, r.text


def test_inspection_responses_are_json_serialisable(env):
    world_id = "world-json"
    version_id = "v-json-0001"
    wid = _run_async(_setup_world_with_version(env, world_id, version_id))

    for path in (
        f"/api/studio/worlds/{wid}/inspection",
        f"/api/studio/worlds/{wid}/quality-summary",
        f"/api/studio/worlds/{wid}/corrections",
    ):
        r = env.client.get(path)
        assert r.status_code == 200, f"{path}: {r.text}"
        # If this raises, the response is not JSON-serialisable.
        r.json()
