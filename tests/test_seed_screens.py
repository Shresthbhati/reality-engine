"""The browser-check demo world (frontend/e2e/seed_shell.py screens) loads and holds every thing the check looks at."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("aiosqlite")
pytest.importorskip("greenlet")
from fastapi.testclient import TestClient

SEED = Path(__file__).resolve().parents[1] / "frontend" / "e2e" / "seed_shell.py"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("WORLDSTORE_ROOT", str(tmp_path / "ws"))
    import apps.api.db as db_mod
    importlib.reload(db_mod)
    import apps.api.main as main_mod
    importlib.reload(main_mod)
    with TestClient(main_mod.app) as c:
        yield c


def test_the_screens_world_holds_everything_the_browser_check_looks_at(client):
    spec = importlib.util.spec_from_file_location("seed_shell", SEED)
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    made = seed.seed_screens(client)
    wid = made["worldId"]

    assert "DEMO DATA" in client.get(f"/api/worlds/{wid}").json()["name"]
    ir = client.get(f"/api/worlds/{wid}/worldir")
    assert ir.status_code == 200, ir.text
    ir = ir.json()
    entities = ir.get("entities") or ir["worldir"]["entities"]
    of = lambda kind: [e for e in entities.values() if e["type"] == kind]
    cp = lambda e: e.get("custom_properties") or {}

    slabs = [cp(w)["wall_slab"] for w in of("wall") if "wall_slab" in cp(w)]
    (curved,) = [s for s in slabs if "arc" in s]
    assert sorted(o["kind"] for o in curved["openings"]) == ["door", "window"]
    assert len(slabs) - 1 >= 6                                                    # straight walls
    on_storey = {r["target_id"] for r in entities["demo-storey"]["relationships"] if r["kind"] == "contains"}
    assert on_storey == {"room-a", "room-b"}
    textured = [w for w in of("wall") if (cp(w).get("appearance") or {}).get("texture")]
    assert len(textured) == 1 and len(of("wall")) > 1
    assert entities["demo-scanned-cabinet"]["provenance"].lower() == "reconstructed"
    assert entities["demo-catalogue-chair"]["geometry_ids"][0].startswith("geom-cat-")
    assert entities["demo-estimated-table"]["provenance"].lower() == "inferred"
    assert "demo-size-only-block" in entities and of("building")
    fit = cp(entities["demo-textured-sideboard"])["furniture_appearance"]
    mesh_uri = (ir.get("geometries") or ir["worldir"]["geometries"])[fit["geometry_id"]]["data_uri"]
    for uri in [mesh_uri, *(f["texture"]["uri"] for f in fit["faces"].values())]:  # what the viewer fetches
        assert client.get(f"/api/worlds/{wid}/artifacts/{uri.removeprefix('artifact://')}").status_code == 200, uri

    site = client.get(f"/api/sites/{made['siteId']}").json()
    assert site["name"] == "Demo site" and site["anchor"]["lat"] == 28.6
    assert [p["label"] for p in site["placements"]] == ["Demo site"]
    assert client.get(f"/api/worlds/{wid}/derived-artifacts").json()["artifacts"]
    place = client.get(f"/api/worlds/{wid}/place").json()
    # a world records no accuracy, so each level is "uncertain" with its one candidate ("District: Demo district?")
    named = [p["name"] for m in place["administrative"] for p in ([m["place"]] if m["place"] else m["candidates"])]
    assert sorted(named) == ["Demo district", "Demo state"]
