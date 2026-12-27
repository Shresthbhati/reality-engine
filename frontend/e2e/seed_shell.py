"""E2E helper: commit a RECONSTRUCTED floor + wall shell as the head version of an existing world.

No public API creates a reconstructed shell without running the whole reconstruction pipeline, so the
completion e2e writes one through the same service the API uses (apps.api.worldstore_service.commit_version).
Usage (cwd = repo root, DATABASE_URL / STORAGE_ROOT / WORLDSTORE_ROOT = the e2e sandbox):
    python frontend/e2e/seed_shell.py <world_id> [width] [depth]

``screens`` instead creates one DEMO world holding everything docs/engineering/BROWSER_CHECK.md looks at. It needs no
running API (it calls the app in-process) and refuses to run unless DATABASE_URL names the database to fill:
    python frontend/e2e/seed_shell.py screens
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from provenance import Provenance
from world_ir import Entity, EntityType, Relationship, RelationshipKind
from world_ir.schema_v1 import Geometry, GeometryType, Vector3
from world_ir.artifact_store import FileArtifactStore
from world_ir.geometry_data import MeshData
from world_ir.world_v1 import WorldIR

from apps.api import worldstore_service as svc
from apps.api.db import get_sessionmaker


def shell(width: float, depth: float) -> WorldIR:
    wir = WorldIR(id="x")
    boxes = {"floor": ((0, 0, 0), (width, 0.1, depth)), "wall-n": ((0, 0, 0), (width, 2.6, 0.2))}
    for name, (lo, hi) in boxes.items():
        gid = f"g-{name}"
        wir.geometries[gid] = Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(*lo),
                                       bounds_max=Vector3(*hi), provenance=Provenance.RECONSTRUCTED)
        wir.entities[name] = Entity(id=name, type=EntityType.FLOOR if name == "floor" else EntityType.WALL,
                                    name=name, geometry_ids=[gid], provenance=Provenance.RECONSTRUCTED,
                                    confidence=0.8)
    return wir


# -- the DEMO world for the browser check. Every number below is made up; nothing here was measured. -----------------

SCREENS_NAME = "DEMO DATA - browser check (made up, not measured)"
ANCHOR = (28.6, 77.2)  # lat, lon of the "Demo site"
H, T = 2.6, 0.1        # wall height and thickness


def _box(wir: WorldIR, eid: str, kind: EntityType, lo, hi, name: str, prov=Provenance.GENERATED, **custom) -> Entity:
    gid = f"g-{eid}"
    wir.geometries[gid] = Geometry(id=gid, type=GeometryType.BOX, bounds_min=Vector3(*lo), bounds_max=Vector3(*hi),
                                   provenance=prov)
    ent = Entity(id=eid, type=kind, name=name, geometry_ids=[gid], provenance=prov, custom_properties=custom)
    wir.entities[eid] = ent
    return ent


def _contains(parent: Entity, child: Entity) -> None:
    parent.relationships.append(Relationship(target_id=child.id, kind=RelationshipKind.CONTAINS, confidence=None))


def _checker(hole: bool = False) -> bytes:
    """A small made-up checker picture (PNG). ``hole`` leaves one quarter unseen (transparent)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (256, 128), (205, 170, 125))
    draw = ImageDraw.Draw(img)
    for x in range(0, 256, 32):
        for y in range((x // 32) % 2 * 32, 128, 64):
            draw.rectangle([x, y, x + 31, y + 31], fill=(120, 80, 55))
    img = img.convert("RGBA")
    if hole:
        img.paste((0, 0, 0, 0), (128, 0, 256, 64))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def _outward(verts, tri, mid) -> bool:
    a, b, c = (verts[i] for i in tri)
    u, v = [b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    return sum(n[i] * (a[i] - mid[i]) for i in range(3)) > 0


def _textured_furniture(wir: WorldIR, room: Entity, store) -> None:
    """A fitted-furniture box with photos on its front and top, in the shape the reconstruct job records (TX06)."""
    lo, hi = (3.4, 0.0, 0.3), (4.6, 0.8, 0.9)
    # GM04 order: bit 0 takes the high x, bit 1 the high depth (z here), bit 2 the high height (y)
    verts = tuple((hi[0] if i & 1 else lo[0], hi[1] if i & 4 else lo[1], hi[2] if i & 2 else lo[2]) for i in range(8))
    # wound outwards for this corner order (furniture_fit orders y before z, so its triples are reversed here)
    tris = ((0, 3, 2), (0, 1, 3), (4, 7, 5), (4, 6, 7), (0, 5, 1), (0, 4, 5),
            (2, 7, 6), (2, 3, 7), (0, 6, 4), (0, 2, 6), (1, 7, 3), (1, 5, 7))
    mid = [sum(v[i] for v in verts) / 8 for i in range(3)]
    assert all(_outward(verts, t, mid) for t in tris), "sideboard mesh is wound inwards"
    eid = "demo-textured-sideboard"
    ent = _box(wir, eid, EntityType.FURNITURE, lo, hi, name="Sideboard (demo, photo on an estimated shape)",
               prov=Provenance.ESTIMATED)
    geom = wir.geometries[f"g-{eid}"]
    geom.data_uri, geom.data_hash = store.put(MeshData(vertices=verts, faces=tris).to_bytes())

    def face(png: bytes, origin, v_axis, v_len):
        uri, digest = store.put(png)
        return {"texture": {"uri": uri, "hash": digest, "surface": "estimated shape", "frame": {
            "origin": list(origin), "u_axis": [1, 0, 0], "v_axis": list(v_axis),
            "u_range_m": [0, hi[0] - lo[0]], "v_range_m": [0, v_len]}}}

    ent.custom_properties["furniture_appearance"] = {"shape": "estimated", "geometry_id": geom.id, "parts": ["body"],
        "faces": {"part0/y0": face(_checker(hole=True), lo, (0, 1, 0), hi[1] - lo[1]),
                  "part0/z1": face(_checker(), (lo[0], hi[1], lo[2]), (0, 0, 1), hi[2] - lo[2])}}
    _contains(room, ent)


def _wall(wir: WorldIR, room: Entity, eid: str, start, end, outward, color=(214, 208, 196), openings=(), arc=None) -> None:
    (x0, z0), (x1, z1) = start, end
    chord = math.hypot(x1 - x0, z1 - z0)
    direction = [(x1 - x0) / chord, 0, (z1 - z0) / chord]
    length = arc["radius_m"] * abs(arc["sweep_rad"]) if arc else chord

    def bounds(s0: float, s1: float, v0: float, v1: float):
        pts = []
        for k in range(17):
            s = s0 + (s1 - s0) * k / 16
            if arc:
                a = arc["start_angle_rad"] + math.copysign(s / arc["radius_m"], arc["sweep_rad"])
                cx, _, cz = arc["center_xyz_m"]
                pts += [(cx + r * math.cos(a), cz + r * math.sin(a)) for r in (arc["radius_m"], arc["radius_m"] + T)]
            else:
                x, z = x0 + direction[0] * s, z0 + direction[2] * s
                pts += [(x, z), (x + outward[0] * T, z + outward[2] * T)]
        xs, zs = [p[0] for p in pts], [p[1] for p in pts]
        return (min(xs), v0, min(zs)), (max(xs), v1, max(zs))

    slab = {"start_xyz_m": [x0, 0, z0], "end_xyz_m": [x1, 0, z1], "direction": direction, "outward": list(outward),
            "up": [0, 1, 0], "length_m": length, "height_m": H, "thickness_m": T,
            "openings": [{"entity_id": o, "kind": k, "offset_m": s, "width_m": w, "sill_m": v, "height_m": h}
                         for o, k, s, w, v, h in openings]}
    if arc:
        slab["arc"] = arc
    wall = _box(wir, eid, EntityType.WALL, *bounds(0, length, 0, H), name=eid.replace("-", " ").title(),
                room_id=room.id, length_m=round(length, 3), height_m=H, thickness_m=T, wall_slab=slab,
                mean_color_rgb=list(color))
    _contains(room, wall)
    for o, kind, s, w, v, h in openings:
        _contains(room, _box(wir, o, EntityType(kind), *bounds(s, s + w, v, v + h), name=f"Demo {kind}",
                             in_wall={"wall_id": eid, "offset_m": s, "width_m": w, "sill_m": v, "height_m": h}))


def _room(wir: WorldIR, storey: Entity, eid: str, name: str, poly) -> Entity:
    xs, zs = [p[0] for p in poly], [p[1] for p in poly]
    room = _box(wir, eid, EntityType.ROOM, (min(xs), 0, min(zs)), (max(xs), H, max(zs)), name=name,
                footprint_polygon_xyz_m=[[x, 0, z] for x, z in poly], footprint_basis={"up": [0, 1, 0]},
                floor_height_m=0.0, ceiling_height_min_m=H, floor_color_rgb=[150, 120, 90],
                ceiling_layers=[{"role": "ceiling", "height_above_floor_m": H,
                                 "polygon_xyz_m": [[x, H, z] for x, z in poly]}])
    _contains(storey, room)
    return room


def screens_world(store) -> WorldIR:
    wir = WorldIR(id="x")
    building = _box(wir, "demo-building", EntityType.BUILDING, (-3, 0, -2), (7.5, H, 3), name="Demo building")
    storey = _box(wir, "demo-storey", EntityType.STOREY, (-3, 0, -2), (7.5, H, 3), name="Demo storey")
    _contains(building, storey)

    # Room A, straight walls only; north and south are exactly 4.00 m. The world origin lies inside it.
    a = _room(wir, storey, "room-a", "Demo room A", [(-3, -2), (1, -2), (1, 3), (-3, 3)])
    _wall(wir, a, "wall-a-north", (-3, -2), (1, -2), (0, 0, -1))
    _wall(wir, a, "wall-a-east", (1, -2), (1, 3), (1, 0, 0), color=(180, 90, 60))
    _wall(wir, a, "wall-a-south", (1, 3), (-3, 3), (0, 0, 1))
    _wall(wir, a, "wall-a-west", (-3, 3), (-3, -2), (-1, 0, 0))
    north = wir.entities["wall-a-north"]
    north.name = "Wall with photo texture (demo picture)"
    north.custom_properties["appearance"] = {"texture": {"uri": "data:image/png;base64," + base64.b64encode(_checker()).decode(), "frame": {
        "origin": [-3, 0, -2], "u_axis": [1, 0, 0], "v_axis": [0, 1, 0], "u_range_m": [0, 4], "v_range_m": [0, H]}}}

    # Room B on the same storey: its east wall is a half circle holding a door and a window.
    arc = {"center_xyz_m": [5, 0, 0.5], "e1": [1, 0, 0], "e2": [0, 0, 1], "radius_m": 2.5,
           "start_angle_rad": -math.pi / 2, "sweep_rad": math.pi}
    curve = [(5 + 2.5 * math.cos(t), 0.5 + 2.5 * math.sin(t))
             for t in (-math.pi / 2 + math.pi * k / 24 for k in range(25))]
    b = _room(wir, storey, "room-b", "Demo room B", [(1, -2), *curve, (1, 3)])
    _wall(wir, b, "wall-b-north", (1, -2), (5, -2), (0, 0, -1))
    _wall(wir, b, "wall-b-curved", (5, -2), (5, 3), (1, 0, 0), arc=arc,
          openings=(("demo-door", "door", 1.5, 0.9, 0.0, 2.1), ("demo-window", "window", 4.5, 1.5, 0.9, 1.2)))
    _wall(wir, b, "wall-b-south", (5, 3), (1, 3), (0, 0, 1))
    _wall(wir, b, "wall-b-west", (1, 3), (1, -2), (-1, 0, 0))

    for eid, name, lo, hi, prov, room, extra in (
        ("demo-scanned-cabinet", "Cabinet (demo, stands for a scanned box)", (-2.8, 0, -1.8), (-1.8, 1.2, -1.3),
         Provenance.RECONSTRUCTED, a, {"mean_color_rgb": [90, 110, 130]}),
        ("demo-estimated-table", "Table (demo, estimated)", (2, 0, -1), (3.4, 0.75, -0.2), Provenance.INFERRED, b, {}),
        ("demo-size-only-block", "Block (demo, size only)", (2, 0, 1.4), (2.8, 0.9, 2.2), Provenance.RECONSTRUCTED,
         b, {}),
    ):
        _contains(room, _box(wir, eid, EntityType.FURNITURE, lo, hi, name=name, prov=prov, **extra))

    _textured_furniture(wir, b, store)

    from apps.api.routes_worlds_commands import apply_command

    # at the origin: inside room A, and the one place where a base-centre and a corner-relative catalogue box agree
    apply_command(wir, "create", "demo-catalogue-chair", {"catalog_id": "cc0-chair-office", "position": [0, 0, 0]})
    _contains(a, wir.entities["demo-catalogue-chair"])
    return wir


def _ok(response):
    if response.status_code not in (200, 201):
        raise RuntimeError(f"{response.request.method} {response.request.url}: {response.status_code} {response.text}")
    return response.json()


async def _commit_screens(world_id: str) -> None:
    from shapely.geometry import box, mapping

    from geo import boundaries
    from world_ir.places import BoundarySource

    async with get_sessionmaker()() as db:
        wir = screens_world(FileArtifactStore(svc.worldstore_root() / "pipeline-artifacts"))
        wir.id = world_id
        await svc.commit_version(db, world_id=world_id, world=wir, parent=None)
        # made-up boundaries around the demo anchor, so the breadcrumb has place rows to show
        imports = []
        for level, name, size in ((1, "Demo state", 1.0), (2, "Demo district", 0.2)):
            shape = box(ANCHOR[1] - size, ANCHOR[0] - size, ANCHOR[1] + size, ANCHOR[0] + size)
            source = BoundarySource(f"demo-ADM{level}", "DEMO boundaries (made up)", "https://example.test/demo",
                                    "not a real licence", "demo data", 2000, "2000-01-01T00:00:00+00:00")
            data = json.dumps({"type": "FeatureCollection", "features": [
                {"type": "Feature", "geometry": mapping(shape),
                 "properties": {"shapeID": name, "shapeName": name}}]}).encode()
            imports.append((boundaries.Level("IND", level, source), data))
        await boundaries.import_levels(db, svc.worldstore_root(), imports)


def seed_screens(client) -> dict:
    """Create the demo world, its town, site and one export through `client` (a TestClient on the app)."""
    wid = _ok(client.post("/api/worlds", json={"name": SCREENS_NAME, "latitude": ANCHOR[0], "longitude": ANCHOR[1]}))["id"]
    client.portal.call(_commit_screens, wid)
    _ok(client.post(f"/api/worlds/{wid}/cities",
                    json={"name": "Demo town", "blocks_x": 2, "blocks_y": 2, "origin": [40, 0, 0]}))
    site = _ok(client.post("/api/sites", json={"name": "Demo site"}))["id"]
    _ok(client.put(f"/api/sites/{site}/anchor", json={"lat": ANCHOR[0], "lon": ANCHOR[1]}))
    _ok(client.post(f"/api/sites/{site}/placements",
                    json={"world_id": wid, "label": "Demo site", "cell_x": 0, "cell_z": 0}))
    _ok(client.post(f"/api/worlds/{wid}/export", json={"format": "gltf"}))
    return {"worldId": wid, "siteId": site}


def screens() -> None:
    if not os.environ.get("DATABASE_URL"):
        sys.exit("set DATABASE_URL, STORAGE_ROOT and WORLDSTORE_ROOT first (see docs/engineering/BROWSER_CHECK.md)")
    from fastapi.testclient import TestClient
    from PIL import Image, ImageFilter

    from apps.api.main import app

    with TestClient(app) as client:
        made = seed_screens(client)
    # a deliberately blurred picture for the capture row
    photo = Path(os.environ.get("STORAGE_ROOT", ".")) / "demo-blurred.jpg"
    photo.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise((1280, 960), 80).filter(ImageFilter.GaussianBlur(12)).convert("RGB").save(photo)
    print(f"world  {made['worldId']}\nStudio http://localhost:3210/worlds/{made['worldId']}\nblurred photo {photo}")


def measured_room() -> WorldIR:
    """One 6 x 5 m room with a footprint and four solid walls: enough to read a wall's length and export a floor plan."""
    wir = WorldIR(id="x")
    storey = _box(wir, "storey", EntityType.STOREY, (0, 0, 0), (6, H, 5), name="Ground floor")
    room = _room(wir, storey, "room", "Room", [(0, 0), (6, 0), (6, 5), (0, 5)])
    # the floor-plan exporter reads the plan-view outline and its axes
    room.custom_properties["footprint_polygon_m"] = [[0, 0], [6, 0], [6, 5], [0, 5]]
    room.custom_properties["footprint_basis"] = {"up": [0, 1, 0], "e1": [1, 0, 0], "e2": [0, 0, 1]}
    for eid, start, end, outward in (("wall-n", (0, 0), (6, 0), (0, 0, -1)), ("wall-e", (6, 0), (6, 5), (1, 0, 0)),
                                     ("wall-s", (6, 5), (0, 5), (0, 0, 1)), ("wall-w", (0, 5), (0, 0), (-1, 0, 0))):
        _wall(wir, room, eid, start, end, outward)
        cp = wir.entities[eid].custom_properties
        cp["dimensions"] = {"length_m": {"value": cp["length_m"], "unit": "m", "basis": "made-up e2e value"}}
    return wir


async def main(world_id: str, wir: WorldIR) -> None:
    async with get_sessionmaker()() as db:
        wir.id = world_id
        await svc.commit_version(db, world_id=world_id, world=wir, parent=None)


if __name__ == "__main__":
    if sys.argv[1] == "screens":
        screens()
        sys.exit()
    if sys.argv[2:] == ["room"]:
        asyncio.run(main(sys.argv[1], measured_room()))
    else:
        asyncio.run(main(sys.argv[1], shell(float(sys.argv[2]) if len(sys.argv) > 2 else 6.0,
                                            float(sys.argv[3]) if len(sys.argv) > 3 else 5.0)))
