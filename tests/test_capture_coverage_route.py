"""The route calls world_cameras itself, so it must hand it a real auth context (it used to answer 500)."""
from fastapi.testclient import TestClient

from apps.api import worldstore_service as svc
from apps.api.db import get_sessionmaker
from apps.api.main import app
from world_ir import Entity, EntityType
from world_ir.world_v1 import WorldIR


async def _commit_room(world_id: str) -> None:
    world = WorldIR(id=world_id)
    world.entities["room"] = Entity(id="room", type=EntityType.ROOM, custom_properties={
        "footprint_polygon_xyz_m": [[0, 0, 0], [4, 0, 0], [4, 0, 5], [0, 0, 5]]})
    async with get_sessionmaker()() as db:
        await svc.commit_version(db, world_id=world_id, world=world, parent=None)


def test_capture_coverage_of_a_measured_room_without_cameras_answers():
    with TestClient(app) as client:
        wid = client.post("/api/worlds", json={"name": "coverage"}).json()["id"]
        client.portal.call(_commit_room, wid)
        res = client.get(f"/api/worlds/{wid}/capture-coverage")
        assert res.status_code == 200, res.text
        assert res.json()["reason"] == "no registered camera poses for the current model"
