"""A ceiling fan reaches the world/GLB only from a "ceiling fan" detection or an explicit user placement."""
import math

import numpy as np
import pytest
from PIL import Image

from engine.pipeline.open_vocab_furniture import PROMPTS, clean_detections
from engine.pipeline.single_image import bootstrap_single_image
from evidence.image_check import inspect_image
from evidence.session import EvidenceItem, EvidenceKind
from exporters.gltf.exporter import export_to_gltf
from perception.depth.interface import DepthMap
from perception.instances.furniture_from_detections import FurnitureDetection
from provenance import Provenance
from tests.test_furniture_commands_and_undo import _setup, _wait, client  # noqa: F401

W, H = 320, 240


def _room(tmp_path):
    p = tmp_path / "room.png"
    Image.fromarray(np.full((H, W, 3), 128, np.uint8)).save(p)
    f = (W / 2) / math.tan(math.radians(30))
    vals = []
    for v in range(H):
        dy = v - H / 2
        z = 4.0 if abs(dy) <= 1 else min((1.0 if dy > 0 else 0.8) * f / abs(dy), 4.0)
        vals.append([1.0 / z - 0.25] * W)
    item = EvidenceItem(id="ev-room", kind=EvidenceKind.PHOTO, source_uri=p.as_uri())
    return item, inspect_image(p), DepthMap(evidence_id="x", width=W, height=H, values=vals)


def _fans(world):
    return [e for e in world.entities.values() if e.custom_properties.get("entity_class") == "electrical.fan"]


def test_the_detector_asks_for_ceiling_fans_and_keeps_the_box():
    assert "ceiling fan" in PROMPTS
    (d,) = clean_detections([("ceiling fan", 0.8, (10, 10, 100, 60))], view_id="v", src_size=(W, H), grid_size=(W, H))
    assert d.label == "ceiling fan"


def test_detection_places_the_assembly_on_the_ceiling_without_inventing_parts_or_sizes(tmp_path):
    item, facts, dm = _room(tmp_path)
    det = FurnitureDetection(label="ceiling fan", score=0.8, box_xyxy=(120, 10, 200, 40), view_id=item.id)
    res = bootstrap_single_image(item, facts, depth_map=dm, furniture_detections=[det])
    (fan,) = _fans(res.world)
    parts = [res.world.entities[i] for i in fan.component_ids]
    assert [p.custom_properties["part"] for p in parts] == ["motor", "hub"]     # no unseen rod or blades
    assert all(not p.geometry_ids for p in parts) and not fan.geometry_ids
    assert fan.custom_properties["blade_count_state"] == "unknown"
    assert fan.custom_properties["dimensions"]["footprint_diameter"]["state"] == "RECONSTRUCTED"
    assert fan.transform["position"]["y"] > 0 and fan.provenance == Provenance.RECONSTRUCTED
    node = next(n for n in export_to_gltf(res.world)["nodes"] if n["name"] == "Ceiling fan")
    assert "mesh" not in node and node["extras"]["rotation_axis"]["direction"][1] == pytest.approx(-1.0, abs=0.05)


@pytest.mark.parametrize("dets", [[], [("sofa", 0.9)], [("ceiling fan", 0.3)]])
def test_no_fan_without_a_confident_fan_detection(tmp_path, dets):
    item, facts, dm = _room(tmp_path)
    boxes = [FurnitureDetection(label=l, score=s, box_xyxy=(120, 10, 200, 40), view_id=item.id) for l, s in dets]
    assert _fans(bootstrap_single_image(item, facts, depth_map=dm, furniture_detections=boxes).world) == []


def test_user_placement_through_the_command_route_is_labelled_and_undoable(client, tmp_path, monkeypatch):  # noqa: F811
    sid, wid = _setup(client, tmp_path, monkeypatch)
    _wait(client, client.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"])
    ids = lambda: set(client.get(f"/api/worlds/{wid}/worldir").json()["entities"])  # noqa: E731
    before = ids()
    body = {"command_type": "create", "entity_id": "fan-1", "params": {
        "assembly": "ceiling_fan", "position": [1, 3, 2], "rod_length": 0.3, "rod_radius": 0.012,
        "blade_count": 3, "blade_length": 0.5, "blade_width": 0.12}}
    r = client.post(f"/api/worlds/{wid}/commands", json=body)
    assert r.status_code == 201, r.text
    ents = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    made = {k: v for k, v in ents.items() if k not in before}
    assert set(made) == {"fan-1", "fan-1_rod", "fan-1_motor", "fan-1_hub", "fan-1_blade1", "fan-1_blade2", "fan-1_blade3"}
    assert all(e["custom_properties"]["source"] == "user-specified" for e in made.values())
    assert client.get(f"/api/worlds/{wid}/export/glb").status_code in (200, 404)
    assert client.post(f"/api/worlds/{wid}/undo").status_code == 200
    assert ids() == before
    assert client.post(f"/api/worlds/{wid}/redo").status_code == 200
    assert ids() - before == set(made)
    assert client.post(f"/api/worlds/{wid}/commands", json={"command_type": "delete", "entity_id": "fan-1"}).status_code == 201
    assert ids() == before
    bad = {**body, "params": {**body["params"], "blade_length": -1}}
    assert client.post(f"/api/worlds/{wid}/commands", json=bad).status_code == 422
