"""Tests for multi-session world adoption API & progressive project evolution (Tasks 6.2 & 6.3).

Verifies Decision 027 contracts through the API, with server-measured registration evidence
(see tests/test_adoption_safety.py for the evidence / staleness / geometry contracts):
1. A proposal's candidate is the second session's persisted reconstruction, aligned by a MEASURED registration.
2. Unmeasurable registration is refused with 422 (A11, A19); unmeasured feature evidence is UNKNOWN / non-automatic.
3. 5-state semantic ChangeSet: new, uncertain, conflicting (matched/updated depend on solver precision).
4. Strict Rule 18 protection: late reconstruction never overwrites manual user edits.
5. Atomic adoption transaction: version increment, HEAD move, and the proposal state machine.
"""

from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.routes_adoptions import _compute_change_set, _separate_reused_ids
from tests.test_adoption_safety import (
    HEAD_PTS,
    SESSION_PTS,
    _commit,
    _finished_job,
    _head,
    _propose,
    _s,
    _target,
    _wall,
    second_session,
)
from tests.test_reconstruction_lifecycle_semantics import client  # noqa: F401
from world_ir.geometry_data import MeshData
from world_ir.schema_v1 import (
    Entity,
    EntityType,
    Geometry,
    GeometryType,
    Material,
    Observation,
    Relationship,
    RelationshipKind,
    Surface,
)
from world_ir.world_v1 import WorldIR


def test_propose_and_commit_world_adoption_lifecycle(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    """Proposal, 5-state changeset, Rule 18 edit protection, explicit acceptance of UNKNOWN alignment, atomic commit."""
    target_edit_id = "wall_manual_edit_01"
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall(target_edit_id, (0.0, 0.0, 1.3)), _wall("wall_matched_01", (2.5, 0.0, 1.3))])

    cmd_res = client.post(f"/api/worlds/{wid}/commands", json={
        "command_type": "move", "entity_id": target_edit_id, "params": {"position": [10.0, 10.0, 0.0]},
        "description": "User adjusted wall manually"})
    assert cmd_res.status_code == 201

    # The second visit's reconstruction, in ITS frame: a new kitchen, a partial chair, and a wall that clashes with the manual edit
    kitchen = Entity(id="room_kitchen_02", type=EntityType.ROOM, name="Kitchen", custom_properties={"floor_area_m2": 15.0})
    chair = Entity(id="chair_uncertain_09", type=EntityType.FURNITURE, name="Obscured Chair", confidence=0.45,
                   custom_properties={"coverage_state": "PARTIALLY_OBSERVED", "position": list(_s((1.0, 1.0, 0.5)))})
    clash = _wall(target_edit_id, _s((0.0, 0.0, 1.3)))
    sid, *_ = second_session(client, entities=[kitchen, _wall("wall_kitchen_k01", _s((7.0, 2.0, 1.3))), chair, clash])

    prop_res = _propose(client, wid, sid, min_confidence=0.60)
    assert prop_res.status_code == 200, prop_res.text
    prop = prop_res.json()
    assert prop["adoption_id"].startswith("adp_") and prop["world_id"] == wid and prop["session_id"] == sid
    assert prop["status"] == "PROPOSED" and prop["automatic"] is False and prop["alignment_tier"] == "UNKNOWN"
    # the user edit committed a HEAD without a cloud: the measurement used the cloud of the ancestor it descends from
    assert prop["registration"]["target"]["points_from_version_id"] != prop["parent_version_id"]
    cs = prop["change_set"]
    assert "room_kitchen_02" in cs["new"] and "wall_kitchen_k01" in cs["new"]
    assert "chair_uncertain_09" in cs["uncertain"]
    assert target_edit_id in cs["conflicting"]  # clashing with the user edit

    aid = prop["adoption_id"]
    assert client.get(f"/api/worlds/{wid}/adoptions/{aid}").json()["adoption_id"] == aid

    commit_res = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit",
                             json={"resolutions": {target_edit_id: "keep_edit"}, "accept_unverified_alignment": True})
    assert commit_res.status_code == 200, commit_res.text
    assert commit_res.json()["status"] == "ADOPTED" and commit_res.json()["version_id"].startswith("v-")

    final = client.get(f"/api/worlds/{wid}/worldir").json()["entities"]
    assert "room_kitchen_02" in final and "wall_kitchen_k01" in final
    p = final[target_edit_id]["transform"]["position"]  # Rule 18: the manual edit was strictly retained
    assert p["x"] == 10.0 and p["y"] == 10.0
    k = final["wall_kitchen_k01"]["transform"]["position"]  # re-framed into the world frame
    assert abs(k["x"] - 7.0) < 0.2 and abs(k["y"] - 2.0) < 0.2


def test_proposal_ids_are_validated_before_touching_the_filesystem(tmp_path, monkeypatch):
    """The adoption id becomes a file name. A separator or dot segment must be refused BEFORE any filesystem
    access -- on Windows a backslash is a separator inside one URL segment, so \"..\\\\outside\" would read a
    file outside the proposal store (and the commit path would write to it)."""
    import json

    import pytest
    from fastapi import HTTPException

    import apps.api.routes_adoptions as ra

    proposals = tmp_path / "adoption-proposals"
    proposals.mkdir()
    monkeypatch.setattr(ra, "_proposals_dir", lambda: proposals)
    (tmp_path / "outside.json").write_text(json.dumps({"world_id": "wld_x"}), encoding="utf-8")
    (proposals / "adp_0123456789ab.json").write_text(json.dumps({"world_id": "wld_x"}), encoding="utf-8")

    for bad in (r"..\outside", "../outside", "..", r"C:\outside", ".hidden"):
        with pytest.raises(HTTPException) as ei:
            ra._load_proposal("wld_x", bad)
        assert ei.value.status_code == 404, bad
    path, data = ra._load_proposal("wld_x", "adp_0123456789ab")  # a real id still resolves
    assert path.name == "adp_0123456789ab.json" and data["world_id"] == "wld_x"


def test_refuse_unmeasurable_registration_with_422(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    """A session with no shared structure with HEAD is refused with 422 (A11, A19) -- no confidence is invented."""
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_x", (1, 1, 1))], points=SESSION_PTS + np.array([5000.0, 0.0, 0.0]))
    refuse_res = _propose(client, wid, sid, min_confidence=0.70)
    assert refuse_res.status_code == 422
    assert "Automatic cross-session alignment refused" in refuse_res.json()["detail"]


def test_reject_adoption_flow(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    """Verify proposal rejection and subsequent commit failure."""
    wid = _target(client, tmp_path, monkeypatch)
    sid, *_ = second_session(client, entities=[_wall("w_r", _s((3, 3, 1.3)))])
    prop_res = _propose(client, wid, sid)
    assert prop_res.status_code == 200, prop_res.text
    aid = prop_res.json()["adoption_id"]

    rej_res = client.post(f"/api/worlds/{wid}/adoptions/{aid}/reject")
    assert rej_res.status_code == 200 and rej_res.json()["status"] == "REJECTED"

    commit_res = client.post(f"/api/worlds/{wid}/adoptions/{aid}/commit", json={"accept_unverified_alignment": True})
    assert commit_res.status_code == 409 and "rejected" in commit_res.json()["detail"]


def _one_wall_world(x: float, **wall_kw) -> WorldIR:
    wall = Entity(id="wall-1", type=EntityType.STRUCTURE, transform={"position": {"x": x, "y": 0.0, "z": 0.0}}, **wall_kw)
    return WorldIR(id="w", name="w", entities={"wall-1": wall})


def test_same_id_from_another_session_is_not_treated_as_the_same_object():
    base, cand = _one_wall_world(0.0), _one_wall_world(6.0, geometry_ids=["geom-1"])
    cand.geometries["geom-1"] = Geometry(id="geom-1", type=GeometryType.BOX)
    cand.entities["door-1"] = Entity(id="door-1", type=EntityType.FURNITURE,
                                     relationships=[Relationship(kind=RelationshipKind.ATTACHED_TO, target_id="wall-1")])
    cand = _separate_reused_ids(base, cand, "sessionB", user_edited_ids=set())
    cs, _ = _compute_change_set(base, cand)
    new_id = "s-sessionB-wall-1"
    assert cs.conflicting == []
    assert new_id in cs.new and "wall-1" not in cs.new
    wall = cand.entities[new_id]
    assert wall.id == new_id and wall.custom_properties["source_entity_id"] == "wall-1"
    assert wall.geometry_ids == ["s-sessionB-geom-1"] and cand.geometries["s-sessionB-geom-1"].id == "s-sessionB-geom-1"
    assert "geom-1" not in cand.geometries
    assert cand.entities["door-1"].relationships[0].target_id == new_id


def test_same_id_same_place_still_matches():
    base, cand = _one_wall_world(0.0), _one_wall_world(0.01)
    cs, _ = _compute_change_set(base, _separate_reused_ids(base, cand, "sessionB", user_edited_ids=set()))
    assert cs.matched == ["wall-1"]


def test_user_edited_object_is_still_protected():
    base, cand = _one_wall_world(0.0), _one_wall_world(0.03)
    cand = _separate_reused_ids(base, cand, "sessionB", user_edited_ids={"wall-1"})
    cs, _ = _compute_change_set(base, cand, user_edited_ids={"wall-1"})
    assert cs.conflicting and cs.new == []


# ---- a second visit whose ids repeat the first's, end to end: these fail if the route stops renaming ----------------

def _room(eid: str, centre, **props) -> Entity:
    a, b = np.array(centre) - 1.0, np.array(centre) + 1.0
    return Entity(id=eid, type=EntityType.ROOM, name="Room",
                  custom_properties={"bounds_min": np.minimum(a, b).tolist(), "bounds_max": np.maximum(a, b).tolist(), **props})


def _session_room(eid: str, centre_in_target, **props) -> Entity:
    room = _room(eid, (0.0, 0.0, 0.0), **props)  # box whose centre is exactly the session-frame image of the target point
    c = _s(centre_in_target)
    room.custom_properties.update(bounds_min=(c - 1.0).tolist(), bounds_max=(c + 1.0).tolist())
    return room


def _door(**props) -> Entity:
    return Entity(id="door-new", type=EntityType.FURNITURE, name="Door",
                  relationships=[Relationship(kind=RelationshipKind.ATTACHED_TO, target_id="wall-1")],
                  custom_properties={"position": list(_s((3.0, 1.0, 1.0))), **props})


def _adopt(client, wid, sid) -> tuple[dict, dict]:  # noqa: F811
    prop = _propose(client, wid, sid)
    assert prop.status_code == 200, prop.text
    res = client.post(f"/api/worlds/{wid}/adoptions/{prop.json()['adoption_id']}/commit",
                      json={"accept_unverified_alignment": True})
    assert res.status_code == 200, res.text
    return prop.json()["change_set"], client.get(f"/api/worlds/{wid}/worldir").json()["entities"]


def test_adopted_references_follow_a_renamed_id(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("wall-1", (0.0, 0.0, 1.3))])
    door = _door(host_wall_id="wall-1", boundary_element_ids=["wall-1"], seam={"wall": "wall-1", "room_a": "room-000"})
    sid, *_ = second_session(client, entities=[_wall("wall-1", _s((6.0, 0.0, 1.3))), door,
                                              _room("room-000", _s((20.0, 0.0, 1.0)))])
    _, final = _adopt(client, wid, sid)
    wall = f"s-{sid[:8]}-wall-1"
    cp = final["door-new"]["custom_properties"]
    assert final["door-new"]["relationships"][0]["target_id"] == wall in final
    assert cp["host_wall_id"] == wall and cp["boundary_element_ids"] == [wall] and cp["seam"]["wall"] == wall
    assert final[wall]["custom_properties"]["source_entity_id"] == "wall-1"


def test_a_different_room_or_class_under_a_repeated_id_is_kept(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch,
                  entities=[_room("room-000", (0.0, 0.0, 1.0)), _wall("thing-1", (8.0, 0.0, 1.3))])
    other = _wall("thing-1", _s((8.0, 0.0, 1.3)))
    other.type = EntityType.FURNITURE  # same place, another class
    sid, *_ = second_session(client, entities=[_session_room("room-000", (12.0, 0.0, 1.0)), other])
    cs, final = _adopt(client, wid, sid)
    ids = {f"s-{sid[:8]}-room-000", f"s-{sid[:8]}-thing-1"}
    assert ids <= set(cs["new"]) and ids <= set(final) and {"room-000", "thing-1"} <= set(final)


def test_references_to_a_renamed_object_matched_by_place_point_at_the_world_object(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch,
                  entities=[_wall("wall-7", (0.0, 0.0, 1.3)), _wall("wall-1", (5.0, 0.0, 1.3))])
    sid, *_ = second_session(client, entities=[_wall("wall-1", _s((0.0, 0.0, 1.3))), _door(host_wall_id="wall-1")])
    cs, final = _adopt(client, wid, sid)
    assert "wall-7" in cs["matched"] + cs["updated"], cs
    assert final["door-new"]["relationships"][0]["target_id"] == "wall-7"
    assert final["door-new"]["custom_properties"]["host_wall_id"] == "wall-7"
    assert f"s-{sid[:8]}-wall-1" not in final and final["wall-1"]["transform"]["position"]["x"] == 5.0


def test_adoption_brings_what_the_entities_refer_to(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    import apps.api.worldstore_service as ws
    from exporters.gltf.exporter import export_to_glb
    from world_ir.artifact_store import FileArtifactStore

    png = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 40, 40)).save(png, "PNG")
    png = png.getvalue()
    corners = [_s(p) for p in ((6.0, 0.0, 0.0), (8.0, 0.0, 0.0), (8.0, 0.0, 2.0), (6.0, 0.0, 2.0))]
    mesh = MeshData(vertices=tuple(tuple(map(float, p)) for p in corners), faces=((0, 1, 2), (0, 2, 3))).to_bytes()
    mesh_uri, mesh_hash = FileArtifactStore(tmp_path / "scratch").put(mesh)
    png_uri, png_hash = FileArtifactStore(tmp_path / "scratch").put(png)

    # the first visit already uses the material id, for something else
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("wall_a", (0.0, 0.0, 1.3))])
    _commit(wid, lambda w: w.materials.__setitem__("mat-1", Material(id="mat-1", name="old paint")), points=HEAD_PTS)

    wall = _wall("wall_new", _s((7.0, 0.0, 1.0)), geometry_ids=["geom-new"])
    wall.surface_ids = ["surf-1"]
    wall.custom_properties.update(observation_ids=["obs-1"], appearance={"texture": {
        "uri": png_uri, "hash": png_hash,
        "frame": {"origin": corners[0].tolist(), "u_axis": [1.0, 0.0, 0.0], "v_axis": [0.0, 0.0, 1.0],
                  "u_range_m": [0.0, 2.0], "v_range_m": [0.0, 2.0]}}})

    def extras(w: WorldIR) -> None:
        w.materials["mat-1"] = Material(id="mat-1", name="brick")
        w.materials["mat-unused"] = Material(id="mat-unused")
        w.surfaces["surf-1"] = Surface(id="surf-1", geometry_id="geom-new", material_id="mat-1")
        w.observations["obs-1"] = Observation(id="obs-1", sensor_type="camera")

    sid, wb, _ = second_session(client, entities=[wall], pipeline_blobs=[mesh, png], geometries=[
        Geometry(id="geom-new", type=GeometryType.MESH, data_uri=mesh_uri, data_hash=mesh_hash)])
    vid = _commit(wb, extras, points=SESSION_PTS)
    _finished_job(sid, vid, minutes=1)

    _adopt(client, wid, sid)
    world = ws.get_store().load_version(_head(client, wid))
    surface = world.surfaces[world.entities["wall_new"].surface_ids[0]]
    assert world.materials[surface.material_id].name == "brick"
    assert world.materials["mat-1"].name == "old paint"  # never overwritten
    assert "obs-1" in world.observations and "mat-unused" not in world.materials
    glb = export_to_glb(world, artifact_store=FileArtifactStore(ws.worldstore_root() / "pipeline-artifacts"))
    assert png in glb


def _visit_with(client, entities, extras, **kw) -> str:  # noqa: F811
    """A second session whose reconstruction also carries what ``extras`` writes into its world."""
    sid, wb, _ = second_session(client, entities=entities, **kw)
    _finished_job(sid, _commit(wb, extras, points=SESSION_PTS), minutes=1)
    return sid


def test_adoption_brings_what_points_at_the_adopted_entities(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    import apps.api.worldstore_service as ws

    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("wall_a", (0.0, 0.0, 1.3))])

    def extras(w: WorldIR) -> None:  # as perception/architecture/adapters.py writes them: the wall names neither
        w.materials["mat-only"] = Material(id="mat-only")
        w.surfaces["surf-wall_new"] = Surface(id="surf-wall_new", geometry_id="geom-new", material_id="mat-only",
                                              custom_attributes={"entity_id": "wall_new"})

    sid = _visit_with(client, [_wall("wall_new", _s((7.0, 0.0, 1.0)), geometry_ids=["geom-new"])], extras,
                      geometries=[Geometry(id="geom-new", type=GeometryType.BOX)])
    _adopt(client, wid, sid)
    world = ws.get_store().load_version(_head(client, wid))
    assert "surf-wall_new" in world.surfaces and "mat-only" in world.materials


def test_a_malformed_artifact_uri_does_not_stop_the_commit(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("wall_a", (0.0, 0.0, 1.3))])
    wall = _wall("wall_new", _s((7.0, 0.0, 1.0)))
    wall.custom_properties["note"] = "artifact://abc"
    sid, *_ = second_session(client, entities=[wall])
    _adopt(client, wid, sid)


def test_an_item_changed_by_place_matching_does_not_overwrite_head(client: TestClient, tmp_path, monkeypatch):  # noqa: F811
    import apps.api.worldstore_service as ws

    def surf(w: WorldIR) -> None:  # identical in both worlds until wall_x is recognised as wall_2
        w.surfaces["surf-a"] = Surface(id="surf-a", custom_attributes={"entity_id": "wall_x"})

    wid = _target(client, tmp_path, monkeypatch, entities=[_wall("wall_2", (0.0, 0.0, 1.3))])
    _commit(wid, surf, points=HEAD_PTS)
    door = _door()
    door.relationships, door.surface_ids = [], ["surf-a"]
    sid = _visit_with(client, [_wall("wall_x", _s((0.0, 0.0, 1.3))), door], surf)
    _adopt(client, wid, sid)
    world = ws.get_store().load_version(_head(client, wid))
    assert world.surfaces["surf-a"].custom_attributes["entity_id"] == "wall_x"
    assert world.surfaces[world.entities["door-new"].surface_ids[0]].custom_attributes["entity_id"] == "wall_2"
