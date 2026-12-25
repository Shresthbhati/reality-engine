"""TX06: the furniture texture reaches people: the reconstruct job runs it and the glTF/GLB export carries it."""

from __future__ import annotations

import io
import logging
import struct

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")

from exporters.gltf.exporter import export_to_glb, export_to_gltf_with_report  # noqa: E402
from tests.gltf_validation import parse_glb, validate_glb  # noqa: E402
from tests.test_mesh_appearance import (  # noqa: E402
    CAMS, INTR, H, W, _render, _turn_world, _views, _world,
)
from tests.test_reconstruction_lifecycle_semantics import _setup, _wait, client  # noqa: E402,F401
from world_ir.geometry_data import MeshData  # noqa: E402
from perception.materials.mesh_appearance import attach_mesh_appearance  # noqa: E402
from perception.materials.surface_appearance import SurfaceView  # noqa: E402


def _code(local):
    """A colour that says where in the cabinet's own frame a point is, so a wrong or flipped picture cannot pass."""
    return np.clip((local + 0.25) * 150 + 20, 0, 255)


def _coded_views(up):
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(uu - INTR.cx) / INTR.fx, (vv - INTR.cy) / INTR.fy, np.ones_like(uu)], axis=-1)
    out = []
    for view, pos in zip(_views(up), CAMS):
        (p, R), _, depth = _render(pos, False)
        img = _code(p + depth[..., None] * (rays @ R.T)).round().astype(np.uint8)
        out.append(SurfaceView(view.view_id, view.camera, img, depth))
    return out


def _textured_world(up):
    """A cabinet with all 12 triangles of its box, textured by the real projector."""
    world, store = _world(up)
    geom = world.geometries["geom-obj-fit"]
    mesh = MeshData.from_bytes(store.get(geom.data_uri))
    tris = []
    for axis in range(3):
        b, c = (1 << a for a in range(3) if a != axis)
        for s in (0, 1 << axis):
            tris += [(s, s | b, s | b | c), (s, s | b | c, s | c)]
    geom.data_uri, geom.data_hash = store.put(MeshData(vertices=mesh.vertices, faces=tuple(tris)).to_bytes())
    centre = np.mean(mesh.vertices, axis=0)
    world.entities["obj"].transform = {"position": dict(zip("xyz", map(float, centre)))}
    attach_mesh_appearance(world, _coded_views(up), artifact_store=store)
    return world, store


def _read(gltf, binary, index):
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[acc["type"]]
    fmt = {5123: "H", 5125: "I", 5126: "f"}[acc["componentType"]]
    flat = struct.unpack_from(f"<{acc['count'] * width}{fmt}", binary, view["byteOffset"] + acc.get("byteOffset", 0))
    return np.array(flat).reshape(acc["count"], width)


def _image(gltf, binary, prim):
    tex = gltf["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    view = gltf["bufferViews"][gltf["images"][gltf["textures"][tex]["source"]]["bufferView"]]
    png = binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
    return np.array(Image.open(io.BytesIO(png)).convert("RGBA"))


def _textured(gltf, prim):
    mat = gltf["materials"][prim["material"]] if "material" in prim else {}
    return "baseColorTexture" in mat.get("pbrMetallicRoughness", {})


@pytest.mark.parametrize("up", ["y", "z"])
def test_each_textured_face_shows_its_own_picture_the_right_way_up(up):
    world, store = _textured_world(up)
    glb = export_to_glb(world, store)
    validate_glb(glb)
    gltf, binary = parse_glb(glb)
    faces = world.entities["obj"].custom_properties["furniture_appearance"]["faces"]
    node = gltf["nodes"][0]
    prims = gltf["meshes"][node["mesh"]]["primitives"]
    textured = [p for p in prims if _textured(gltf, p)]
    assert len(textured) == sum(f["texture"] is not None for f in faces.values()) >= 4

    M, shown = _turn_world(up), 0
    for prim in textured:
        pos = _read(gltf, binary, prim["attributes"]["POSITION"]) + node["translation"]
        uv = _read(gltf, binary, prim["attributes"]["TEXCOORD_0"])
        image = _image(gltf, binary, prim)
        samples = []
        for tri in _read(gltf, binary, prim["indices"]).reshape(-1, 3).astype(int):
            for weights in ((0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
                u, v = np.array(weights) @ uv[tri]
                texel = image[int(np.clip(v * image.shape[0], 0, image.shape[0] - 1)),
                              int(np.clip(u * image.shape[1], 0, image.shape[1] - 1))]
                if texel[3]:
                    want = _code((np.array(weights) @ pos[tri]) @ M)        # back into the cabinet's frame
                    assert np.abs(texel[:3].astype(float) - want).max() < 10, (texel[:3], want)
                    samples.append(texel)
        shown += len(samples)
    assert shown >= 0.8 * 6 * len(textured)

    assert node["extras"]["furniture_appearance"]["shape"] == "estimated"
    assert "estimated shape" in node["extras"]["furniture_appearance"]["note"]
    plain = [p for p in prims if not _textured(gltf, p)]
    assert plain and all("TEXCOORD_0" not in p["attributes"] for p in plain)
    assert sum(gltf["accessors"][p["indices"]]["count"] for p in prims) == 36        # no triangle lost or doubled


def test_an_unusable_face_photo_is_reported_and_the_face_stays_plain():
    world, store = _textured_world("z")
    face = world.entities["obj"].custom_properties["furniture_appearance"]["faces"]["part0/y0"]
    face["texture"]["uri"] = "artifact://" + "0" * 64
    gltf, report = export_to_gltf_with_report(world, store)
    prims = gltf["meshes"][gltf["nodes"][0]["mesh"]]["primitives"]
    assert sum(gltf["accessors"][p["indices"]]["count"] for p in prims) == 36
    assert len(report.warnings) == 1 and "part0/y0" in report.warnings[0]


def test_a_texture_of_an_older_shape_is_not_mapped_on_the_new_one():
    world, store = _textured_world("z")
    world.entities["obj"].custom_properties["furniture_appearance"]["geometry_id"] = "geom-old"
    gltf, _ = export_to_gltf_with_report(world, store)
    assert "images" not in gltf


# --- the reconstruct job ---------------------------------------------------------------------------------------------


def _run_job(client, tmp_path, monkeypatch, furniture):
    import engine.pipeline.photo_appearance as wiring

    monkeypatch.setattr(wiring, "attach_mesh_appearance", furniture)
    sid, wid = _setup(client, tmp_path, monkeypatch)
    job = _wait(client, client.post(f"/api/sessions/{sid}/reconstruct").json()["job_id"])
    assert job["status"] in ("succeeded", "partial"), job
    return client.get(f"/api/worlds/{wid}/worldir").json()


@pytest.mark.parametrize("already_measured", [False, True])
def test_the_job_builds_views_once_and_textures_the_furniture(client, tmp_path, monkeypatch, already_measured):
    import apps.api.jobs as jobs
    import perception.materials.room_surfaces as rooms

    built, used = [], {}
    real = rooms.views_from_photos

    def build(*args):
        out = real(*args)
        built.append(out[0])
        return out

    monkeypatch.setattr(rooms, "views_from_photos", build)
    monkeypatch.setattr(rooms, "measure_world_appearance", lambda world, views, **kw: used.update(room=views))
    if already_measured:
        monkeypatch.setattr(jobs, "attach_furniture_fits",
                            lambda world, **kw: world.metadata.update(surface_appearance={"available": True}))

    def furniture(world, views, *, artifact_store):
        assert artifact_store is not None
        used["furniture"] = views

    _run_job(client, tmp_path, monkeypatch, furniture)
    assert len(built) == 1 and used["furniture"] is built[0]
    assert used.get("room") is (None if already_measured else built[0])


def test_a_furniture_texture_failure_is_logged_and_recorded_and_the_job_still_succeeds(client, tmp_path, monkeypatch,
                                                                                       caplog):
    def furniture(world, views, *, artifact_store):
        raise RuntimeError("boom")

    with caplog.at_level(logging.WARNING, logger="reality.api.jobs"):
        world = _run_job(client, tmp_path, monkeypatch, furniture)
    assert world["metadata"]["furniture_appearance"] == {"available": False, "reason": "RuntimeError: boom"}
    assert any("boom" in r.getMessage() for r in caplog.records)


def test_the_viewer_can_read_the_fitted_mesh_and_every_face_photo():
    from apps.api.routes_artifacts import _referenced_hashes

    world, _ = _textured_world("z")
    faces = world.entities["obj"].custom_properties["furniture_appearance"]["faces"].values()
    want = {f["texture"]["uri"] for f in faces if f["texture"]} | {world.geometries["geom-obj-fit"].data_uri}
    assert {u.removeprefix("artifact://") for u in want} <= _referenced_hashes(world)
