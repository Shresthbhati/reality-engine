#!/usr/bin/env python3
"""Build and verify an inspectable WorldIR from the real South Building dataset.

Evidence used (all real, all committed): the 32 photographs under datasets/south_building/images and the COLMAP
sparse reference model shipped with the example set (cameras/images/points3D text). What the world CLAIMS:

  * one sparse point cloud of the reference model's points that are supported by >= 2 of the 32 committed images,
    stored as a content-addressed artifact, in the model's own frame (session-local) and units (model_unit);
  * 32 camera entities with their model poses, image hash and intrinsics (rescaled to the committed 1024 px images);
  * explicit UNKNOWN regions for everything the evidence does not cover.

What it does NOT claim: metric scale (SfM has none; the world's scale state is `relative`), a building envelope,
storeys, rooms, walls or openings (photographs of an exterior; nothing was derived, so nothing exists), accuracy
against a survey (the reference model is itself an SfM result), or that unobserved regions are empty.

    python scripts/build_south_building_worldir.py --build     # writes datasets/south_building/runs/worldir/
    python scripts/build_south_building_worldir.py --verify    # reloads from disk in THIS fresh process and compares
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from provenance import Provenance  # noqa: E402
from world_ir.artifact_store import FileArtifactStore  # noqa: E402
from world_ir.building_stages import building_stage_report  # noqa: E402
from world_ir.completeness import assess_world_completeness  # noqa: E402
from world_ir.coordinates import Frame  # noqa: E402
from world_ir.geometry_data import PointCloudData  # noqa: E402
from world_ir.geometry_quality import assess_world_geometry  # noqa: E402
from world_ir.schema_v1 import Entity, EntityType, Geometry, GeometryType, Observation, Vector3  # noqa: E402
from world_ir.unknown_region import add_unknown_region  # noqa: E402
from world_ir.validation import validate_world_ir  # noqa: E402
from world_ir.validation_policy import blocking_issues  # noqa: E402
from world_ir.world_v1 import WorldIR  # noqa: E402

DATASET = REPO / "datasets" / "south_building"
OUT = DATASET / "runs" / "worldir"
WORLD_ID = "world-south-building-reference-sfm"
GEOM_ID = "geom-south-building-sparse-cloud"
MODEL_FRAME = Frame.SESSION_LOCAL.value
UNITS = "model_unit"


def parse_cameras(path: Path) -> dict:
    cams = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            p = line.split()
            cams[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]), "params": [float(v) for v in p[4:]]}
    return cams


def parse_images(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    out, i = {}, 0
    while i < len(lines):
        s = lines[i].strip()
        i += 1
        if not s or s.startswith("#"):
            continue
        p = s.split()
        out[int(p[0])] = {"q": [float(v) for v in p[1:5]], "t": [float(v) for v in p[5:8]], "camera_id": int(p[8]), "name": p[9]}
        i += 1  # the 2D observation row
    return out


def quat_rotation(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def parse_points(path: Path, subset_ids: set):
    """(kept, total, kept_rows): keep points seen by >= 2 committed images."""
    rows, total = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        total += 1
        track = [int(v) for v in p[8::2]]
        in_subset = sum(1 for t in track if t in subset_ids)
        if in_subset >= 2:
            rows.append((float(p[1]), float(p[2]), float(p[3]), int(p[4]), int(p[5]), int(p[6]), float(p[7]), in_subset, len(track)))
    return rows, total


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    manifest = json.loads((DATASET / "MANIFEST.json").read_text(encoding="utf-8"))
    committed = {e["file"]: e for e in manifest["committed_subset"]["images"]}
    cams = parse_cameras(DATASET / "sparse" / "cameras.txt")
    images = {iid: im for iid, im in parse_images(DATASET / "sparse" / "images.txt").items() if im["name"] in committed}
    rows, total_points = parse_points(DATASET / "sparse" / "points3D.txt", set(images))
    if not rows or not images:
        raise SystemExit("no reference points/poses for the committed images; refusing to build an empty world")

    store = FileArtifactStore(OUT / "artifacts")
    cloud = PointCloudData.from_positions([r[:3] for r in rows], colors=[r[3:6] for r in rows])
    uri, digest = store.put(cloud.to_bytes())
    xs, ys, zs = zip(*[r[:3] for r in rows])
    errs = sorted(r[6] for r in rows)
    lens = sorted(r[7] for r in rows)
    q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]  # noqa: E731
    trace = {"session_id": "south-building-reference-model", "backend": "colmap-reference-model-shipped-with-dataset",
             "config": {"point_filter": "track has >= 2 views among the 32 committed images", "source": "datasets/south_building/sparse"}}
    image_names = sorted(im["name"] for im in images.values())

    w = WorldIR(
        id=WORLD_ID, name="South Building (reference SfM, exterior photographs)", version=1,
        coordinate_frame=Frame.SESSION_LOCAL, global_provenance=Provenance.RECONSTRUCTED,
        metadata={
            "scale": {"state": "relative", "note": "COLMAP model units; no metric anchor exists in this evidence"},
            "dataset": {"identity": manifest["identity"], "source_url": manifest["source"]["url"],
                        "source_sha256": manifest["source"]["original_sha256"], "credit": manifest["source"]["credit"],
                        "committed_images": len(committed), "reference_model": manifest["ground_truth"]["note"]},
            "claims": ["sparse reconstruction of the observed exterior", "camera poses in the model frame"],
            "not_claimed": ["metric scale", "building envelope", "storeys", "rooms", "walls", "openings",
                            "interior", "completeness of unobserved regions", "accuracy against a survey"],
            "point_filter": {"total_points_in_reference_model": total_points, "kept": len(rows)},
        },
    )
    w.geometries[GEOM_ID] = Geometry(
        id=GEOM_ID, type=GeometryType.POINTCLOUD, vertex_count=len(rows), data_uri=uri, data_hash=digest,
        bounds_min=Vector3(min(xs), min(ys), min(zs)), bounds_max=Vector3(max(xs), max(ys), max(zs)),
        provenance=Provenance.RECONSTRUCTED, confidence=None, frame=MODEL_FRAME, units=UNITS, metric_status="relative",
        evidence_ids=image_names, created_in_version=w.version,
        quality_metrics={"reprojection_error_px": {"median": q(errs, .5), "p95": q(errs, .95), "max": errs[-1],
                                                   "resolution": "reference model 3072x2304, not the committed 1024 px images"},
                         "views_in_subset": {"median": q(lens, .5), "p95": q(lens, .95), "max": lens[-1]},
                         "extent_p01_p99": {a: [q(sorted(v), .01), q(sorted(v), .99)] for a, v in zip("xyz", (xs, ys, zs))}},
    )
    w.entities["south-building-sparse-reconstruction"] = Entity(
        id="south-building-sparse-reconstruction", type=EntityType.STRUCTURE, name="South Building sparse reconstruction",
        geometry_ids=[GEOM_ID], provenance=Provenance.RECONSTRUCTED, confidence=None,
        semantic_labels=["sparse_point_cloud", "exterior_observation"],
        observations=[Observation(id=f"obs-{n}", sensor_type="camera_image", frame_id=MODEL_FRAME, data_uri=f"file://datasets/south_building/images/{n}",
                                  data_hash=committed[n]["sha256"], confidence=None) for n in image_names],
        custom_properties={"reconstruction": trace, "classification": "unclassified point set; not asserted to be the building envelope"},
    )
    for iid, im in sorted(images.items()):
        cam = cams[im["camera_id"]]
        scale = committed[im["name"]]["width"] / cam["width"]
        R = quat_rotation(im["q"])
        centre = [-sum(R[r][c] * im["t"][r] for r in range(3)) for c in range(3)]
        eid = f"camera-{Path(im['name']).stem}"
        w.entities[eid] = Entity(
            id=eid, type=EntityType.SENSOR, name=im["name"], provenance=Provenance.RECONSTRUCTED, confidence=None,
            observations=[Observation(id=f"obs-{im['name']}", sensor_type="camera_image", confidence=None, frame_id=MODEL_FRAME,
                                      data_uri=f"file://datasets/south_building/images/{im['name']}", data_hash=committed[im["name"]]["sha256"],
                                      metadata={"width": committed[im["name"]]["width"], "height": committed[im["name"]]["height"]})],
            custom_properties={
                "reconstruction": trace, "frame": MODEL_FRAME, "units": UNITS,
                "pose": {"convention": "x_cam = R @ X_world + t", "R": R, "t": im["t"], "centre": centre, "quaternion_wxyz": im["q"]},
                "intrinsics": {"model": cam["model"], "reference_resolution": [cam["width"], cam["height"]],
                               "image_resolution": [committed[im["name"]]["width"], committed[im["name"]]["height"]],
                               "params_at_image_resolution": [v * scale if k < 3 else v for k, v in enumerate(cam["params"])]},
            },
        )
    for rid, why in (("unobserved-interior", "no interior photograph exists in this dataset"),
                     ("unobserved-facades-and-roof", "capture positions cover only part of the exterior; extent of what is unseen is not determinable from this evidence"),
                     ("unobserved-building-structure", "no evidence was supplied from which storeys, rooms, walls or openings could be derived")):
        add_unknown_region(w, rid, why, frame=MODEL_FRAME)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "world.json").write_text(w.to_json(), encoding="utf-8")
    return report(w, store, reloaded=False)


def report(w: WorldIR, store, reloaded: bool) -> dict:
    v = validate_world_ir(w, artifact_store=store)
    comp = assess_world_completeness(w)
    rep = {
        "world_id": w.id, "reloaded_from_disk": reloaded, "world_json_sha256": hashlib.sha256(w.to_json().encode()).hexdigest(),
        "entities": len(w.entities), "geometries": len(w.geometries),
        "validation": {"valid": v.is_valid(), "errors": [str(i) for i in v.errors], "warnings": [str(i) for i in v.warnings]},
        "gates": {"persist_blockers": [str(i) for i in blocking_issues(v, "persist")], "export_blockers": [str(i) for i in blocking_issues(v, "export")]},
        "completeness": comp.to_dict(),
        "building_stages": building_stage_report(w).to_dict(),
        "geometry_payload_quality": [q.to_dict() for q in assess_world_geometry(w, store)],
    }
    (OUT / ("report.verify.json" if reloaded else "report.json")).write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    return rep


def verify() -> dict:
    """Reload the persisted world and its artifact in this (fresh) process and require identical semantics."""
    store = FileArtifactStore(OUT / "artifacts")
    text = (OUT / "world.json").read_text(encoding="utf-8")
    w = WorldIR.from_json(text)
    assert w.to_json() == text, "world JSON did not round-trip byte-identically"
    g = w.geometries[GEOM_ID]
    cloud = PointCloudData.from_bytes(store.get(g.data_uri))
    assert hashlib.sha256(store.get(g.data_uri)).hexdigest() == g.data_hash, "artifact hash mismatch after reload"
    assert len(cloud.points) == g.vertex_count and (g.frame, g.units, g.metric_status) == (MODEL_FRAME, UNITS, "relative")
    assert g.evidence_ids and g.created_in_version == w.version
    rep = report(w, store, reloaded=True)
    first = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    assert rep["world_json_sha256"] == first["world_json_sha256"], "reloaded world differs from the built one"
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    rep = build() if args.build else verify()
    print(json.dumps({k: rep[k] for k in ("world_id", "entities", "geometries", "reloaded_from_disk")}, sort_keys=True))
    print("valid:", rep["validation"]["valid"], "| errors:", len(rep["validation"]["errors"]), "| warnings:", len(rep["validation"]["warnings"]))
    print("persist blockers:", len(rep["gates"]["persist_blockers"]), "| export blockers:", len(rep["gates"]["export_blockers"]))
    for s in rep["building_stages"]["stages"]:
        print(f"  {s['stage']:<28} {s['status']:<20} {s['count']}")
    print("unknown regions:", rep["building_stages"]["unknown_regions"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
