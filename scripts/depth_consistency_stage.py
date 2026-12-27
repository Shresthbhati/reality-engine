#!/usr/bin/env python3
"""Measure cross-view depth consistency on a stored COLMAP workspace.

Loads a staging directory that holds the photographs and a sparse model,
estimates Depth Anything V2 relative depth for every registered image,
aligns each map to that image's OWN observed keypoints (the same
alignment the spatial stage uses), and runs the stage-level cross-view
consistency check.

Nothing is fabricated: a view whose depth cannot be aligned is listed
with the reason and left out of the check; the verdict names its unit
(SfM gauge) and never claims metric accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _intrinsics(cam: Any):
    """CameraIntrinsics from a pycolmap camera, or (None, reason) for an unsupported model."""
    from world_ir.camera import CameraIntrinsics

    model = str(cam.model.name)
    p = [float(v) for v in cam.params]
    w, h = int(cam.width), int(cam.height)
    if model == "SIMPLE_PINHOLE" and len(p) >= 3:
        return CameraIntrinsics(fx=p[0], fy=p[0], cx=p[1], cy=p[2], width=w, height=h), None
    if model in ("PINHOLE", "OPENCV") and len(p) >= 4:
        k1 = p[4] if model == "OPENCV" and len(p) >= 8 else 0.0
        k2 = p[5] if model == "OPENCV" and len(p) >= 8 else 0.0
        p1 = p[6] if model == "OPENCV" and len(p) >= 8 else 0.0
        p2 = p[7] if model == "OPENCV" and len(p) >= 8 else 0.0
        return CameraIntrinsics(fx=p[0], fy=p[1], cx=p[2], cy=p[3], width=w, height=h,
                                k1=k1, k2=k2, p1=p1, p2=p2), None
    if model == "SIMPLE_RADIAL" and len(p) >= 4:
        return CameraIntrinsics(fx=p[0], fy=p[0], cx=p[1], cy=p[2], width=w, height=h, k1=p[3]), None
    if model == "RADIAL" and len(p) >= 5:
        return CameraIntrinsics(fx=p[0], fy=p[0], cx=p[1], cy=p[2], width=w, height=h,
                                k1=p[3], k2=p[4]), None
    return None, f"camera model {model!r} is not supported by this script's intrinsics mapping"


def _camera(im: Any, cameras: dict) -> tuple[Any, str | None]:
    """PinholeCamera (camera-to-world) for one pycolmap image, or (None, reason)."""
    from world_ir.camera import CameraExtrinsics, PinholeCamera, Vec3, matrix_to_quat

    intr, reason = _intrinsics(cameras[im.camera_id])
    if intr is None:
        return None, reason
    pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    R_cw = np.asarray(pose.rotation.matrix(), float)
    t_cw = np.asarray(pose.translation, float)
    R_wc = R_cw.T
    centre = -R_wc @ t_cw
    quat = matrix_to_quat(R_wc)
    return PinholeCamera(
        intrinsics=intr,
        extrinsics=CameraExtrinsics(position=Vec3(float(centre[0]), float(centre[1]), float(centre[2])),
                                    rotation=quat),
    ), None


def _resize_depth(values: np.ndarray, width: int, height: int) -> np.ndarray:
    if values.shape == (height, width):
        return np.asarray(values, dtype=np.float32)
    from PIL import Image

    return np.asarray(
        Image.fromarray(np.asarray(values, dtype=np.float32), mode="F").resize((width, height), Image.BILINEAR),
        dtype=np.float32,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", default="C:/tmp/re_reg/ws_default/staging", help="directory with images/ and a sparse model")
    ap.add_argument("--sparse", default="sparse/0", help="sparse model path relative to --workspace")
    ap.add_argument("--out", default="docs/benchmarks/depth_consistency_south_building_25cam.json")
    ap.add_argument("--depth-cache", default="", help="directory to store/load per-image depth .npy files")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N registered images (0 = all)")
    ap.add_argument("--contradiction-threshold", type=float, default=0.10)
    args = ap.parse_args()

    import pycolmap

    from engine.multiengine.depth_scale_alignment import align_relative_depth_to_metric
    from evidence.session import EvidenceItem, EvidenceKind
    from perception.depth.depth_anything_backend import DepthAnythingV2Backend
    from reconstruction.image_names import evidence_id_of
    from reconstruction.stage_depth_consistency import measure_cross_view_depth_consistency

    ws = Path(args.workspace)
    sparse = ws / args.sparse
    images_dir = ws / "images"
    rec = pycolmap.Reconstruction(str(sparse))
    images = sorted(rec.images.values(), key=lambda im: im.name)
    if args.limit:
        images = images[: args.limit]
    print(f"{len(images)} registered images, {len(rec.points3D)} sparse points, {len(rec.cameras)} camera(s)")

    scene_points = [tuple(float(v) for v in p.xyz) for p in rec.points3D.values()]
    # Which views the sparse model actually OBSERVED each point in (used to keep
    # occluded views out of a pair); the pixel-only verdict is kept alongside.
    observers: list[list[str]] = []
    images_by_id = dict(rec.images.items())
    for p in rec.points3D.values():
        names = set()
        for element in getattr(p.track, "elements", []):
            image = images_by_id.get(element.image_id)
            if image is not None:
                names.add(evidence_id_of(image.name))
        observers.append(sorted(names))
    cache = Path(args.depth_cache) if args.depth_cache else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    views: list[dict[str, Any]] = []
    aligned: dict[str, np.ndarray] = {}
    cams: dict[str, Any] = {}
    timings: dict[str, float] = {}

    # depth estimation (one backend call over all images; skips are recorded by the backend)
    backend = DepthAnythingV2Backend()
    maps: dict[str, Any] = {}
    missing: list[str] = []
    t0 = time.time()
    for im in images:
        stem = evidence_id_of(im.name)
        npy = cache / f"{stem}.npy" if cache else None
        if npy is not None and npy.is_file():
            maps[stem] = np.load(npy)
        elif npy is None:
            pass
    to_estimate = [im for im in images if evidence_id_of(im.name) not in maps]
    if to_estimate:
        items = [EvidenceItem(id=evidence_id_of(im.name), kind=EvidenceKind.PHOTO,
                              source_uri=(images_dir / im.name).resolve().as_uri()) for im in to_estimate]
        produced = {m.evidence_id: m for m in backend.estimate_depth(items)}
        for im in to_estimate:
            stem = evidence_id_of(im.name)
            if stem not in produced:
                missing.append(stem)
                continue
            arr = np.asarray(produced[stem].values, dtype=np.float32)
            maps[stem] = arr
            if cache:
                np.save(cache / f"{stem}.npy", arr)
    timings["depth_s"] = round(time.time() - t0, 2)

    t1 = time.time()
    for im in images:
        stem = evidence_id_of(im.name)
        row: dict[str, Any] = {"source": im.name, "status": "unaligned"}
        if stem not in maps:
            row["reason"] = "no depth map produced"
            views.append(row)
            continue
        cam, reason = _camera(im, rec.cameras)
        if cam is None:
            row["reason"] = reason
            views.append(row)
            continue
        xy, xyz = [], []
        for p2d in im.points2D:
            if p2d.has_point3D():
                xy.append([float(p2d.xy[0]), float(p2d.xy[1])])
                xyz.append(tuple(float(v) for v in rec.points3D[p2d.point3D_id].xyz))
        if len(xy) < 30:
            row["reason"] = f"only {len(xy)} observed keypoints in the model (need >= 30 to align)"
            views.append(row)
            continue
        depth = _resize_depth(maps[stem], cam.intrinsics.width, cam.intrinsics.height)
        al = align_relative_depth_to_metric(depth, cam, xyz, xy, scale_source="colmap_observed_keypoints")
        row.update({
            "keypoints": len(xy),
            "is_aligned": bool(al.is_aligned),
            "scale": al.scale,
            "held_out_relative_rmse": al.held_out_relative_rmse,
            "inlier_count": al.inlier_count,
            "point_count": al.point_count,
        })
        if not al.is_aligned:
            row["reason"] = al.rejection_reason
            views.append(row)
            continue
        row["status"] = "aligned"
        aligned[stem] = np.asarray(al.aligned_depth_map, dtype=np.float32)
        cams[stem] = cam
        views.append(row)
    timings["align_s"] = round(time.time() - t1, 2)

    t2 = time.time()
    consistency = measure_cross_view_depth_consistency(
        aligned, cams, scene_points, contradiction_threshold=args.contradiction_threshold,
        observers=observers,
    )
    timings["consistency_model_coobserved_s"] = round(time.time() - t2, 2)
    t3 = time.time()
    pixel_space = measure_cross_view_depth_consistency(
        aligned, cams, scene_points, contradiction_threshold=args.contradiction_threshold,
    )
    timings["consistency_pixel_space_s"] = round(time.time() - t3, 2)

    payload = {
        "workspace": str(ws),
        "sparse_model": str(sparse),
        "registered_images": len(images),
        "sparse_points": len(scene_points),
        "depth_backend": backend.checkpoint,
        "depth_skips": getattr(backend, "skipped", []),
        "timings": timings,
        "views": views,
        "aligned_views": len(aligned),
        "consistency": consistency,
        # occlusion-blind reference: any view with a sample near the projected pixel joins the pair
        "consistency_pixel_space": pixel_space,
        "limits": [
            "`consistency` only pairs views whose sparse model observed the point (occlusion-aware); "
            "`consistency_pixel_space` is the stage's occlusion-blind default, where a contradiction can be an occluder",
            "depth maps are Depth Anything V2 relative inverse depth aligned per view to that view's own COLMAP keypoints; "
            "the alignment is an estimate with the held-out RMSE recorded per view",
            "the verdict is measured in the job's SfM gauge and is a cross-view AGREEMENT measure, not metric accuracy",
            "the reference for comparison is the run's own sparse model, so a systematic error shared by all views is invisible here",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({
        "aligned_views": len(aligned),
        "co_observed": {"status": consistency.get("status"), "pairs_checked": consistency.get("pairs_checked"),
                        "contradictions": consistency.get("contradiction_count"), "reason": consistency.get("reason")},
        "pixel_space": {"status": pixel_space.get("status"), "pairs_checked": pixel_space.get("pairs_checked"),
                        "contradictions": pixel_space.get("contradiction_count"), "reason": pixel_space.get("reason")},
    }, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
