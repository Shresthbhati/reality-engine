"""Degenerate camera-configuration detector (B1-S1, option a).

CPU-only, no COLMAP re-run. Covers:
  * synthetic fixtures: collinear, coplanar (non-collinear), coincident, <3 cameras,
    well-spread 3D
  * toggle gating (disabled -> skipped, undeclared -> computed)
  * South Building committed sparse model: baseline reproduction + degeneracy metrics

All geometry numbers are in SfM model/gauge units, never metres. Reprojection residuals
are internal consistency, not accuracy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from engine.capability.toggle import CapabilityToggleSystem
from reconstruction.registration_diagnostics import (
    CAP_CAMERA_DEGENERACY,
    STATUS_REGISTERED,
    ColmapModel,
    camera_degeneracy,
    measure,
)

pytestmark = [pytest.mark.requires("dataset:south_building")]

W, H = 640, 480
F, CX, CY = 500.0, 320.0, 240.0


def _pose(centre):
    """COLMAP world->camera pose, R=I, camera looks along +Z; centre = -t."""
    return (1.0, 0.0, 0.0, 0.0), tuple(-float(v) for v in centre)


def _project(xyz, centre):
    """SIMPLE_PINHOLE projection of one world point, R=I, centre=-t."""
    x, y, z = (float(v) for v in xyz)
    cx, cy, cz = (float(v) for v in centre)
    xc, yc, zc = x - cx, y - cy, z - cz
    if zc <= 1e-6:
        return CX, CY
    return F * xc / zc + CX, F * yc / zc + CY


def _write_model(root: Path, cameras, points):
    """cameras: [(name, centre)], points: [(xyz, track_names)].
    Every track camera observes the point at its exact projection (consistent model).
    Writes COLMAP text format: pose line, then observations line, per image."""
    root.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Camera list",
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"1 SIMPLE_PINHOLE {W} {H} {F:g} {CX:g} {CY:g}",
    ]
    (root / "cameras.txt").write_text("\n".join(lines) + "\n")

    # Ensure every image has at least one observation so the pose/obs line pairing survives.
    if not points:
        points = [((0.0, 0.0, 5.0), [name for name, _ in cameras])]

    img_lines = []
    obs_lines = []
    for i, (name, centre) in enumerate(cameras):
        q, t = _pose(centre)
        img_lines.append(
            f"{i + 1} "
            + " ".join(f"{v:.10g}" for v in q)
            + " "
            + " ".join(f"{v:.10g}" for v in t)
            + f" 1 {name}"
        )
        obs_lines.append("")

    for pid, (xyz, track_names) in enumerate(points, start=1):
        x, y, z = (float(v) for v in xyz)
        for i, (name, centre) in enumerate(cameras):
            if name in track_names:
                u, v = _project(xyz, centre)
                obs_lines[i] += f" {u:.3f} {v:.3f} {pid}"

    out = []
    for pose, obs in zip(img_lines, obs_lines):
        out.append(pose)
        out.append(obs)
    (root / "images.txt").write_text("\n".join(out) + "\n")

    lines = ["# 3D point list", "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for pid, (xyz, track_names) in enumerate(points, start=1):
        x, y, z = (float(v) for v in xyz)
        track = []
        for i, (name, centre) in enumerate(cameras):
            if name in track_names:
                track.append((i + 1, 0))
        lines.append(
            f"{pid} "
            + " ".join(f"{v:.10g}" for v in (x, y, z))
            + " 128 128 128 0.0 "
            + " ".join(f"{i} {k}" for i, k in track)
        )
    (root / "points3D.txt").write_text("\n".join(lines) + "\n")
    return root


def _track_lengths(model):
    return sorted(len(v["track"]) for v in model.points.values())


def _triangulation_angles_deg(model):
    """Max pairwise viewing-ray angle per 3D point observed by >= 2 cameras."""
    centre_by_id = {im["image_id"]: im for im in model.images}
    angles = []
    xyz_by_id = {pid: np.array(v["xyz"], float) for pid, v in model.points.items()}
    for pid, v in model.points.items():
        ids = sorted({iid for iid, _ in v["track"] if iid in centre_by_id})
        if len(ids) < 2:
            continue
        P = xyz_by_id[pid]
        rays = []
        for iid in ids:
            im = centre_by_id[iid]
            C = -np.array(im["tvec"], float)  # R=I -> centre=-t
            r = P - C
            n = float(np.linalg.norm(r))
            rays.append(r / n if n > 1e-12 else None)
        best = 0.0
        for a in range(len(rays)):
            for b in range(a + 1, len(rays)):
                if rays[a] is not None and rays[b] is not None:
                    cosang = float(np.clip(np.dot(rays[a], rays[b]), -1.0, 1.0))
                    best = max(best, math.degrees(math.acos(cosang)))
        angles.append(best)
    return sorted(angles)


# ---------------------------------------------------------------- synthetic fixtures


def test_collinear_centres_flagged_coplanar(tmp_path):
    """Centres on a line -> collinear True (and coplanar True, a line is degenerate planar)."""
    cams = [(f"c{i}.jpg", (float(i), 0.0, 3.0)) for i in range(5)]
    pts = [((2.0, 0.0, 5.0), [c[0] for c in cams]), ((2.0, 1.0, 5.0), [c[0] for c in cams])]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, pts))
    rep = camera_degeneracy(m)
    assert rep["status"] == "measured", rep
    assert rep["indicators"]["collinear"] is True
    assert rep["indicators"]["coplanar"] is True
    assert rep["degeneracy_score"] is not None and rep["degeneracy_score"] > 0.9
    assert rep["gauge_violations"] == 0


def test_coplanar_non_collinear_centres_flagged(tmp_path):
    """Centres on a plane (z=0) forming a rectangle -> coplanar True, collinear False."""
    cams = [
        ("a.jpg", (0.0, 0.0, 0.0)),
        ("b.jpg", (4.0, 0.0, 0.0)),
        ("c.jpg", (0.0, 4.0, 0.0)),
        ("d.jpg", (4.0, 4.0, 0.0)),
    ]
    pts = [((2.0, 2.0, 5.0), [c[0] for c in cams])]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, pts))
    rep = camera_degeneracy(m)
    assert rep["status"] == "measured", rep
    assert rep["indicators"]["coplanar"] is True
    assert rep["indicators"]["collinear"] is False
    assert rep["degeneracy_score"] is not None and rep["degeneracy_score"] > 0.9


def test_well_spread_3d_centres_not_degenerate(tmp_path):
    """Tetrahedral centre spread -> low degeneracy score, all indicators False."""
    cams = [
        ("a.jpg", (0.0, 0.0, 0.0)),
        ("b.jpg", (4.0, 0.0, 0.0)),
        ("c.jpg", (0.0, 4.0, 0.0)),
        ("d.jpg", (0.0, 0.0, 4.0)),
    ]
    pts = [((1.0, 1.0, 1.0), [c[0] for c in cams])]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, pts))
    rep = camera_degeneracy(m)
    assert rep["status"] == "measured", rep
    assert rep["indicators"]["collinear"] is False
    assert rep["indicators"]["coplanar"] is False
    assert rep["indicators"]["coincident"] is False
    assert rep["degeneracy_score"] is not None and rep["degeneracy_score"] < 0.8


def test_coincident_centres_refused(tmp_path):
    """All centres equal -> refused (pure rotation, translation+scale unobservable)."""
    cams = [("a.jpg", (0.0, 0.0, 3.0)), ("b.jpg", (0.0, 0.0, 3.0)), ("c.jpg", (0.0, 0.0, 3.0))]
    pts = [((0.0, 0.0, 5.0), [c[0] for c in cams])]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, pts))
    rep = camera_degeneracy(m)
    assert rep["status"] == "refused", rep
    assert "coincide" in rep["reason"]
    assert rep.get("degeneracy_score") is None


def test_fewer_than_three_cameras_refused(tmp_path):
    """<3 cameras cannot define a plane -> refused."""
    cams = [("a.jpg", (0.0, 0.0, 3.0)), ("b.jpg", (2.0, 0.0, 3.0))]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, []))
    rep = camera_degeneracy(m)
    assert rep["status"] == "refused", rep
    assert rep.get("degeneracy_score") is None


def test_toggle_disabled_skips(tmp_path):
    """A disabled capability returns skipped and does not compute."""
    cams = [
        ("a.jpg", (0.0, 0.0, 0.0)),
        ("b.jpg", (4.0, 0.0, 0.0)),
        ("c.jpg", (0.0, 4.0, 0.0)),
        ("d.jpg", (4.0, 4.0, 0.0)),
    ]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, []))
    toggle = CapabilityToggleSystem()
    toggle.declare_capability(CAP_CAMERA_DEGENERACY)
    toggle.disable(CAP_CAMERA_DEGENERACY)
    rep = camera_degeneracy(m, toggle=toggle)
    assert rep["status"] == "skipped", rep
    assert rep.get("degeneracy_score") is None


def test_toggle_undeclared_computes(tmp_path):
    """An undeclared capability defaults to enabled and computes."""
    cams = [
        ("a.jpg", (0.0, 0.0, 0.0)),
        ("b.jpg", (4.0, 0.0, 0.0)),
        ("c.jpg", (0.0, 4.0, 0.0)),
        ("d.jpg", (4.0, 4.0, 0.0)),
    ]
    m = ColmapModel.read(_write_model(tmp_path / "m", cams, []))
    rep = camera_degeneracy(m)  # no toggle
    assert rep["status"] == "measured", rep


# ---------------------------------------------------------------- South Building baseline


def test_south_building_baseline_and_degeneracy_metrics(tmp_path):
    """Reproduce the committed South Building baseline and report all metrics."""
    sparse = Path("datasets/south_building/sparse")
    assert (sparse / "images.txt").exists(), "committed South Building sparse model missing"
    m = ColmapModel.read(sparse)
    rep = measure(m, None)

    s = rep["summary"]
    assert s["input"] == 32 and s["registered"] == 32 and s["unregistered"] == 0
    assert s["registration_fraction"] == 1.0
    assert s["points"] == 49608
    assert s["median_reprojection_px"] == 0.433
    assert s["cameras_registered"] == 32
    assert s["cameras_weak"] == 0
    assert s["cameras_thin_evidence"] == 0
    assert s["weakly_bridged_groups"] == 0
    assert all(p["status"] == STATUS_REGISTERED for p in rep["photos"])
    assert rep["weakly_bridged_groups"] == []

    med = [
        p["median_reprojection_px"]
        for p in rep["photos"]
        if p["median_reprojection_px"] is not None
    ]
    p90 = float(np.percentile(med, 90))
    track_lengths = _track_lengths(m)
    tri_angles = _triangulation_angles_deg(m)

    deg = camera_degeneracy(m)
    assert deg["status"] == "measured", deg
    assert deg["n_cameras"] == 32 and deg["n_points"] == 49608
    assert deg["gauge_violations"] == 0
    assert deg["indicators"]["coincident"] is False
    assert deg["indicators"]["collinear"] is False
    assert deg["degeneracy_score"] is not None

    baseline = {
        "summary": s,
        "reprojection": {"median_px": s["median_reprojection_px"], "p90_px": round(p90, 4)},
        "track_length": {
            "median": float(np.median(track_lengths)),
            "mean": round(float(np.mean(track_lengths)), 2),
            "min": int(min(track_lengths)),
            "max": int(max(track_lengths)),
        },
        "triangulation_angle_deg": {
            "median": round(float(np.median(tri_angles)), 3),
            "p10": round(float(np.percentile(tri_angles, 10)), 3),
        },
        "degeneracy": {
            "singular_values": deg["singular_values"],
            "extent": round(deg["extent"], 4),
            "degeneracy_score": deg["degeneracy_score"],
            "indicators": deg["indicators"],
            "gauge_violations": deg["gauge_violations"],
        },
    }
    (tmp_path / "baseline_registration_diagnostics.json").write_text(
        json.dumps(baseline, indent=2), encoding="utf-8"
    )
    assert True  # metrics computed and asserted above
