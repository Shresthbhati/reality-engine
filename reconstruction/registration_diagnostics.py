"""Per-photograph registration diagnostics for an SfM (COLMAP text) model (program phase 2).

Why this module exists
  The pipeline reports only "25/32 cameras registered". That number says nothing about WHY a photograph is missing,
  which placed cameras are trustworthy, or which ones sit in the wrong place. This module measures every photograph
  from the model itself, so a weak placement is visible instead of silent:

    * registered or not (against the list of input photographs, not just the model's own images)
    * how many triangulated points it observes (support)
    * its reprojection residual, recomputed here from the model's 3D points and the photograph's own pose
    * how strongly it is tied to the rest of the model (covisibility), which is the failure mode a residual misses
    * a classification and, where one is measurable, a failure/reason string

Honesty rules
  * The reprojection residual is measured against the SAME pose bundle adjustment optimised. It is a real residual,
    but it is self-consistent: a camera can have 0.3 px and still sit in the wrong place. Covisibility and the
    covisibility-group check are what catch that case. The output says so; it does not call this "accuracy".
  * No ground truth is required and none is invented. Where a measurement is unavailable (no COLMAP database, so no
    verified-match counts) the field is omitted with a reason, not filled with a guess.
  * Thresholds are named constants with their provenance in the docstring; they are EXPERIMENTAL.

Complements ``reconstruction.diagnostics`` (which works on a ``ReconstructionResult`` in memory) and
``reconstruction.evaluation`` (which needs a reference model). This one works on the model files a capture leaves on
disk, so it can be run on any completed COLMAP run without reloading the pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from engine.capability.toggle import UnknownCapability
from engine.core.bundle_adjustment import camera_centre
from reconstruction.image_names import plain_name

#: A photograph observing fewer triangulated points than this was placed on thin evidence. Mirrors COLMAP's own
#: absolute-pose minimum (30 inliers) and ``reconstruction.diagnostics.WEAK_OBSERVATIONS``.
WEAK_OBSERVATIONS = 30
#: Below this the placement is reported as an error, not a warning.
VERY_WEAK_OBSERVATIONS = 15
#: A reprojection residual at or below this many pixels counts as an inlier of the photograph's own pose.
#: 4 px is COLMAP's default RANSAC inlier threshold for the same images; kept explicit rather than hidden.
RANSAC_PIXEL_TOLERANCE = 4.0
#: Two cameras are "tied" when they share this many triangulated points; see reconstruction.diagnostics for the
#: measurement that produced the value (three cameras sharing 55-72 points with each other and <=11 with the rest
#: were placed 104-129 deg wrong while looking healthy by every per-camera measure).
BRIDGE_MIN_SHARED_POINTS = 30

#: Degeneracy detection thresholds (EXPERIMENTAL, model/gauge units).
#: s0>=s1>=s2 are the PCA singular values of the centred registered camera-centre cloud.
DEGENERACY_MIN_CAMERAS = 3  # fewer than 3 centres cannot define a plane
DEGENERACY_COLLINEAR_TOL = 1e-3  # s1/s0 <= this -> centres lie on a line
DEGENERACY_COPLANAR_TOL = 1e-3  # s2/s0 <= this -> centres lie on a plane
DEGENERACY_COINCIDENT_ABS = 1e-9  # s0 <= this -> all centres coincide (pure rotation)

#: Capability id gating the degeneracy diagnostic (A1 capability toggle, engine/capability/toggle.py).
CAP_CAMERA_DEGENERACY = "CAP_CAMERA_DEGENERACY"

STATUS_REGISTERED = "registered"
STATUS_WEAK = "registered_weak"
STATUS_THIN = "registered_thin_evidence"
STATUS_UNREGISTERED = "unregistered"


def _qvec_to_rotmat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class ColmapCamera:
    """One COLMAP camera: model, image size and its parameters (no interpretation beyond what the model uses)."""

    def __init__(
        self, camera_id: int, model: str, width: int, height: int, params: Sequence[float]
    ):
        self.camera_id = camera_id
        self.model = model
        self.width = width
        self.height = height
        self.params = [float(p) for p in params]

    def project(self, xyz_cam: np.ndarray) -> tuple[float, float] | None:
        """Project camera-frame points to pixels for the models this repo's COLMAP runs actually emit.

        Supports SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL (all that COLMAP's default reconstruction of the
        South Building capture uses, plus the plain pinholes used by synthetic fixtures). An unsupported model
        returns None so the caller can report the residual as unavailable instead of computing a wrong number.
        """
        p = self.params
        k2 = 0.0
        if self.model == "SIMPLE_PINHOLE" and len(p) >= 3:
            f, cx, cy, k = p[0], p[1], p[2], 0.0
            fx = fy = f
        elif self.model == "PINHOLE" and len(p) >= 4:
            fx, fy, cx, cy, k = p[0], p[1], p[2], p[3], 0.0
        elif self.model == "SIMPLE_RADIAL" and len(p) >= 4:
            f, cx, cy, k = p[0], p[1], p[2], p[3]
            fx = fy = f
        elif self.model == "RADIAL" and len(p) >= 5:
            f, cx, cy, k, k2 = p[0], p[1], p[2], p[3], p[4]
            fx = fy = f
        else:
            return None
        z = float(xyz_cam[2])
        if not math.isfinite(z) or z <= 1e-9:  # behind the camera: never a valid observation
            return None
        xn, yn = float(xyz_cam[0]) / z, float(xyz_cam[1]) / z
        r2 = xn * xn + yn * yn
        d = 1.0 + k * r2 + k2 * r2 * r2
        return fx * xn * d + cx, fy * yn * d + cy


class ColmapModel:
    """A COLMAP text model, parsed for measurement (poses stay in COLMAP's world->camera convention)."""

    def __init__(
        self, cameras: dict[int, ColmapCamera], images: list[dict], points: dict[int, dict]
    ):
        self.cameras = cameras
        self.images = (
            images  # [{image_id, name, camera_id, qvec, tvec, points2d: [(x, y, point3d_id)]}]
        )
        self.points = (
            points  # {point3d_id: {"xyz": (3,), "error": float, "track": [(image_id, idx)]}}
        )

    # ------------------------------------------------------------------ construction
    @classmethod
    def read(cls, model_dir: Path | str) -> ColmapModel:
        d = Path(model_dir)
        cameras: dict[int, ColmapCamera] = {}
        for line in (d / "cameras.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split()
            cameras[int(f[0])] = ColmapCamera(int(f[0]), f[1], int(f[2]), int(f[3]), f[4:])

        lines = [
            ln
            for ln in (d / "images.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        images: list[dict] = []
        for i in range(0, len(lines), 2):
            f = lines[i].split()
            obs: list[tuple[float, float, int]] = []
            if i + 1 < len(lines):
                pts = lines[i + 1].split()
                for j in range(0, len(pts) - 2, 3):
                    obs.append((float(pts[j]), float(pts[j + 1]), int(pts[j + 2])))
            images.append(
                {
                    "image_id": int(f[0]),
                    "qvec": tuple(float(x) for x in f[1:5]),
                    "tvec": tuple(float(x) for x in f[5:8]),
                    "camera_id": int(f[8]),
                    "name": plain_name(" ".join(f[9:])),
                    "points2d": obs,
                }
            )

        points: dict[int, dict] = {}
        for line in (d / "points3D.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split()
            track = [(int(f[k]), int(f[k + 1])) for k in range(8, len(f) - 1, 2)]
            points[int(f[0])] = {
                "xyz": (float(f[1]), float(f[2]), float(f[3])),
                "error": float(f[7]),
                "track": track,
            }
        return cls(cameras, images, points)

    # ------------------------------------------------------------------ measurement
    def residuals(self) -> dict[int, dict]:
        """{image_id: {n_observations, n_points, residuals_px, median_px, p90_px, inlier_fraction}}.

        Recomputed from the model's own 3D points and each photograph's own pose. Cameras whose model this parser
        does not support get ``median_px=None`` with ``unsupported_camera_model`` set: the residual is then
        unavailable, not guessed.
        """
        out: dict[int, dict] = {}
        xyz = {pid: np.array(v["xyz"], float) for pid, v in self.points.items()}
        for im in self.images:
            cam = self.cameras.get(im["camera_id"])
            R = _qvec_to_rotmat(im["qvec"])
            t = np.array(im["tvec"], float)
            res: list[float] = []
            supported = cam is not None and cam.project(np.array([0.0, 0.0, 1.0])) is not None
            for u, v, pid in im["points2d"]:
                if pid < 0 or pid not in xyz or not supported:
                    continue
                x_cam = R @ xyz[pid] + t
                uv = cam.project(x_cam)
                if uv is None:
                    continue
                res.append(math.hypot(u - uv[0], v - uv[1]))
            rec = {
                "n_observations": len(im["points2d"]),
                "n_points": sum(1 for (_u, _v, pid) in im["points2d"] if pid in xyz),
                "residuals_px": res,
                "median_px": round(float(np.median(res)), 4) if res else None,
                "p90_px": round(float(np.percentile(res, 90)), 4) if res else None,
                "inlier_fraction": (
                    round(float(np.mean(np.asarray(res) <= RANSAC_PIXEL_TOLERANCE)), 4)
                    if res
                    else None
                ),
            }
            if not supported:
                rec["unsupported_camera_model"] = cam.model if cam else "missing"
            out[im["image_id"]] = rec
        return out

    def shared_point_counts(self) -> dict[tuple[int, int], int]:
        """{(image_a, image_b): number of 3D points both observe}, cameras in image_id order.

        A track can name an image the mapper later removed; such an id has no pose, so it is excluded here rather than
        creating a covisibility edge to a camera that does not exist.
        """
        known = {im["image_id"] for im in self.images}
        shared: dict[tuple[int, int], int] = {}
        for v in self.points.values():
            ids = sorted({iid for iid, _idx in v["track"] if iid in known})
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    key = (ids[i], ids[j])
                    shared[key] = shared.get(key, 0) + 1
        return shared

    def covisibility_groups(self, min_shared: int = BRIDGE_MIN_SHARED_POINTS) -> list[dict]:
        """Camera groups tied to the largest group by fewer than ``min_shared`` shared points per pair.

        Same union-find definition as ``reconstruction.diagnostics.bridged_groups``, measured on the model's tracks.
        Every group except the largest is returned with its internal and external tie strength.
        """
        ids = sorted(im["image_id"] for im in self.images)
        shared = self.shared_point_counts()
        parent = {i: i for i in ids}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (a, b), n in shared.items():
            if n >= min_shared:
                parent[find(a)] = find(b)
        groups: dict[int, list[int]] = {}
        for i in ids:
            groups.setdefault(find(i), []).append(i)
        ordered = sorted(groups.values(), key=lambda g: (-len(g), g))
        out = []
        for g in ordered[1:]:
            if len(g) < 2:
                continue
            gs = set(g)
            inside = [n for (a, b), n in shared.items() if a in gs and b in gs]
            outside = [n for (a, b), n in shared.items() if (a in gs) != (b in gs)]
            out.append(
                {
                    "image_ids": g,
                    "internal_max_shared": max(inside) if inside else 0,
                    "to_rest_max_shared": max(outside) if outside else 0,
                }
            )
        return out


def classify(n_points: int, median_px: float | None, bridged: bool) -> tuple[str, list[str]]:
    """(status, reasons) for one registered photograph. Reasons name the measurement, never a guess."""
    reasons: list[str] = []
    if n_points < VERY_WEAK_OBSERVATIONS:
        status = STATUS_THIN
        reasons.append(
            f"only {n_points} triangulated points observe it (min for a strong placement: "
            f"{WEAK_OBSERVATIONS})"
        )
    elif bridged or n_points < WEAK_OBSERVATIONS:
        status = STATUS_WEAK
        if bridged:
            reasons.append(
                "it is tied to the rest of the model by fewer shared points than the bridging threshold; "
                "its place in the model is unverified"
            )
        if n_points < WEAK_OBSERVATIONS:
            reasons.append(
                f"only {n_points} triangulated points observe it (min: {WEAK_OBSERVATIONS})"
            )
    else:
        status = STATUS_REGISTERED
    if median_px is not None and median_px > RANSAC_PIXEL_TOLERANCE:
        reasons.append(
            f"median reprojection residual {median_px:.2f} px is above the "
            f"{RANSAC_PIXEL_TOLERANCE:.0f} px tolerance"
        )
        if status == STATUS_REGISTERED:
            status = STATUS_WEAK
    return status, reasons


def measure(
    model: ColmapModel, input_names: Sequence[str] | None = None, database: Path | str | None = None
) -> dict:
    """Full per-photograph report for one model. JSON-serialisable.

    ``input_names`` is the list of photographs that were OFFERED to SfM; without it, photographs missing from the
    model cannot be reported (the model does not know what it never saw). ``database`` is COLMAP's ``database.db``
    of the same run; when given, verified two-view geometry is reported per photograph. Without it those fields are
    absent and the reason is stated.
    """
    residuals = model.residuals()
    by_id = {im["image_id"]: im for im in model.images}
    name_of = {im["image_id"]: im["name"] for im in model.images}
    groups = model.covisibility_groups()
    bridged = {i for g in groups for i in g["image_ids"]}
    shared = model.shared_point_counts()

    matched_verified = None
    if database is not None:
        matched_verified = _verified_pairs(Path(database), name_of)

    photos: list[dict] = []
    for iid, im in by_id.items():
        r = residuals[iid]
        status, reasons = classify(r["n_points"], r["median_px"], iid in bridged)
        partners = sorted(
            ((n, name_of[a if b == iid else b]) for (a, b), n in shared.items() if iid in (a, b)),
            reverse=True,
        )
        rec = {
            "image_id": iid,
            "image": im["name"],
            "status": status,
            "observations": r["n_observations"],
            "triangulated_points": r["n_points"],
            "median_reprojection_px": r["median_px"],
            "p90_reprojection_px": r["p90_px"],
            "inlier_fraction_at_4px": r["inlier_fraction"],
            "strongest_partner": partners[0][1] if partners else None,
            "strongest_partner_shared_points": partners[0][0] if partners else None,
            "reasons": reasons,
        }
        if "unsupported_camera_model" in r:
            rec["residual_unavailable"] = (
                f"camera model {r['unsupported_camera_model']} is not supported here"
            )
        if matched_verified is not None:
            v = matched_verified.get(im["name"], {})
            rec["verified_pairs"] = v.get("pairs")
            rec["verified_inliers_total"] = v.get("inliers")
        photos.append(rec)

    placed = {p["image"] for p in photos}
    unregistered: list[dict] = []
    if input_names:
        for n in input_names:
            if n in placed:
                continue
            entry = {
                "image": n,
                "status": STATUS_UNREGISTERED,
                "reason": "the mapper did not place this photograph in the model",
            }
            if matched_verified is not None:
                v = matched_verified.get(n, {})
                entry["verified_pairs"] = v.get("pairs", 0)
                entry["registered_partners_with_ge_15_inliers"] = v.get(
                    "registered_partners_ge_15", 0
                )
                entry["top_verified_partners"] = [
                    {"image": p, "inliers": n} for p, n in (v.get("partners") or [])[:5]
                ]
                entry["reason"] += (
                    f"; {v.get('pairs', 0)} verified match pair(s) found, "
                    f"{v.get('registered_partners_ge_15', 0)} to a placed photograph"
                )
            else:
                entry["match_evidence"] = (
                    "unavailable: no COLMAP database given, so verified-match counts were not read"
                )
            unregistered.append(entry)

    med = [p["median_reprojection_px"] for p in photos if p["median_reprojection_px"] is not None]
    n_input = len(input_names) if input_names else len(photos)
    summary = {
        "input": n_input,
        "registered": len(photos),
        "unregistered": len(unregistered),
        "registration_fraction": round(len(photos) / n_input, 3) if n_input else None,
        "points": len(model.points),
        "median_observations_per_camera": (
            float(np.median([p["observations"] for p in photos])) if photos else None
        ),
        "median_reprojection_px": round(float(np.median(med)), 4) if med else None,
        "cameras_registered": sum(p["status"] == STATUS_REGISTERED for p in photos),
        "cameras_weak": sum(p["status"] == STATUS_WEAK for p in photos),
        "cameras_thin_evidence": sum(p["status"] == STATUS_THIN for p in photos),
        "weakly_bridged_groups": len(groups),
    }
    return {
        "summary": summary,
        "photos": sorted(photos, key=lambda p: p["image"]),
        "unregistered": unregistered,
        "weakly_bridged_groups": [
            {
                "images": [name_of[i] for i in g["image_ids"]],
                "internal_max_shared": g["internal_max_shared"],
                "to_rest_max_shared": g["to_rest_max_shared"],
            }
            for g in groups
        ],
        "thresholds": {
            "weak_observations": WEAK_OBSERVATIONS,
            "very_weak_observations": VERY_WEAK_OBSERVATIONS,
            "ransac_px": RANSAC_PIXEL_TOLERANCE,
            "bridge_min_shared_points": BRIDGE_MIN_SHARED_POINTS,
        },
        "notes": [
            "Reprojection residuals are measured with each photograph's own pose, the same pose bundle adjustment "
            "optimised: they show internal consistency, not accuracy. A camera can be near-zero and still misplaced; "
            "the covisibility groups are what catch that case.",
            "No ground truth is used or needed. Nothing here is an accuracy claim.",
        ],
    }


def _verified_pairs(db_path: Path, name_of: dict[int, str]) -> dict[str, dict]:
    """{image_name: {pairs, inliers, registered_partners_ge_15, partners: [(name, inliers)]}} from COLMAP's database.

    Reads ``two_view_geometries`` (verified pairs only). A pair with 0 rows is a pair checked and rejected, and is
    counted as a verified pair of 0 inliers only insofar as the row exists; the inlier count is what matters.
    """
    import sqlite3

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        img = {i: plain_name(n) for i, n in con.execute("select image_id, name from images")}
        # Only names the mapper actually placed count as "registered" partners. A database
        # neighbour that was never placed must not be counted as a placed photograph.
        placed = set(name_of.values())
        per: dict[str, dict] = {}
        for pid, rows in con.execute("select pair_id, rows from two_view_geometries"):
            lo, hi = divmod(pid, 2147483647)
            if lo not in img or hi not in img:
                continue
            n_lo, n_hi = name_of.get(lo, img[lo]), name_of.get(hi, img[hi])
            for me, other, n in ((n_lo, n_hi, rows), (n_hi, n_lo, rows)):
                rec = per.setdefault(me, {"pairs": 0, "inliers": 0, "partners": []})
                rec["pairs"] += 1
                rec["inliers"] += int(n or 0)
                if n:
                    rec["partners"].append((other, int(n)))
        for rec in per.values():
            rec["partners"].sort(key=lambda x: -x[1])
            rec["registered_partners_ge_15"] = sum(
                1 for n, v in rec["partners"] if v >= 15 and n in placed
            )
        return per
    finally:
        con.close()


# -----------------------------------------------------------------------------------------------
# Degenerate camera-configuration detector (B1-S1, option a)
#
# Measures the PCA singular values of the registered camera-centre cloud and classifies the
# geometry as coincident / collinear / coplanar. A degenerate configuration means the SfM gauge
# -- and often scale or translation -- is weakly constrained by geometry alone, a failure mode
# that near-zero reprojection residuals cannot see. Computed from the model alone: no COLMAP
# re-run, GPU-free, CPU only.


def _centres_for(model: ColmapModel, image_ids) -> np.ndarray:
    """Camera centres (world) for the given image ids, COLMAP world->camera convention."""
    out = []
    pose_by_id = {im["image_id"]: im for im in model.images}
    for iid in image_ids:
        im = pose_by_id[iid]
        out.append(camera_centre(_qvec_to_rotmat(im["qvec"]), np.array(im["tvec"], float)))
    return np.array(out, float)


def _degeneracy_of_centres(centres: np.ndarray) -> dict:
    """Singular values + indicators for one centre cloud. ``centres`` is (N,3) model units."""
    c = centres - centres.mean(axis=0)
    sv = np.linalg.svd(c, compute_uv=False)
    s0, s1, s2 = (float(v) for v in sv)
    coincident = s0 <= DEGENERACY_COINCIDENT_ABS
    if coincident:
        return {
            "singular_values": [s0, s1, s2],
            "extent": s0,
            "degeneracy_score": None,
            "indicators": {"coincident": True, "collinear": True, "coplanar": True},
            "refused": True,
            "reason": "all camera centres coincide; translation and scale unobservable (pure rotation)",
        }
    score = min(1.0, max(0.0, 1.0 - s2 / s0))
    return {
        "singular_values": [s0, s1, s2],
        "extent": s0,
        "degeneracy_score": round(score, 6),
        "indicators": {
            "coincident": False,
            "collinear": bool(s1 <= DEGENERACY_COLLINEAR_TOL * s0),
            "coplanar": bool(s2 <= DEGENERACY_COPLANAR_TOL * s0),
        },
        "refused": False,
        "reason": None,
    }


def camera_degeneracy(
    model: ColmapModel, *, toggle=None, capability_id: str = CAP_CAMERA_DEGENERACY
) -> dict:
    """Degeneracy of the registered camera-centre configuration (CPU only, no COLMAP re-run).

    Computes the PCA singular values s0>=s1>=s2 of the centred camera-centre cloud and classifies
    the geometry: coincident (all centres equal), collinear (on a line), coplanar (on a plane). A
    degenerate configuration means the SfM gauge -- and often scale or translation -- is weakly
    constrained by geometry alone, a failure mode that near-zero reprojection residuals cannot see.

    Honesty rules:
      * Refuses (never guesses) when fewer than DEGENERACY_MIN_CAMERAS cameras are registered, or
        when all centres coincide (pure-rotation capture).
      * Reports a unitless degeneracy score in [0,1] (1 = flat/degenerate, 0 = well spread) plus
        boolean indicators; all spatial numbers are in model/gauge units, never metres.
      * Per-covisibility-group scores are reported so a weakly tied subgroup is visible.
      * Gated behind ``capability_id`` when a ``toggle`` is supplied: a disabled capability returns
        status ``skipped`` and does not compute; an undeclared capability computes (default enabled).
    """
    # --- capability gate -----------------------------------------------------------
    if toggle is not None:
        try:
            enabled = toggle.is_enabled(capability_id)
        except UnknownCapability:
            enabled = True  # not declared: default enabled
        if not enabled:
            return {
                "capability": capability_id,
                "status": "skipped",
                "reason": f"capability {capability_id!r} is disabled",
                "n_cameras": len(model.images),
                "n_points": len(model.points),
            }

    n = len(model.images)
    if n < DEGENERACY_MIN_CAMERAS:
        return {
            "capability": capability_id,
            "status": "refused",
            "reason": (
                f"only {n} registered camera(s); need >= {DEGENERACY_MIN_CAMERAS} to define a plane"
            ),
            "n_cameras": n,
            "n_points": len(model.points),
        }

    centres = _centres_for(model, [im["image_id"] for im in model.images])
    all_report = _degeneracy_of_centres(centres)
    if all_report["refused"]:
        return {
            "capability": capability_id,
            "status": "refused",
            "reason": all_report["reason"],
            "n_cameras": n,
            "n_points": len(model.points),
            "singular_values": all_report["singular_values"],
            "extent": all_report["extent"],
            "degeneracy_score": None,
            "indicators": all_report["indicators"],
            "gauge_violations": 0,
            "groups": [],
            "thresholds": _degeneracy_thresholds(),
        }

    name_of = {im["image_id"]: im["name"] for im in model.images}
    groups = model.covisibility_groups()
    group_reports = []
    for g in groups:
        gids = g["image_ids"]
        if len(gids) < DEGENERACY_MIN_CAMERAS:
            group_reports.append(
                {
                    "images": [name_of[i] for i in gids],
                    "n_cameras": len(gids),
                    "status": "refused",
                    "reason": f"only {len(gids)} camera(s) in group; cannot define a plane",
                }
            )
            continue
        gcentres = _centres_for(model, gids)
        greport = _degeneracy_of_centres(gcentres)
        group_reports.append(
            {
                "images": [name_of[i] for i in gids],
                "n_cameras": len(gids),
                "status": "refused" if greport["refused"] else "measured",
                "reason": greport["reason"],
                "singular_values": greport["singular_values"],
                "extent": greport["extent"],
                "degeneracy_score": greport["degeneracy_score"],
                "indicators": greport["indicators"],
            }
        )

    gauge_violations = len(groups)
    return {
        "capability": capability_id,
        "status": "measured",
        "reason": None,
        "n_cameras": n,
        "n_points": len(model.points),
        "centres_model_units": centres.tolist(),
        "singular_values": all_report["singular_values"],
        "extent": all_report["extent"],
        "degeneracy_score": all_report["degeneracy_score"],
        "indicators": all_report["indicators"],
        "gauge_violations": gauge_violations,
        "groups": group_reports,
        "thresholds": _degeneracy_thresholds(),
        "notes": [
            "Singular values and extent are in model/gauge units, never metres.",
            "Degeneracy score is unitless: 1 = flat/degenerate configuration, 0 = well spread.",
            "A coincident or collinear centre cloud makes the SfM gauge (and scale) weakly "
            "constrained by geometry alone; low reprojection residuals cannot detect this.",
            "No COLMAP re-run, no ground truth, no GPU inference required.",
        ],
    }


def _degeneracy_thresholds() -> dict:
    return {
        "min_cameras": DEGENERACY_MIN_CAMERAS,
        "collinear_tol": DEGENERACY_COLLINEAR_TOL,
        "coplanar_tol": DEGENERACY_COPLANAR_TOL,
        "coincident_abs": DEGENERACY_COINCIDENT_ABS,
    }
