#!/usr/bin/env python3
"""Real-image multi-engine run: per-engine measurements, world lineage, reload proof.

What this script does, in order, on a REAL photograph capture only:

  Stage 1  (Day 4 geometry)
      Builds a reproducible pair set (strides 1-4 by default: overlap falls with stride,
      no ground truth is used to choose pairs), then runs the matching engines
      (SIFT, LightGlue-ALIKED) through the MultiEngineOrchestrator with the camera
      intrinsics. Every pair is geometrically verified (fundamental matrix -> RANSAC
      inliers -> Sampson residuals -> essential matrix -> relative pose). The camera
      connectivity graph, its components, weak cameras and triangle cycle
      consistency are derived from the VERIFIED pairs. The reference COLMAP model's
      co-visibility is used afterwards only to score the pair graph.

  Stage 2  (production path)
      Runs the real evidence-world job (``apps.api.evidence_world_stage.run_for_job``)
      on the same images. That path runs the perception flow, then the multi-engine
      pass over EVERY registered engine, imports the engine evidence into the run's
      canonical Evidence Matrix, and persists the WorldIR version with the evidence
      lineage in its metadata.

  Stage 3  (fresh-process reload)
      A NEW python process opens the WorldStore, verifies the version, loads it, and
      compares ``world.metadata["multi_engine_evidence"]`` with the lineage file the
      run wrote. The parent process compares that child's answer with its own.

Everything is measured or reported as unavailable. Nothing is substituted for an
engine that failed, and no synthetic dataset is accepted as real evidence.

Usage:
  python scripts/run_multi_engine_real_capture.py [--out DIR] [--max-images N]
                                                 [--pairs sequential_skip234|...]
                                                 [--min-inliers 15] [--allow-synthetic]
                                                 [--skip-production]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _process_memory_mb() -> dict[str, float | None]:
    """Process working set now and its peak, in MB (measured, never estimated).

    Uses psutil when installed; on Windows falls back to PSAPI through ctypes
    so the number is still measured on a bare checkout. ``None`` means the
    platform could not report it -- never a made-up value.
    """
    try:
        import psutil

        p = psutil.Process()
        mi = p.memory_info()
        peak = getattr(mi, "peak_wset", None)
        return {"rss_mb": round(mi.rss / (1024 * 1024), 1),
                "peak_rss_mb": round(peak / (1024 * 1024), 1) if peak is not None else None}
    except Exception:  # no psutil: fall through to the native query
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(  # type: ignore[attr-defined]
                ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)  # type: ignore[attr-defined]
            if ok:
                return {"rss_mb": round(pmc.WorkingSetSize / 1048576, 1),
                        "peak_rss_mb": round(pmc.PeakWorkingSetSize / 1048576, 1)}
        except Exception:
            pass
    return {"rss_mb": None, "peak_rss_mb": None}


def _total_ram_mb() -> float | None:
    """Physical memory in MB (psutil, else the Windows API), or None if unmeasurable."""
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024 * 1024), 1)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _MEMSTATUS(ctypes.Structure):
                _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD),
                            ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                            ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                            ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                            ("ullAvailExtendedVirtual", ctypes.c_uint64)]

            ms = _MEMSTATUS()
            ms.dwLength = ctypes.sizeof(_MEMSTATUS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
                return round(ms.ullTotalPhys / (1024 * 1024), 1)
        except Exception:
            pass
    return None

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

DEFAULT_DATASET = REPO / "datasets" / "south_building"

#: Two images are "connected" in the camera graph when their pair verified with at least
#: this many RANSAC inliers. 15 inliers is a weak but real two-view geometry (the minimum
#: for a stable 7-point fundamental matrix is 7); below it the pair is measured but not
#: counted as registration evidence.
DEFAULT_MIN_INLIERS = 15


# --------------------------------------------------------------------------- dataset
def _dataset_manifest(dataset: Path) -> dict[str, Any]:
    for name in ("MANIFEST.json", "manifest.json"):
        p = dataset / name
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _is_synthetic(manifest: dict[str, Any]) -> bool:
    text = " ".join(str(manifest.get(k, "")) for k in ("dataset", "description", "identity")).lower()
    return "synthetic" in text


def _camera_model(parts: list[str]) -> dict[str, float] | None:
    """One cameras.txt row as {fx, fy, cx, cy, width, height, model} (or None if unsupported)."""
    if len(parts) < 5:
        return None
    model, width, height = parts[1], int(parts[2]), int(parts[3])
    params = [float(v) for v in parts[4:]]
    row: dict[str, float] = {"width": width, "height": height}
    if model in ("PINHOLE", "OPENCV") and len(params) >= 4:
        row.update(fx=params[0], fy=params[1], cx=params[2], cy=params[3])
        if model == "OPENCV" and len(params) >= 8:
            row["dist"] = [params[4], params[5], params[6], params[7]]  # type: ignore[assignment]
    elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL") and len(params) >= 3:
        row.update(fx=params[0], fy=params[0], cx=params[1], cy=params[2])
        if model == "SIMPLE_RADIAL" and len(params) >= 4:
            row["dist"] = [params[3], 0.0, 0.0, 0.0]  # type: ignore[assignment]
        elif model == "RADIAL" and len(params) >= 5:
            row["dist"] = [params[3], params[4], 0.0, 0.0]  # type: ignore[assignment]
    else:
        return None
    row["model"] = model  # type: ignore[assignment]
    return row


def _image_size(path: str) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def _colmap_intrinsics(dataset: Path, images: Sequence[str] = ()) -> tuple[dict[str, dict[str, float]],
                                                                          dict[str, list[int]], dict[str, Any]]:
    """Camera intrinsics and reference co-visibility, with explicit provenance.

    Two cases, and they are NOT the same evidence:

    * the reference model describes the very images being measured -> its per-image
      camera and point co-visibility are used directly;
    * the model describes a different image set (this repository's south_building
      subset is disjoint from the shipped sparse model) -> intrinsics are taken from
      the single calibrated camera and RESCALED to each image's actual size, and
      co-visibility is reported unavailable. Rescaling a calibrated pinhole camera by
      the image-size ratio is exact for a pure resize; it is not a new measurement.
    """
    cam_file = dataset / "sparse" / "cameras.txt"
    img_file = dataset / "sparse" / "images.txt"
    cams: dict[int, dict[str, float]] = {}
    intrinsics: dict[str, dict[str, float]] = {}
    covisibility: dict[str, list[int]] = {}
    provenance: dict[str, Any] = {"source": "dataset sparse model", "overlap_with_reference_model": 0}
    if cam_file.is_file():
        for line in cam_file.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split()
            if not parts[0].isdigit():
                continue
            row = _camera_model(parts)
            if row:
                cams[int(parts[0])] = row

    model_names: list[str] = []
    if img_file.is_file():
        lines = img_file.read_text(encoding="utf-8").splitlines()
        for i in range(0, len(lines) - 1, 2):
            parts = lines[i].split()
            if len(parts) < 10 or not parts[0].isdigit():
                continue
            cam_id, name = int(parts[8]), parts[9]
            model_names.append(name)
            if cam_id in cams:
                intrinsics[name] = dict(cams[cam_id])
            observed = lines[i + 1].split()
            ids: list[int] = []
            for j in range(2, len(observed), 3):
                try:
                    pid = int(observed[j])
                except (IndexError, ValueError):
                    continue
                if pid > 0:
                    ids.append(pid)
            covisibility[name] = ids

    wanted = {Path(p).name for p in images}
    overlap = len(wanted & set(model_names))
    provenance["overlap_with_reference_model"] = overlap
    provenance["reference_model_images"] = len(model_names)
    if overlap:
        # A name match is NOT enough: the reference model calibrates the ORIGINAL
        # frames (3072x2304 here) while the committed images are the resized
        # derivatives (1024x768). Using the model's pixels unchanged put the
        # principal point at (1536, 1152) -- outside a 1024x768 image -- which made
        # every essential matrix (and therefore every recovered rotation) wrong
        # while the pixel-space epipolar residual stayed small. Rescaling by the
        # image-size ratio is exact for a pure resize.
        rescaled: dict[str, dict[str, float]] = {}
        n_rescaled = 0
        model_sizes: list[str] = []
        no_size: list[str] = []
        for path in images:
            name = Path(path).name
            cam = intrinsics.get(name)
            if not cam:
                continue
            size = _image_size(path)
            if not size:
                no_size.append(name)
                rescaled[path] = cam
                continue
            w, h = size
            if (w, h) != (int(cam["width"]), int(cam["height"])):
                model_sizes.append(f"{int(cam['width'])}x{int(cam['height'])}")
                sx, sy = w / float(cam["width"]), h / float(cam["height"])
                # distortion coefficients are in normalised units: unchanged by a resize
                dist = cam.get("dist")
                cam = {"fx": cam["fx"] * sx, "fy": cam["fy"] * sy,
                       "cx": cam["cx"] * sx, "cy": cam["cy"] * sy,
                       "width": w, "height": h, "model": cam["model"]}
                if dist is not None:
                    cam["dist"] = dist
                n_rescaled += 1
            rescaled[path] = cam
        sizes_note = (f"; rescaled from the model's {sorted(set(model_sizes))[0]} to each image's "
                      f"actual size ({n_rescaled} images, pure-resize exactness; not a new measurement)"
                      if n_rescaled else "")
        provenance["intrinsics"] = ("reference model per-image camera (names matched)" + sizes_note)
        provenance["images_rescaled_to_actual_size"] = n_rescaled
        provenance["images_without_readable_size"] = no_size
        provenance["covisibility"] = "reference model"
        return rescaled, covisibility, provenance

    # Disjoint reference model: rescale the calibrated camera to each image's size.
    rescale: dict[str, dict[str, float]] = {}
    notes: list[str] = []
    if len(cams) == 1:
        cam = next(iter(cams.values()))
        for path in images:
            size = _image_size(path)
            if not size:
                continue
            w, h = size
            sx, sy = w / float(cam["width"]), h / float(cam["height"])
            rescale[path] = {"fx": cam["fx"] * sx, "fy": cam["fy"] * sy,
                             "cx": cam["cx"] * sx, "cy": cam["cy"] * sy,
                             "width": w, "height": h}
        notes.append(f"calibrated camera model {cam['model']} at {int(cam['width'])}x{int(cam['height'])} "
                     f"rescaled by image size (pure-resize exactness; no new measurement)")
    provenance["intrinsics"] = ("; ".join(notes) if rescale else
                                "unavailable: no camera could be attributed to these images")
    provenance["covisibility"] = ("unavailable: the reference model does not contain these images"
                                  if not overlap else "reference model")
    return rescale, {}, provenance


def _pair_strategy(paths: Sequence[str], strategy: str) -> list[tuple[str, str]]:
    """A reproducible, content-only pair set (no ground truth consulted).

    Strategies:
      * sequential        - stride 1 only (adjacent images)
      * sequential_skip2  - strides 1 and 2 (default; overlap falls with stride)
      * sequential_skip23 - strides 1, 2, 3 (more cross-sequence coverage)
      * sequential_skip234- strides 1, 2, 3, 4 (widest local connectivity)
      * all               - every pair (small datasets only)
    """
    n = len(paths)
    if strategy == "all":
        return [(paths[i], paths[j]) for i in range(n) for j in range(i + 1, n)]
    strides: list[int] = {
        "sequential": [1],
        "sequential_skip2": [1, 2],
        "sequential_skip23": [1, 2, 3],
        "sequential_skip234": [1, 2, 3, 4],
    }.get(strategy, [1, 2])
    pairs: list[tuple[str, str]] = []
    for step in strides:
        for i in range(n - step):
            pairs.append((paths[i], paths[i + step]))
    return pairs


# --------------------------------------------------------------------------- camera graph
class _UnionFind:
    def __init__(self, nodes: Sequence[str]) -> None:
        self.parent = {n: n for n in nodes}

    def find(self, a: str) -> str:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _camera_graph(nodes: Sequence[str], verified_pairs: list[dict[str, Any]],
                  min_inliers: int) -> dict[str, Any]:
    """Connectivity, weak cameras and triangle cycle consistency from VERIFIED pairs."""
    import numpy as np

    from engine.core.camera_pose_graph import cycle_residuals

    uf = _UnionFind(nodes)
    edges: list[tuple[str, str]] = []
    for row in verified_pairs:
        if row["inliers"] >= min_inliers:
            a, b = row["a"], row["b"]
            uf.union(a, b)
            edges.append((a, b))
    degree: dict[str, int] = {n: 0 for n in nodes}
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    components: dict[str, list[str]] = {}
    for n in nodes:
        components.setdefault(uf.find(n), []).append(n)

    # Cycle consistency: on every triangle whose three pairs were verified, composing
    # a->b then b->c must equal a->c, i.e. angle(R_bc @ R_ab @ R_ac.T).  The product
    # order is NOT symmetric: the previous version multiplied R_ab @ R_bc, which is a
    # similarity transform of the closure, not the closure, so it reported tens of
    # degrees on perfectly consistent rotations (pinned by
    # tests/test_camera_pose_graph.py::test_cycle_residual_is_zero_for_consistent_poses).
    triangles = cycle_residuals(nodes, [(row["a"], row["b"], row["relative_pose"]["R"])
                                        for row in verified_pairs if row.get("relative_pose")])
    residuals = sorted(t["residual_deg"] for t in triangles)
    return {
        "nodes": len(nodes),
        "edges_min_inliers": len(edges),
        "components": sorted((sorted(c) for c in components.values()), key=len, reverse=True),
        "n_components": len(components),
        "isolated_cameras": sorted(n for n in nodes if degree[n] == 0),
        "weakly_connected_cameras": sorted(n for n in nodes if degree[n] == 1),
        "triangles_checked": len(residuals),
        "cycle_closure": "R_bc @ R_ab @ R_ac.T == I (a->b then b->c equals a->c)",
        "cycle_residual_deg": {
            "median": round(float(np.median(residuals)), 4) if residuals else None,
            "p90": round(float(np.percentile(residuals, 90)), 4) if residuals else None,
            "max": round(float(max(residuals)), 4) if residuals else None,
            "n_over_5_deg": int(sum(1 for r in residuals if r > 5.0)),
        },
        "worst_triangles": [{"a": Path(t["a"]).name, "b": Path(t["b"]).name,
                             "c": Path(t["c"]).name, "residual_deg": t["residual_deg"]}
                            for t in triangles[:5]],
        "note": ("cycle residuals are rotation-only (two-view translation is scale-free); a large "
                 "residual means the pair poses disagree around the loop, not that a camera is wrong"),
    }


def _gt_covisibility_score(nodes: Sequence[str], engine_pairs: list[tuple[str, str]],
                           covisibility: dict[str, list[int]], min_shared: int = 50) -> dict[str, Any]:
    """How well the engine pair graph covers the reference model's co-visibility graph."""
    if not covisibility:
        return {"status": "unavailable", "reason": "no sparse model co-visibility in this dataset"}
    names = [Path(n).name for n in nodes]
    ids = {Path(n).name: set(covisibility.get(Path(n).name, [])) for n in names}
    gt: set[tuple[str, str]] = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if len(ids[a] & ids[b]) >= min_shared:
                gt.add((a, b))
    engine = {(Path(a).name, Path(b).name) if Path(a).name < Path(b).name else (Path(b).name, Path(a).name)
              for a, b in engine_pairs}
    gt_norm = {(a, b) if a < b else (b, a) for a, b in gt}
    covered = engine & gt_norm
    return {
        "status": "measured",
        "min_shared_points3d": min_shared,
        "n_gt_pairs": len(gt_norm),
        "n_engine_pairs": len(engine),
        "n_covered": len(covered),
        "coverage_of_reference_pairs": round(len(covered) / max(1, len(gt_norm)), 4),
        "engine_pairs_not_covisible_in_reference": sorted(f"{a}|{b}" for a, b in engine - gt_norm)[:50],
        "note": ("the reference model's co-visibility is an upper bound from a different reconstruction; "
                 "coverage measures whether the pair set could support that topology at all"),
    }


# --------------------------------------------------------------------------- bundle adjustment stage
def _undistort_normalised(u: float, v: float, intr: dict) -> tuple[float, float]:
    """Distorted pixel -> normalised undistorted ray coords (iterative)."""
    x_d = (u - intr["cx"]) / intr["fx"]
    y_d = (v - intr["cy"]) / intr["fy"]
    dist = intr.get("dist") or []
    k1 = dist[0] if len(dist) > 0 else 0.0
    k2 = dist[1] if len(dist) > 1 else 0.0
    p1 = dist[2] if len(dist) > 2 else 0.0
    p2 = dist[3] if len(dist) > 3 else 0.0
    k3 = dist[4] if len(dist) > 4 else 0.0
    x, y = x_d, y_d
    for _ in range(10):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x_new = (x_d - (2 * p1 * x * y + p2 * (r2 + 2 * x * x))) / radial
        y_new = (y_d - (p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)) / radial
        if abs(x_new - x) < 1e-12 and abs(y_new - y) < 1e-12:
            x, y = x_new, y_new
            break
        x, y = x_new, y_new
    return x, y


def _triangulate_dlt(views):
    """Multi-view linear triangulation from (R, t, xn, yn) views; cheirality-checked."""
    import numpy as np

    rows = []
    for R, t, xn, yn in views:
        P = np.hstack([R, np.asarray(t, dtype=float).reshape(3, 1)])
        rows.append(xn * P[2] - P[0])
        rows.append(yn * P[2] - P[1])
    A = np.array(rows)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-12:
        return None
    X = Xh[:3] / Xh[3]
    for R, t, _, _ in views:
        if float((R @ X + t)[2]) <= 0:
            return None
    return X


def _similarity_align(src: dict, dst: dict):
    """Umeyama similarity (s, U, t) with dst ~ s * U @ src + t over common keys."""
    import numpy as np

    keys = sorted(set(src) & set(dst))
    if len(keys) < 3:
        return None
    X = np.array([src[k] for k in keys], dtype=float)
    Y = np.array([dst[k] for k in keys], dtype=float)
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - mx, Y - my
    H = Xc.T @ Yc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    var = float((Xc ** 2).sum() / len(keys))
    s = float((S[0] + S[1] + d * S[2]) / (len(keys) * var)) if var > 0 else 0.0
    if s <= 0:
        return None
    return s, R, my - s * (R @ mx)


def _bridge_corroboration(pose_graph, measured_pairs, *, tol_deg: float = 5.0, reference=None):
    """Are the pose graph's bridges corroborated by other measured pairs?

    A bridge is the sole accepted link between two parts of the graph; by
    construction nothing in the accepted graph verifies it (measured on this
    dataset: the sole first/second-sequence bridge pair is 176 deg wrong
    against the reference model). Other measured pairs crossing the same cut
    either agree with the bridge-implied placement (corroboration), disagree
    (contradiction -- the bridge placement itself is suspect), or do not
    exist (sole unverified bridge: the far side's placement is unverified
    and downstream stages must say so, never silently place it).

    ``reference`` (optional COLMAP poses by image name) adds a REPORT-ONLY
    reference residual to the bridge pair and to every cross pair. It is
    never used to accept or reject a bridge -- acceptance is measured-pair
    agreement only -- but it is what distinguishes "the candidate pair is
    wrong" from "the cross pairs are self-inconsistent" for the user.
    """
    import numpy as np

    from perception.camera_pose_graph import rotation_angle_deg

    def _name(x):
        return Path(str(x)).name

    def _ref_residual(x, y, R_meas):
        """Angle between the measured relative rotation and the reference model's, or None."""
        if not reference or x not in reference or y not in reference:
            return None
        R_ref = np.asarray(reference[y].R, dtype=float) @ np.asarray(reference[x].R, dtype=float).T
        return round(float(rotation_angle_deg(np.asarray(R_meas, dtype=float) @ R_ref.T)), 3)

    rotations = {_name(k): np.asarray(v, dtype=float) for k, v in (pose_graph.get("rotations") or {}).items()}
    rejected = {frozenset((_name(r["a"]), _name(r["b"]))) for r in (pose_graph.get("rejected_edges") or [])}
    bridges = pose_graph.get("bridges") or []
    if not bridges:
        return {"status": "no_bridges", "n_bridges": 0, "bridges": []}
    accepted = [p for p in measured_pairs
                if frozenset((_name(p["a"]), _name(p["b"]))) not in rejected]
    report = []
    overall = "verified"
    for br in bridges:
        a, b = _name(br["a"]), _name(br["b"])
        # Sides of the cut: BFS from a over accepted edges without this bridge.
        adj: dict[str, list[str]] = {}
        for p in accepted:
            x, y = _name(p["a"]), _name(p["b"])
            if frozenset((x, y)) == frozenset((a, b)):
                continue
            adj.setdefault(x, []).append(y)
            adj.setdefault(y, []).append(x)
        side, queue = {a}, [a]
        while queue:
            cur = queue.pop(0)
            for nb in adj.get(cur, []):
                if nb not in side:
                    side.add(nb)
                    queue.append(nb)
        if b in side:
            report.append({"a": a, "b": b, "status": "kept_not_a_cut_edge", "side": sorted(side),
                           "corroborators": [], "contradictors": []})
            continue
        corroborators, contradictors = [], []
        bridge_ref = None
        for p in measured_pairs:  # the bridge pair is scored for the report, never as evidence
            x, y = _name(p["a"]), _name(p["b"])
            if frozenset((x, y)) == frozenset((a, b)):
                bridge_ref = _ref_residual(x, y, p["R"])
                continue
            if (x in side) == (y in side):
                continue
            if x not in rotations or y not in rotations:
                continue
            pred = rotations[y] @ rotations[x].T
            resid = float(rotation_angle_deg(np.asarray(p["R"], dtype=float) @ pred.T))
            entry = {"pair": [x, y], "inliers": p.get("inliers"), "residual_deg": round(resid, 3),
                     "ref_residual_deg": _ref_residual(x, y, p["R"])}
            (corroborators if resid <= tol_deg else contradictors).append(entry)
        if corroborators:
            status = "corroborated"
        elif contradictors:
            status = "contradicted"
            overall = "contradicted_bridges"
        else:
            status = "sole_bridge_unverified"
            if overall == "verified":
                overall = "unverified_bridges"
        report.append({"a": a, "b": b, "status": status, "side": sorted(side),
                       "bridge_ref_residual_deg": bridge_ref,
                       "corroborators": corroborators, "contradictors": contradictors})
    return {"status": overall, "n_bridges": len(report), "bridges": report}


def _bridge_track_scores(excluded_cuts, pair_rows, global_poses, intrinsics_by_name,
                         *, max_points_per_pair: int = 256):
    """Track-level verdict per excluded bridge cut, from independent pairs.

    For every measured pair crossing a contradicted/sole-unverified bridge
    cut (other than the bridge pair itself -- a pair never corroborates its
    own placement), triangulate its inlier correspondences under the
    bridge-implied GLOBAL poses (pose-graph rotations + tree-propagated
    centres over the full accepted graph) and measure cheirality and
    reprojection error. Independent cross tracks that triangulate in front
    of both cameras at low reprojection error corroborate the placement in
    3D, which rotation residuals alone cannot show; cross tracks that fail
    cheirality or reproject badly contradict it. Small or ambiguous samples
    are reported as insufficient evidence -- never rounded up to a verdict.

    Returns one dict per cut: rotation_status (from _bridge_corroboration),
    track_status in {track_corroborated, track_contradicted,
    insufficient_evidence}, and per-pair measurements.
    """
    import numpy as np

    def _name(x):
        return Path(str(x)).name

    def _score_pair(row):
        pa = row.get("inlier_points_a") or []
        pb = row.get("inlier_points_b") or []
        n = min(len(pa), len(pb))
        if n == 0:
            return {"n_points": 0, "n_triangulated": 0, "cheirality_fraction": 0.0,
                    "median_reprojection_px": None}
        stride = max(1, n // max_points_per_pair)
        idx = range(0, n, stride)
        na, nb = _name(row["a"]), _name(row["b"])
        ia, ib = intrinsics_by_name.get(na), intrinsics_by_name.get(nb)
        # intrinsics_by_name may be keyed by full path; resolve by basename.
        if ia is None:
            ia = next((v for k, v in intrinsics_by_name.items() if _name(k) == na), None)
        if ib is None:
            ib = next((v for k, v in intrinsics_by_name.items() if _name(k) == nb), None)
        if ia is None or ib is None or na not in global_poses or nb not in global_poses:
            return {"n_points": int(n), "n_triangulated": 0, "cheirality_fraction": 0.0,
                    "median_reprojection_px": None, "reason": "camera pose/intrinsics unavailable"}
        Ra, ta = global_poses[na]
        Rb, tb = global_poses[nb]
        errs: list[float] = []
        n_tri = 0
        n_sampled = 0
        for i in idx:
            n_sampled += 1
            xa, ya = _undistort_normalised(float(pa[i][0]), float(pa[i][1]), ia)
            xb, yb = _undistort_normalised(float(pb[i][0]), float(pb[i][1]), ib)
            X = _triangulate_dlt([(Ra, ta, xa, ya), (Rb, tb, xb, yb)])
            if X is None:
                continue
            n_tri += 1
            for (R, t, xn, yn, intr) in ((Ra, ta, xa, ya, ia), (Rb, tb, xb, yb, ib)):
                Xc = R @ X + t
                errs.append(float(np.hypot(Xc[0] / Xc[2] - xn, Xc[1] / Xc[2] - yn)) * float(intr["fx"]))
        return {"n_points": int(n), "n_sampled": int(n_sampled), "n_triangulated": int(n_tri),
                "cheirality_fraction": round(n_tri / n_sampled, 4) if n_sampled else 0.0,
                "median_reprojection_px": round(float(np.median(errs)), 4) if errs else None}

    report = []
    for cut in excluded_cuts:
        side = {_name(s) for s in cut.get("side") or []}
        bridge_pair = frozenset((_name(cut.get("a", "")), _name(cut.get("b", ""))))
        pair_entries = []
        verdict = "insufficient_evidence"
        saw_contradiction = False
        for row in pair_rows:
            na, nb = _name(row.get("a", "")), _name(row.get("b", ""))
            if (na in side) == (nb in side):
                continue
            role = "bridge" if frozenset((na, nb)) == bridge_pair else "cross"
            m = _score_pair(row)
            entry = {"pair": [na, nb], "role": role, **m}
            pair_entries.append(entry)
            if role != "cross":
                continue
            med = m["median_reprojection_px"]
            if (m["n_triangulated"] >= 30 and med is not None and med <= 2.0
                    and m["cheirality_fraction"] >= 0.8):
                verdict = "track_corroborated"
            elif m["n_points"] >= 10 and (m["cheirality_fraction"] < 0.5
                    or (m["n_triangulated"] >= 10 and med is not None and med > 5.0)):
                saw_contradiction = True
        if verdict != "track_corroborated" and saw_contradiction:
            verdict = "track_contradicted"
        report.append({"a": _name(cut.get("a", "")), "b": _name(cut.get("b", "")),
                       "rotation_status": cut.get("status"), "track_status": verdict,
                       "side": sorted(side), "side_size": len(side), "pairs": pair_entries})
    return report


def _classify_bridge(rot_status, track_status, *, bridge_ref, cross_refs, reference_available):
    """Turn measured bridge evidence into one user-facing classification + guidance.

    ``bridge_ref`` / ``cross_refs`` are reference-model residuals used ONLY to
    explain a contradiction (never to accept a bridge): if the candidate pair
    itself is far from the reference while the cross pairs agree with it, the
    candidate pair is the bad one; if the candidate is close but the cross
    pairs scatter, the cross pairs are self-inconsistent (repeated texture is
    the plausible cause); otherwise the measured link evidence simply
    contradicts. Without a reference, the contradiction stays generic.
    """
    contradicted = rot_status == "contradicted" or track_status == "track_contradicted"
    corroborated = rot_status == "corroborated" and track_status == "track_corroborated"
    if corroborated:
        return ("bridge_verified_by_measured_evidence",
                "measured pairs agree on this bridge; reference-model consistency only, not survey accuracy")
    if contradicted:
        import numpy as np

        bridge_bad = (reference_available and bridge_ref is not None and cross_refs
                      and bridge_ref > 30.0 and float(np.median(cross_refs)) < 10.0)
        cross_bad = (reference_available and bridge_ref is not None and cross_refs
                     and bridge_ref <= 10.0 and float(np.median(cross_refs)) > 30.0)
        if bridge_bad:
            return ("bad_bridge_pair",
                    "link evidence contradicts: the candidate bridge pair itself is wrong; do not link these "
                    "groups on it -- retake/add overlapping views between them")
        if cross_bad:
            return ("repeated_texture_suspected",
                    "link evidence contradicts: the cross pairs disagree among themselves (possible repeated "
                    "texture); retake/add overlapping views with distinctive features")
        return ("link_evidence_contradicts",
                "link evidence contradicts: do not link these groups on the measured pairs")
    return ("insufficient_evidence",
            "not enough evidence: add overlapping views between the groups")


def _pose_graph_groups(accepted_pairs, images):
    """Connected groups of cameras over accepted pose-graph edges (sorted, deterministic)."""
    adj: dict[str, set[str]] = {}
    for a, b in accepted_pairs:
        adj.setdefault(Path(str(a)).name, set()).add(Path(str(b)).name)
        adj.setdefault(Path(str(b)).name, set()).add(Path(str(a)).name)
    names = sorted({Path(str(i)).name for i in images})
    groups, seen = [], set()
    for start in names:
        if start in seen:
            continue
        comp, queue = {start}, [start]
        while queue:
            cur = queue.pop(0)
            for nb in sorted(adj.get(cur, ())):
                if nb not in comp:
                    comp.add(nb)
                    queue.append(nb)
        seen |= comp
        groups.append(sorted(comp))
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def _bridge_diagnostics(corroboration, track_scores, groups, ba_unobservable, *, reference_available):
    """Structured per-bridge and per-group diagnostics with actionable guidance."""
    track_by_key = {tuple(sorted((t["a"], t["b"]))): t for t in (track_scores or [])}
    unobs_by_cam = {Path(str(u.get("camera", ""))).name: u.get("reason", "") for u in (ba_unobservable or [])}
    bridges_out = []
    for br in (corroboration or {}).get("bridges") or []:
        a, b = br["a"], br["b"]
        key = tuple(sorted((a, b)))
        track = track_by_key.get(key) or {}
        merged: dict[tuple[str, str], dict] = {}
        for role_list, role in ((br.get("corroborators") or [], "cross"), (br.get("contradictors") or [], "cross"),
                                (track.get("pairs") or [], None)):
            for item in role_list:
                k = tuple(str(x) for x in item["pair"])
                entry = merged.setdefault(k, {"pair": list(k)})
                if role is not None:
                    entry["role"] = item.get("role", role)
                if item.get("role"):
                    entry["role"] = item["role"]
                for field_name in ("inliers", "residual_deg", "ref_residual_deg", "n_points",
                                   "n_triangulated", "cheirality_fraction", "median_reprojection_px"):
                    if item.get(field_name) is not None:
                        entry[field_name] = item[field_name]
        cross = [m for m in merged.values() if m.get("role") != "bridge"]
        cross_refs = [m["ref_residual_deg"] for m in cross if m.get("ref_residual_deg") is not None]
        classification, guidance = _classify_bridge(
            br.get("status", ""), track.get("track_status", "not_scored"),
            bridge_ref=br.get("bridge_ref_residual_deg"), cross_refs=cross_refs,
            reference_available=reference_available)
        bridges_out.append({
            "pair": [a, b],
            "rotation_status": br.get("status"),
            "track_status": track.get("track_status", "not_scored"),
            "classification": classification,
            "guidance": guidance,
            "bridge_ref_residual_deg": br.get("bridge_ref_residual_deg"),
            "cross_pairs": sorted(merged.values(), key=lambda m: (-(m.get("inliers") or 0), m["pair"])),
        })
    groups_out = []
    largest = groups[0] if groups else []
    for gi, group in enumerate(groups):
        unobs = [{"camera": c, "reason": unobs_by_cam[c]} for c in group if c in unobs_by_cam]
        observable = [c for c in group if c not in unobs_by_cam]
        if len(groups) > 1 and gi > 0:
            reason = (f"no accepted pair links this {len(group)}-camera group to the largest component "
                      f"({len(largest)} cameras); cameras stay unobservable rather than being placed by fiat")
        elif len(groups) > 1:
            reason = f"largest component; {len(groups) - 1} other group(s) are unobservable"
        else:
            reason = "single connected group"
        groups_out.append({"group": gi, "n_cameras": len(group), "cameras": group,
                           "observable": observable, "unobservable": unobs, "reason": reason})
    summary = {"n_bridges": len(bridges_out)}
    for entry in bridges_out:
        summary[entry["classification"]] = summary.get(entry["classification"], 0) + 1
    return {"summary": summary, "bridges": bridges_out, "groups": groups_out,
            "reference_scored": bool(reference_available)}


def _bundle_adjustment_stage(images, best_rows, intrinsics, pose_graph, reference,
                             bridge_corroboration=None, extra_bridge_cuts=None):
    """True bundle adjustment over measured tracks, scored vs the reference model.

    Tracks are built only from measured pair inliers (union-find over
    per-image rounded keypoint coordinates). Initial rotations come from
    the pose graph; initial centres from the pose graph's translation
    solve when estimated, else spanning-tree propagation of the measured
    unit directions. Points are triangulated from those initials, then
    joint BA (engine.core via the perception adapter) refines poses +
    points with the per-image scaled intrinsics incl. distortion.
    Agreement with the reference COLMAP model is reported in the
    reference's own units after similarity alignment -- consistency,
    never survey accuracy.
    """
    import time as _time
    import tracemalloc

    import numpy as np

    from perception.bundle_adjustment import (
        CameraObservation as _BAObs,
    )
    from perception.bundle_adjustment import (
        CameraParams as _BACam,
    )
    from perception.bundle_adjustment import (
        Point3D as _BAPt,
    )
    from perception.bundle_adjustment import (
        run_bundle_adjustment,
    )
    from perception.camera_pose_graph import rotation_angle_deg
    from world_ir.camera import CameraIntrinsics

    t0 = _time.perf_counter()
    tracemalloc.start()
    try:
        intr_by_image = {}
        for p in images:
            d = intrinsics.get(str(p)) or intrinsics.get(Path(str(p)).name)
            if d:
                intr_by_image[str(p)] = d
        # --- bridge cuts: pairs crossing a sole/contradicted bridge are
        # excluded from tracks, centre propagation and the translation
        # re-solve. Without this the wider pair set lets BA optimise over
        # bogus cross-sequence tracks and name the first sequence
        # disconnected (measured 2026-12-16). Corroborated bridges stay.
        excluded_cuts: list[dict[str, Any]] = []
        for _br in ((bridge_corroboration or {}).get("bridges") or []):
            if _br.get("status") in ("contradicted", "sole_bridge_unverified") and _br.get("side"):
                _side = {Path(str(s)).name for s in _br["side"]}
                if Path(str(_br.get("b", ""))).name not in _side:
                    excluded_cuts.append({"a": Path(str(_br.get("a", ""))).name,
                                          "b": Path(str(_br.get("b", ""))).name,
                                          "status": _br["status"], "side": sorted(_side),
                                          "exclusion_source": "rotation"})
        # Track-level contradictions exclude a cut too, even when its rotation
        # looked corroborated: 3-D evidence that the placement does not fit
        # outranks a rotation-only agreement.
        for _cut in extra_bridge_cuts or []:
            if not _cut.get("side"):
                continue
            if any(frozenset((c["a"], c["b"])) == frozenset((_cut["a"], _cut["b"])) for c in excluded_cuts):
                continue
            excluded_cuts.append({"a": _cut["a"], "b": _cut["b"], "status": _cut.get("status", ""),
                                  "side": sorted({Path(str(s)).name for s in _cut["side"]}),
                                  "exclusion_source": _cut.get("exclusion_source", "track")})

        def _crosses_excluded_cut(a, b) -> bool:
            na, nb = Path(str(a)).name, Path(str(b)).name
            return any((na in c["side"]) != (nb in c["side"]) for c in excluded_cuts)

        # --- track-level bridge evidence, BEFORE tracks are built: global
        # poses over the FULL graph (the bridge-implied placement), then every
        # bridge's independent cross pairs are triangulated and scored. A cut
        # contradicted in 3D is excluded even when its rotation looked
        # corroborated: a placement that does not reproject must not form
        # tracks or propagate centres. The bridge pair itself is never its own
        # evidence (scored as role "bridge", skipped for the verdict).
        rotations = {str(k): np.asarray(v, dtype=float) for k, v in (pose_graph.get("rotations") or {}).items()}
        rejected = {frozenset((Path(r["a"]).name, Path(r["b"]).name))
                    for r in (pose_graph.get("rejected_edges") or [])}
        bridge_track_evidence: list[dict[str, Any]] = []
        _bridge_entries = [b for b in ((bridge_corroboration or {}).get("bridges") or [])
                           if b.get("side") and b.get("status") != "kept_not_a_cut_edge"]
        if _bridge_entries:
            adj_global: dict[str, list] = {}
            for r in best_rows:
                rp = r.get("relative_pose") or {}
                if not rp.get("t_unit"):
                    continue
                a, b = str(r["a"]), str(r["b"])
                if a not in rotations or b not in rotations:
                    continue
                if frozenset((Path(a).name, Path(b).name)) in rejected:
                    continue
                d = -rotations[b].T @ np.asarray(rp["t_unit"], dtype=float)
                adj_global.setdefault(a, []).append((b, d, r["inliers"] or 0))
                adj_global.setdefault(b, []).append((a, -d, r["inliers"] or 0))
            centres_global: dict[str, np.ndarray] = {}
            for start in sorted(rotations):
                if start in centres_global or start not in adj_global:
                    continue
                centres_global[start] = np.zeros(3)
                queue = [start]
                while queue:
                    cur = queue.pop(0)
                    for nb, d, _w in sorted(adj_global.get(cur, []), key=lambda x: -x[2]):
                        if nb not in centres_global:
                            centres_global[nb] = centres_global[cur] + d
                            queue.append(nb)
            global_poses = {Path(s).name: (rotations[s], -rotations[s] @ centres_global[s])
                            for s in centres_global if s in intr_by_image}
            bridge_track_evidence = _bridge_track_scores(
                _bridge_entries, best_rows, global_poses, intr_by_image)
            for _te in bridge_track_evidence:
                if _te.get("track_status") != "track_contradicted":
                    continue
                if any(frozenset((c["a"], c["b"])) == frozenset((_te["a"], _te["b"])) for c in excluded_cuts):
                    continue
                excluded_cuts.append({"a": _te["a"], "b": _te["b"], "status": _te["track_status"],
                                      "side": list(_te.get("side") or []), "exclusion_source": "track"})

        excluded_pair_names: list[list[str]] = []
        # --- tracks from measured inliers (best engine per pair only)
        uf = _UnionFind([])

        def _key(image, pt):
            return f"{image}|{int(round(pt[0]))}|{int(round(pt[1]))}"

        seen_keys: set[str] = set()
        pair_points: list[tuple] = []
        for r in best_rows:
            if _crosses_excluded_cut(r["a"], r["b"]):
                excluded_pair_names.append([Path(str(r["a"])).name, Path(str(r["b"])).name])
                continue
            pa, pb = r.get("inlier_points_a"), r.get("inlier_points_b")
            if not pa or not pb or len(pa) != len(pb):
                continue
            for (ua, va), (ub, vb) in zip(pa, pb):
                ka, kb = _key(r["a"], (ua, va)), _key(r["b"], (ub, vb))
                for k in (ka, kb):
                    if k not in uf.parent:
                        uf.parent[k] = k
                        seen_keys.add(k)
                uf.union(ka, kb)
                pair_points.append((ka, kb))
        # representative (mean) pixel per key: use first-seen coordinates
        rep: dict[str, tuple] = {}
        for r in best_rows:
            if _crosses_excluded_cut(r["a"], r["b"]):
                continue
            for side, img_key in (("inlier_points_a", "a"), ("inlier_points_b", "b")):
                for pt in r.get(side) or []:
                    k = _key(r[img_key], pt)
                    rep.setdefault(k, (float(pt[0]), float(pt[1])))
        groups: dict[str, list] = {}
        for k in seen_keys:
            root = uf.find(k)
            img = k.rsplit("|", 2)[0]
            groups.setdefault(root, []).append((img, rep[k][0], rep[k][1]))
        tracks = []
        for root in sorted(groups):
            per_image = {}
            for img, u, v in groups[root]:
                per_image.setdefault(img, []).append((u, v))
            views = [(img, float(np.mean([p[0] for p in ps])), float(np.mean([p[1] for p in ps])))
                     for img, ps in sorted(per_image.items())]
            if len(views) >= 2:
                tracks.append(views)
        if not tracks:
            return {"status": "refused", "reason": "no multi-view tracks could be built from measured inliers",
                    "seconds": round(_time.perf_counter() - t0, 2)}

        # --- initial poses: pose-graph rotations; centres by spanning-tree
        # propagation of the measured unit directions (unit baselines are a
        # sane BA initialisation even where the direction-only translation
        # solve degenerates -- measured baselines of 1e11 on this dataset).
        adj: dict[str, list] = {}
        for r in best_rows:
            rp = r.get("relative_pose") or {}
            if not rp.get("t_unit"):
                continue
            a, b = str(r["a"]), str(r["b"])
            if a not in rotations or b not in rotations:
                continue
            if frozenset((Path(a).name, Path(b).name)) in rejected:
                continue
            if _crosses_excluded_cut(a, b):
                continue
            d = -rotations[b].T @ np.asarray(rp["t_unit"], dtype=float)  # world direction a->b
            adj.setdefault(a, []).append((b, d, r["inliers"] or 0))
            adj.setdefault(b, []).append((a, -d, r["inliers"] or 0))
        centres: dict[str, np.ndarray] = {}
        for start in sorted(rotations):
            if start in centres or start not in adj:
                continue
            centres[start] = np.zeros(3)
            queue = [start]
            while queue:
                cur = queue.pop(0)
                for nb, d, _w in sorted(adj.get(cur, []), key=lambda x: -x[2]):
                    if nb not in centres:
                        centres[nb] = centres[cur] + d
                        queue.append(nb)
        cams_init: dict[str, tuple] = {}
        for img in images:
            s = str(img)
            if s in rotations and s in centres and s in intr_by_image:
                R = rotations[s]
                cams_init[s] = (R, -R @ centres[s])

        # --- triangulate track points from the initial poses (cheirality-checked)
        points_init: dict[str, np.ndarray] = {}
        ba_obs_src: list[tuple] = []
        by_camera_points: dict[str, list] = {}
        for ti, views in enumerate(tracks):
            tri_views, usable = [], []
            for img, u, v in views:
                if img not in cams_init:
                    continue
                R, t = cams_init[img]
                xn, yn = _undistort_normalised(u, v, intr_by_image[img])
                tri_views.append((R, t, xn, yn))
                usable.append((img, u, v))
            if len(tri_views) < 2:
                continue
            X = _triangulate_dlt(tri_views)
            if X is None:
                continue
            pid = f"track{ti}"
            points_init[pid] = X
            for img, u, v in usable:
                ba_obs_src.append((img, pid, u, v))
                by_camera_points.setdefault(img, []).append((pid, X))
        if not points_init:
            return {"status": "refused", "reason": "no track triangulated in front of its cameras from initial poses",
                    "n_tracks": len(tracks), "seconds": round(_time.perf_counter() - t0, 2)}

        intr_core = {
            img: CameraIntrinsics(
                fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"],
                width=int(d["width"]), height=int(d["height"]),
                k1=(d.get("dist") or [0.0])[0] if d.get("dist") else 0.0,
                k2=(d.get("dist") or [])[1] if d.get("dist") and len(d["dist"]) > 1 else 0.0,
            ) for img, d in intr_by_image.items() if img in cams_init
        }
        ba_cams = {img: _BACam(img, intr_core[img], R, t) for img, (R, t) in sorted(cams_init.items())}
        ba_pts = {pid: _BAPt(pid, X) for pid, X in sorted(points_init.items())}
        ba_obs = [_BAObs(img, pid, u, v, 1.0) for img, pid, u, v in ba_obs_src]
        res = run_bundle_adjustment(ba_cams, ba_pts, ba_obs, max_nfev=100)
        passes = [{"pass": 1, "status": res.status,
                   "final_median_reprojection_px": res.median_reprojection_px,
                   "final_rmse_px": res.final_rmse_px,
                   "cheirality_violations_final": res.cheirality_violations_final,
                   "n_observations": res.n_observations,
                   "nfev": res.nfev, "optimality": res.optimality}]
        # Warm-restart passes: keep only points the previous pass left in
        # front of every observing camera with small reprojection error
        # (wrong tracks, e.g. across the bad bridge pair, live in the dropped
        # set -- counted, not silently dropped), cap the point set for tractable
        # normal equations, and re-optimise from the previous poses. LM
        # restarts reset damping, which unsticks the slow crawl a single
        # long run exhibits on ill-conditioned near-plane points.
        _pass_no = 1
        _prev_median = res.median_reprojection_px
        while res.status != "optimised" and _pass_no < 5:
            _pass_no += 1
            errs_by_pt: dict[str, list] = {}
            for key, err in res.observations.items():
                _cam_id, pid = key.rsplit("|", 1)
                errs_by_pt.setdefault(pid, []).append(err)
            ranked = sorted(
                (pid for pid, errs in errs_by_pt.items()
                 if pid in res.points and res.points[pid].optimised and all(e <= 10.0 for e in errs)),
                key=lambda pid: (max(errs_by_pt[pid]), pid))
            keep_pts = set(ranked[:6000])
            if not keep_pts:
                break
            ba_cams2 = {}
            for img, cam in ba_cams.items():
                rc = res.cameras.get(img)
                ba_cams2[img] = _BACam(img, intr_core[img],
                                       rc.R if rc is not None else cam.R,
                                       rc.t if rc is not None else cam.t)
            ba_obs2 = [o for o in ba_obs if o.point_id in keep_pts]
            res = run_bundle_adjustment(
                ba_cams2, {pid: _BAPt(pid, res.points[pid].position) for pid in sorted(keep_pts)}, ba_obs2,
                max_nfev=200)
            passes.append({"pass": _pass_no, "status": res.status,
                           "final_median_reprojection_px": res.median_reprojection_px,
                           "final_rmse_px": res.final_rmse_px,
                           "cheirality_violations_final": res.cheirality_violations_final,
                           "n_observations": res.n_observations,
                           "nfev": res.nfev, "optimality": res.optimality,
                           "n_points_kept": len(keep_pts)})
            if res.median_reprojection_px > 0.98 * _prev_median:
                break
            _prev_median = res.median_reprojection_px
        _, peak = tracemalloc.get_traced_memory()

        def _score(centres_est, rotations_est):
            if not reference:
                return {"status": "unavailable", "reason": "no reference model"}
            ref_centres = {Path(str(c)).name: np.asarray(reference[Path(str(c)).name].center, dtype=float)
                           for c in centres_est if Path(str(c)).name in reference}
            al = _similarity_align({Path(str(c)).name: centres_est[c] for c in centres_est
                                    if Path(str(c)).name in reference}, ref_centres)
            if al is None:
                return {"status": "unavailable", "reason": "fewer than 3 common cameras for gauge alignment"}
            s, U, tv = al
            rot_errs, cen_errs = {}, {}
            for c in centres_est:
                name = Path(str(c)).name
                if name not in reference:
                    continue
                R_ref = np.asarray(reference[name].R, dtype=float)
                rot_errs[name] = round(float(rotation_angle_deg(rotations_est[c] @ U.T @ R_ref.T)), 4)
                cen_errs[name] = round(float(np.linalg.norm(s * (U @ centres_est[c]) + tv - ref_centres[name])), 6)
            def stats(d, with_deg_counts=False):
                vals = sorted(d.values())
                if not vals:
                    return {"cameras": 0}
                out_s = {"cameras": len(vals), "median": vals[len(vals) // 2], "max": vals[-1]}
                if with_deg_counts:
                    out_s["n_within_2_deg"] = sum(1 for v in vals if v <= 2.0)
                return out_s
            return {"status": "measured", "scale_to_reference": round(float(s), 6),
                    "rotation_error_deg": stats(rot_errs, with_deg_counts=True),
                    "centre_error_model_units": stats(cen_errs),
                    "per_camera_rotation_error_deg": rot_errs}

        before = _score(centres, rotations) if centres else {"status": "unavailable", "reason": "no initial centres"}
        if isinstance(before, dict):
            before["centres_source"] = ("spanning-tree propagation of measured unit directions "
                                        "(fallback initialisation, unit baselines; NOT optimised centres)")
        ba_centres = {c: np.asarray(res.cameras[c].centre, dtype=float) for c in res.cameras if res.cameras[c].optimised}
        ba_rotations = {c: np.asarray(res.cameras[c].R, dtype=float) for c in res.cameras if res.cameras[c].optimised}
        after = _score(ba_centres, ba_rotations) if (ba_centres and res.status == "optimised") else \
            {"status": "unavailable", "reason": f"bundle adjustment status {res.status}"}

        # Translation solve re-run with triangulated points as cheirality constraints.
        translation_with_points = None
        try:
            from perception.camera_pose_graph import solve_pose_graph as _spg
            edges = [{"a": r["a"], "b": r["b"], "R": r["relative_pose"]["R"],
                      "t_unit": r["relative_pose"].get("t_unit"), "inliers": r["inliers"]}
                     for r in best_rows if r.get("relative_pose")
                     and not _crosses_excluded_cut(r["a"], r["b"])]
            pg2 = _spg(images, edges, points3d=by_camera_points)
            translation_with_points = pg2.get("translation")
        except Exception as exc:  # recorded, not fatal to the BA verdict
            translation_with_points = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}

        return {
            "status": res.status,
            "message": res.message,
            "passes": passes,
            "gauge": res.gauge,
            "n_tracks": len(tracks),
            "n_points_triangulated": len(points_init),
            "n_cameras": res.n_cameras,
            "n_observations": res.n_observations,
            "initial_median_reprojection_px": res.initial_median_reprojection_px,
            "initial_rmse_px": res.initial_rmse_px,
            "final_median_reprojection_px": res.median_reprojection_px,
            "final_rmse_px": res.final_rmse_px,
            "inlier_count": res.inlier_count,
            "outlier_count": res.outlier_count,
            "inlier_px": res.inlier_px,
            "cheirality_excluded_observations": res.cheirality_excluded_observations,
            "cheirality_violations_final": res.cheirality_violations_final,
            "parallax_excluded_points": res.parallax_excluded_points,
            "unobservable_cameras": [{"camera": Path(u["camera_id"]).name, "reason": u["reason"]}
                                     for u in res.unobservable_cameras],
            "n_unobservable_points": len(res.unobservable_points),
            "refusal_reasons": res.refusal_reasons,
            "cov_status": res.cov_status,
            "intrinsics_used": ("per-image intrinsics rescaled to each image's actual size "
                                "(fx/fy/cx/cy scaled, principal point inside the image), "
                                "distortion coefficients from the reference camera model applied"),
            "centre_initialisation": ("spanning-tree unit-baseline propagation (fallback initialisation; "
                                      "these centres are not optimised or resolved positions)"),
            "score_vs_reference_before_ba": before,
            "score_vs_reference_after_ba": after,
            "bridge_cuts_excluded": excluded_cuts,
            "bridge_track_evidence": bridge_track_evidence,
            "bridge_excluded_pairs": excluded_pair_names,
            "translation_solve_with_triangulated_points": translation_with_points,
            "seconds": round(_time.perf_counter() - t0, 2),
            "peak_memory_mb": round(peak / (1024 * 1024), 1),
            "note": ("agreement with the dataset's reference COLMAP model after similarity "
                     "alignment, in reference-model units; not survey accuracy and not metric scale"),
        }
    finally:
        tracemalloc.stop()


# --------------------------------------------------------------------------- stages
def _stage1_registration(images: Sequence[str], intrinsics: dict[str, dict[str, float]],
                         pairs: list[tuple[str, str]], min_inliers: int) -> dict[str, Any]:
    from perception.engine_adapters import register_all_engines
    from perception.engine_orchestrator import MultiEngineOrchestrator, list_available_engines

    register_all_engines()
    available = sorted(e.engine_id for e in list_available_engines())
    matching = [e for e in ("sift", "lightglue_aliked") if e in available]
    if not matching:
        return {"status": "unavailable", "reason": "neither SIFT nor LightGlue is available",
                "available_engines": available}

    from perception.engine_orchestrator import merge_engine_outputs

    intr = {str(p): (intrinsics.get(str(p)) or intrinsics[Path(str(p)).name])
            for p in images if str(p) in intrinsics or Path(str(p)).name in intrinsics}
    t0 = time.perf_counter()
    orch = MultiEngineOrchestrator()
    outputs = orch.run_wave(list(images),
                            {"run_id": "registration", "pairs": pairs, "intrinsics": intr},
                            engine_ids=matching)
    wall = time.perf_counter() - t0
    merged = merge_engine_outputs(outputs)
    executions = [e.to_dict() for e in orch._executions]  # noqa: SLF001 -- the measured execution records
    return {"status": "measured", "wall_s": round(wall, 2), "matching_engines": matching,
            "available_engines": available, "engine_executions": executions,
            "n_observations": len(merged.observations), "merged": merged}


def _pair_rows(merged: Any, min_inliers: int) -> list[dict[str, Any]]:
    """One measured row per engine pair, straight from the engine's own observation."""
    rows: list[dict[str, Any]] = []
    for obs in merged.observations:
        m = dict(obs.metadata)
        engine_id = obs.model_id.architecture_id
        rows.append({
            "engine": engine_id,
                "a": m.get("a_path"),
                "b": m.get("b_path"),
                "keypoints_a": m.get("keypoints_a"),
                "keypoints_b": m.get("keypoints_b"),
                "inlier_points_a": m.get("inlier_points_a"),
                "inlier_points_b": m.get("inlier_points_b"),
                "putative_matches": m.get("matches"),
                "inliers": m.get("inliers"),
                "inlier_ratio": m.get("inlier_ratio"),
                "epipolar_residual_median_px": m.get("epipolar_residual_median_px"),
                "epipolar_residual_p90_px": m.get("epipolar_residual_p90_px"),
                "relative_pose": m.get("relative_pose"),
                "runtime_s": m.get("runtime_s"),
                "verified": bool(m.get("verified")),
                "counted_as_connected": bool((m.get("inliers") or 0) >= min_inliers),
            })
    return rows


_RELOAD_SNIPPET = r"""
import json, os, sys
from pathlib import Path
from worldstore.store import WorldStore

root, version, lineage_file = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
store = WorldStore(root / "worldstore")
problems = store.verify_version(version)
world = store.load_version(version)
block = (world.metadata or {}).get("multi_engine_evidence")
on_disk = json.loads(lineage_file.read_text(encoding="utf-8")) if lineage_file.is_file() else None
print(json.dumps({
    "pid": os.getpid(),
    "world_id": world.id,
    "problems": problems,
    "has_lineage": block is not None,
    "matches_lineage_file": block == on_disk,
    "engine_statuses": (block or {}).get("engine_statuses"),
    "observation_content_ids_by_engine": {
        k: len(v) for k, v in ((block or {}).get("observation_content_ids_by_engine") or {}).items()
    },
}))
"""


def _reference_poses(dataset: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-image poses from the dataset's reference COLMAP text model, or ({}, reason)."""
    from perception.camera_pose_graph import read_colmap_text_model

    try:
        poses = read_colmap_text_model(dataset / "sparse")
    except (FileNotFoundError, ValueError) as exc:
        return {}, {"status": "unavailable", "reason": str(exc)}
    if not poses:
        return {}, {"status": "unavailable", "reason": "reference model parsed but contains no images"}
    return poses, {"status": "measured", "source": str(dataset / "sparse" / "images.txt"),
                   "images": len(poses)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--pairs", choices=["sequential", "sequential_skip2", "sequential_skip23", "sequential_skip234", "all"], default="sequential_skip234",
                    help="pair strategy: sequential (stride 1), sequential_skip2 (strides 1-2), "
                         "sequential_skip23 (strides 1-3), sequential_skip234 (strides 1-4), all (every pair)")
    ap.add_argument("--min-inliers", type=int, default=DEFAULT_MIN_INLIERS)
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="accept a dataset whose own manifest says it is synthetic (it is then labelled)")
    ap.add_argument("--skip-production", action="store_true", help="run Stage 1 only")
    args = ap.parse_args()

    dataset = args.dataset.resolve()
    manifest = _dataset_manifest(dataset)
    synthetic = _is_synthetic(manifest)
    if synthetic and not args.allow_synthetic:
        print(f"REFUSED: {dataset} describes itself as synthetic ({manifest.get('description')!r}). "
              "This script exists to measure REAL captures; re-run with --allow-synthetic to label it as such.",
              file=sys.stderr)
        return 2

    images = sorted(str(p) for p in (dataset / "images").glob("*.[jJ][pP][gG]"))
    if args.max_images:
        images = images[: args.max_images]
    if len(images) < 2:
        print(f"REFUSED: {len(images)} usable images in {dataset}/images", file=sys.stderr)
        return 2

    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    out_dir = (args.out or dataset / "runs" / f"multi_engine_{stamp}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if torch.cuda.is_available() else None
    report: dict[str, Any] = {
        "dataset": {"path": str(dataset), "identity": manifest.get("identity") or manifest.get("dataset"),
                    "declared_synthetic": synthetic, "image_count": len(images),
                    "pair_strategy": args.pairs, "min_inliers": args.min_inliers},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torch_cuda": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
                        "device": device, "vram_total_mb": vram_total,
                        "platform": platform.platform(), "processor": platform.processor(),
                        "cpu_count": os.cpu_count(), "ram_total_mb": _total_ram_mb(),
                        "process_memory_at_start_mb": _process_memory_mb()},
    }

    intrinsics, covisibility, camera_provenance = _colmap_intrinsics(dataset, images)
    report["dataset"]["intrinsics_source"] = ("dataset sparse/cameras.txt" if intrinsics else "unavailable")
    report["dataset"]["camera_provenance"] = camera_provenance
    report["dataset"]["intrinsics_known_for"] = len([p for p in images
                                                     if p in intrinsics or Path(p).name in intrinsics])

    pairs = _pair_strategy(images, args.pairs)
    print(f"[stage 1] {len(images)} images, {len(pairs)} pairs ({args.pairs})", flush=True)
    stage1 = _stage1_registration(images, intrinsics, pairs, args.min_inliers)
    if stage1.get("status") != "measured":
        report["stage1_registration"] = stage1
        out = out_dir / "report.json"
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(stage1, indent=2)[:2000])
        return 3

    merged = stage1.pop("merged")
    # Observations from every engine are merged into one report; each row names the engine
    # that produced it (its architecture id), so the per-engine statistics stay separate.
    rows = _pair_rows(merged, args.min_inliers)
    by_engine: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_engine.setdefault(row["engine"], []).append(row)
    verified_pairs = [r for r in rows if r["verified"] and r["inliers"] and r["inliers"] >= args.min_inliers]
    # one row per image pair (prefer the engine with more inliers, record both)
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for r in verified_pairs:
        key = tuple(sorted((r["a"], r["b"])))
        if key not in best or (r["inliers"] or 0) > (best[key]["inliers"] or 0):
            best[key] = r
    graph = _camera_graph(images, list(best.values()), args.min_inliers)
    gt = _gt_covisibility_score(images, [(r["a"], r["b"]) for r in best.values()], covisibility)

    # Is the cycle disagreement a property of the pair poses or of the estimator? A
    # relative rotation does not depend on the world gauge, so the reference model can
    # score every pair directly.
    from perception.camera_pose_graph import compare_pair_rotations, solve_pose_graph

    ref_poses, ref_provenance = _reference_poses(dataset)
    ref_compare = (compare_pair_rotations(list(best.values()), ref_poses) if ref_poses
                   else {"status": "unavailable", "reason": ref_provenance.get("reason")})
    pose_edges = [{"a": r["a"], "b": r["b"], "R": r["relative_pose"]["R"],
                   "t_unit": r["relative_pose"].get("t_unit"), "inliers": r["inliers"]}
                  for r in best.values() if r.get("relative_pose")]
    pose_graph = solve_pose_graph(images, pose_edges, reference=ref_poses or None)
    bridge_corroboration = _bridge_corroboration(
        pose_graph,
        [{"a": r["a"], "b": r["b"], "R": r["relative_pose"]["R"], "inliers": r["inliers"]}
         for r in best.values() if r.get("relative_pose")],
        reference=ref_poses or None)  # report-only scoring; acceptance stays measured-only
    try:
        bundle_adjustment = _bundle_adjustment_stage(images, list(best.values()), intrinsics,
                                                     pose_graph, ref_poses or None,
                                                     bridge_corroboration)
    except Exception as exc:  # recorded honestly; the pose-graph verdict stands alone
        bundle_adjustment = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    _rejected = {frozenset((Path(r["a"]).name, Path(r["b"]).name))
                 for r in (pose_graph.get("rejected_edges") or [])}
    _accepted = [(r["a"], r["b"]) for r in best.values() if r.get("relative_pose")
                 and frozenset((Path(r["a"]).name, Path(r["b"]).name)) not in _rejected]
    bridge_diagnostics = _bridge_diagnostics(
        bridge_corroboration, bundle_adjustment.get("bridge_track_evidence"),
        _pose_graph_groups(_accepted, images), bundle_adjustment.get("unobservable_cameras"),
        reference_available=bool(ref_poses))
    for _r in rows:  # coordinates served their purpose; do not bloat the report with them
        _r.pop("inlier_points_a", None)
        _r.pop("inlier_points_b", None)
    report["stage1_registration"] = {
        "status": "measured",
        "wall_s": stage1["wall_s"],
        "matching_engines": stage1["matching_engines"],
        "available_engines": stage1["available_engines"],
        "engine_executions": stage1["engine_executions"],
        "pairs_requested": len(pairs),
        "per_engine": {eid: {
            "n_verified_pairs": len(v),
            "median_inliers": sorted(r["inliers"] for r in v)[len(v) // 2] if v else None,
            "median_inlier_ratio": round(sorted(r["inlier_ratio"] for r in v)[len(v) // 2], 4) if v else None,
            "median_epipolar_residual_px": (round(sorted(r["epipolar_residual_median_px"] for r in v)[len(v) // 2], 4)
                                            if v else None),
            "pairs": v,
        } for eid, v in sorted(by_engine.items())},
        "verified_image_pairs": len(best),
        "camera_graph": graph,
        "gt_covisibility": gt,
        "reference_model": ref_provenance,
        "reference_pose_comparison": ref_compare,
        "pose_graph": pose_graph,
        "bridge_corroboration": bridge_corroboration,
        "bridge_diagnostics": bridge_diagnostics,
        "bundle_adjustment": bundle_adjustment,
    }
    print(f"[stage 1] verified {len(best)}/{len(pairs)} pairs; components={graph['n_components']}", flush=True)
    if ref_compare.get("status") == "measured":
        print(f"[stage 1] pair rotation vs reference: median "
              f"{ref_compare['median_rotation_error_deg']} deg over {ref_compare['pairs_compared']} pairs", flush=True)
    if pose_graph.get("status") == "optimised":
        pc = pose_graph.get("reference_comparison") or {}
        print(f"[stage 1] pose graph: {pose_graph['edges_accepted']}/{pose_graph['edges_given']} edges, "
              f"camera rotation error median {(pc.get('rotation_error_deg') or {}).get('median')} deg", flush=True)
    ba = bundle_adjustment
    print(f"[stage 1] bundle adjustment: status={ba.get('status')} "
          f"reprojection {ba.get('initial_median_reprojection_px')}px -> {ba.get('final_median_reprojection_px')}px "
          f"({ba.get('seconds')}s)", flush=True)

    if not args.skip_production:
        print("[stage 2] production evidence-world run (all engines + matrix + world)", flush=True)
        from apps.api.evidence_world_stage import (
            MULTI_ENGINE_EVIDENCE_FILE,
            evidence_root,
            run_for_job,
        )

        base = out_dir
        job_id = f"real-{stamp}"
        t0 = time.perf_counter()
        facts = run_for_job(team_id="local", world_id="south-building", job_id=job_id,
                            sources=images, base=base, detection="legacy")
        run_dir = evidence_root("local", "south-building", job_id, base=base)
        me = facts.get("multi_engine") or {}
        report["stage2_production_run"] = {
            "job_id": job_id,
            "run_dir": str(run_dir),
            "wall_s": round(time.perf_counter() - t0, 2),
            "status": facts.get("status"),
            "world_ir": facts.get("world_ir"),
            "multi_engine_status": me.get("status"),
            "engines_run": me.get("engines_run"),
            "engine_executions": me.get("engine_executions"),
            #: Pre-flight PC-aware plan: why each engine ran, was deferred for
            #: VRAM, skipped for an unmet dependency, or was unavailable.
            "execution_plan": me.get("execution_plan"),
            "vram_peak_mb": me.get("vram_peak_mb"),
            "n_observations": me.get("n_observations"),
            "matrix_import": {k: v for k, v in (me.get("matrix_import") or {}).items()
                              if k in ("status", "n_observations_imported", "n_observations_already_present",
                                       "n_run_records", "engine_statuses")},
            "lineage": facts.get("multi_engine_evidence"),
            "detection_pipeline": (facts.get("detection_pipeline") or {}).get("mode"),
        }
        print(f"[stage 2] status={facts.get('status')} world={((facts.get('world_ir') or {}).get('status'))}", flush=True)

        world = facts.get("world_ir") or {}
        if world.get("status") == "persisted":
            print("[stage 3] fresh-process reload", flush=True)
            child = subprocess.run([sys.executable, "-c", _RELOAD_SNIPPET, str(run_dir),
                                    world["version_id"], str(run_dir / MULTI_ENGINE_EVIDENCE_FILE)],
                                   cwd=str(REPO), capture_output=True, text=True, timeout=300)
            child_ok = child.returncode == 0
            parsed: dict[str, Any] = {}
            if child_ok:
                try:
                    parsed = json.loads(child.stdout.strip().splitlines()[-1])
                except (ValueError, IndexError):
                    child_ok = False
            report["stage3_reload"] = {
                "status": "verified" if (child_ok and parsed.get("matches_lineage_file")
                                         and parsed.get("has_lineage") and not parsed.get("problems")) else "failed",
                "fresh_process": True,
                "returncode": child.returncode,
                "stderr_tail": child.stderr.strip().splitlines()[-5:] if child.stderr else [],
                "child": parsed,
                "parent_lineage_engine_statuses": (facts.get("multi_engine_evidence") or {}).get("engine_statuses"),
            }
        else:
            report["stage3_reload"] = {"status": "not_run",
                                       "reason": f"no world was persisted ({world.get('status')}: {world.get('reason')})"}

    acc = report["stage1_registration"]
    report["acceptance"] = {
        "real_dataset": not synthetic,
        "real_images": len(images),
        "verified_pair_graph": acc["verified_image_pairs"] > 0,
        "single_connected_camera_group": acc["camera_graph"]["n_components"] == 1,
        "cycle_consistency_measured": acc["camera_graph"]["triangles_checked"] > 0,
        "pair_rotations_compared_to_reference": acc["reference_pose_comparison"].get("status") == "measured",
        "pose_graph_solved": acc["pose_graph"].get("status") == "optimised",
        "pose_graph_camera_error_measured": ((acc["pose_graph"].get("reference_comparison") or {})
                                             .get("status") == "measured"),
        "bundle_adjustment_measured": (acc.get("bundle_adjustment") or {}).get("status") == "optimised",
        "bridges_corroborated": (acc.get("bridge_corroboration") or {}).get("status") in ("verified", "no_bridges"),
        "world_lineage_reload": (report.get("stage3_reload") or {}).get("status") == "verified",
        "not_claimed": ["metric scale", "survey accuracy", "depth accuracy (no ground-truth depth)",
                        "architectural entity accuracy (no surveyed ground truth)"],
    }
    report["environment"]["process_memory_at_end_mb"] = _process_memory_mb()
    out = out_dir / "report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("dataset", "acceptance")}, indent=2, default=str))
    print("process memory:", json.dumps(report["environment"]["process_memory_at_end_mb"]))
    print("report:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
