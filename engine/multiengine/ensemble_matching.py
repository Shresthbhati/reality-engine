"""Matching ensemble: every matcher on the same photo pairs, scored against the COLMAP camera poses.

* Every matcher's correspondences are stored as an immutable hypothesis; the combinations add to them.
* A correspondence is scored by its Sampson distance to the epipolar geometry of the COLMAP poses, in pixels.
  Those poses are multi-view geometry estimated from SIFT, not a survey.
* A pose that cannot be estimated counts as 180 degrees wrong; it is never dropped from a score.
* The two combinations use no reference pose: ``pooled`` is the union of all correspondences, ``most_inliers``
  takes, per pair, the matcher whose own essential matrix has the most inliers.
* SuperGlue and LightGlue share SuperPoint keypoints, so their agreement is not independent evidence.

    REALITY_DEV_MODE=1 python -m engine.multiengine.ensemble_matching
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from engine.multiengine import ensemble as ens
from engine.multiengine import hub_models as hub

# a subfolder: the reports beside it are depth runs, read as such by GET /api/engines/ensemble
REPORT = ens.ROOT / "benchmarks" / "ensemble" / "matching" / "south_building.json"
MATCHERS = ("superglue", "lightglue_superpoint", "lightglue_disk", "efficientloftr", "raft_small", "raft_large")
# All fixed before any score was seen.
_GAPS = (1, 3)          # photo pairs: neighbours, and a wider baseline
_MIN_SHARED = 100       # COLMAP points both photos observe, or the pair does not overlap
_INLIER_PX = 2.0        # a correspondence this close to the reference epipolar geometry is an inlier
_RANSAC_PX = 1.0
_FB_PX = 1.0            # optical flow counts as a correspondence only if the backward flow returns this close
_STRIDE = 8


def references() -> tuple[dict, dict]:
    """``{photo name: (R, t, camera id, observed point ids)}`` and ``{camera id: (width, f, cx, cy, k)}``."""
    rows = ens.colmap_rows("images.txt")
    images = {}
    for head, observed in zip(rows[::2], rows[1::2]):
        head = head.split()
        w, x, y, z = map(float, head[1:5])
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        images[head[9]] = (rotation, np.array(head[5:8], float), head[8], set(observed.split()[2::3]) - {"-1"})
    cameras = {}
    for line in ens.colmap_rows("cameras.txt"):
        ident, model, width, _, *params = line.split()
        if model != "SIMPLE_RADIAL":
            raise ValueError(f"camera model {model} is not handled")
        cameras[ident] = (float(width), *map(float, params))
    return images, cameras


def normalise(points: np.ndarray, camera: tuple, width: int) -> tuple[np.ndarray, float]:
    """(undistorted normalised coordinates, focal length in this photo's pixels)."""
    full, f, cx, cy, k = camera
    scale = width / full
    matrix = np.array([[f * scale, 0, cx * scale], [0, f * scale, cy * scale], [0, 0, 1]])
    if not len(points):
        return np.zeros((0, 2)), f * scale
    return cv2.undistortPoints(np.asarray(points, float).reshape(-1, 1, 2), matrix, np.array([k, 0, 0, 0.0])).reshape(-1, 2), f * scale


def sampson(x0: np.ndarray, x1: np.ndarray, rotation: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Sampson distance, in normalised units, of each correspondence to the pose ``x1 ~ R x0 + t``."""
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    essential = tx @ rotation / max(np.linalg.norm(t), 1e-12)
    a, b = np.c_[x0, np.ones(len(x0))], np.c_[x1, np.ones(len(x1))]
    line1, line0 = a @ essential.T, b @ essential
    top = np.abs(np.sum(b * line1, 1))
    return top / np.sqrt(np.maximum((line1[:, :2] ** 2).sum(1) + (line0[:, :2] ** 2).sum(1), 1e-24))


def estimate_pose(x0: np.ndarray, x1: np.ndarray, focal: float) -> tuple[np.ndarray, np.ndarray, int] | None:
    """(R, t, inliers) from correspondences alone, or None."""
    if len(x0) < 8:
        return None
    cv2.setRNGSeed(0)
    essential, mask = cv2.findEssentialMat(x0, x1, np.eye(3), cv2.RANSAC, 0.999, _RANSAC_PX / focal)
    if essential is None or essential.shape != (3, 3):
        return None
    inliers = int(mask.sum())
    _, rotation, t, _ = cv2.recoverPose(essential, x0, x1, np.eye(3), mask=mask.copy())
    return rotation, t.ravel(), inliers


def pose_errors(found: tuple | None, rotation: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """(rotation error, translation direction error) in degrees; (180, 180) when there is no pose."""
    if found is None:
        return 180.0, 180.0
    turn = np.clip((np.trace(found[0] @ rotation.T) - 1) / 2, -1, 1)
    along = np.clip(found[1] @ t / (np.linalg.norm(found[1]) * np.linalg.norm(t)), -1, 1)
    return float(np.degrees(np.arccos(turn))), float(np.degrees(np.arccos(along)))


def flow_matches(forward: np.ndarray, backward: np.ndarray, size0: tuple, size1: tuple) -> np.ndarray:
    """(N, 4) correspondences in photo pixels from flow fields on the adapter's working grid."""
    height, width = forward.shape[1:]
    ys, xs = np.mgrid[0:height:_STRIDE, 0:width:_STRIDE]
    start = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    end = start + forward[:, ys.ravel(), xs.ravel()].T
    inside = (end >= 0).all(1) & (end[:, 0] <= width - 1) & (end[:, 1] <= height - 1)
    start, end = start[inside], end[inside]
    at = np.rint(end).astype(int)
    keep = np.linalg.norm(end + backward[:, at[:, 1], at[:, 0]].T - start, axis=1) < _FB_PX
    scale0 = np.array([size0[0] / width, size0[1] / height])
    scale1 = np.array([size1[0] / width, size1[1] / height])
    return np.c_[start[keep] * scale0, end[keep] * scale1]


def correspondences(key: str, loaded: tuple, images: list[Image.Image]) -> np.ndarray:
    out = hub.infer(key, loaded, images)
    if hub.BY_KEY[key].task == "flow":
        backward = hub.infer(key, loaded, images[::-1])["flow"]
        return flow_matches(out["flow"], backward, images[0].size, images[1].size)
    return np.c_[out["keypoints0"], out["keypoints1"]]


def run_matchers(store: ens.HypothesisStore, keys: list[str], pairs: list[tuple[Path, Path]]) -> tuple[list[dict], dict]:
    """Per pair ``{model: (N, 4)}``, and ``{model: why it failed}``. One model at a time: one GPU."""
    out: list[dict] = [{} for _ in pairs]
    failed: dict[str, str] = {}
    shas = {p: hashlib.sha256(p.read_bytes()).hexdigest() for pair in pairs for p in pair}
    for key in keys:
        revision = hub.BY_KEY[key].revision
        loaded = None
        try:
            for index, pair in enumerate(pairs):
                sha = f"{shas[pair[0]]}+{shas[pair[1]]}"
                record = store.find(key, revision, sha)
                if record is None:
                    loaded = loaded or hub.load(key)
                    start = time.perf_counter()
                    found = correspondences(key, loaded, [Image.open(p).convert("RGB") for p in pair])
                    record = store.put(key, revision, sha, found, seconds=round(time.perf_counter() - start, 3))
                out[index][key] = store.depth(record).astype(float).reshape(-1, 4)
        except Exception as exc:  # noqa: BLE001 -- one matcher failing is recorded, the others still run
            failed[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
            for row in out:
                row.pop(key, None)
        finally:
            loaded = None
            ens._free()
    return out, failed


def score_pair(found: dict[str, np.ndarray], reference0: tuple, reference1: tuple, camera: tuple, width: int) -> dict:
    """``{source: scores}`` for every matcher and the two combinations on one pair."""
    rotation = reference1[0] @ reference0[0].T
    t = reference1[1] - rotation @ reference0[1]
    sources = dict(found)
    if len(found) > 1:
        sources["pooled"] = np.concatenate(list(found.values()))
    scores, own = {}, {}
    for key, matches in sources.items():
        x0, focal = normalise(matches[:, :2], camera, width)
        x1, _ = normalise(matches[:, 2:4], camera, width)
        pose = estimate_pose(x0, x1, focal)
        own[key] = pose[2] if pose else 0
        distance = sampson(x0, x1, rotation, t) * focal
        rot, trans = pose_errors(pose, rotation, t)
        scores[key] = {"matches": len(matches), "rotation_error_deg": rot, "translation_error_deg": trans,
                       "inlier_ratio": float((distance < _INLIER_PX).mean()) if len(matches) else 0.0,
                       "median_residual_px": float(np.median(distance)) if len(matches) else None}
    if len(found) > 1:
        chosen = max(found, key=own.get)
        scores["most_inliers"] = {**scores[chosen], "chosen": chosen}
    return scores


def summarise(rows: list[dict]) -> dict:
    """Medians over pairs per source. ``pose_under_5deg`` counts both errors, failures included."""
    out = {}
    for key in rows[0]:
        mine = [r[key] for r in rows]
        worst = np.array([max(m["rotation_error_deg"], m["translation_error_deg"]) for m in mine])
        residuals = [m["median_residual_px"] for m in mine if m["median_residual_px"] is not None]
        out[key] = {
            "median_matches": float(np.median([m["matches"] for m in mine])),
            "median_inlier_ratio": round(float(np.median([m["inlier_ratio"] for m in mine])), 4),
            "median_residual_px": round(float(np.median(residuals)), 3) if residuals else None,
            "median_rotation_error_deg": round(float(np.median([m["rotation_error_deg"] for m in mine])), 3),
            "median_translation_error_deg": round(float(np.median([m["translation_error_deg"] for m in mine])), 3),
            "pose_under_5deg": round(float((worst < 5).mean()), 4),
            "pose_under_10deg": round(float((worst < 10).mean()), 4),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", type=Path, default=Path.home() / ".reality_engine" / "hypotheses")
    args = ap.parse_args(argv)
    images, cameras = references()
    photos = sorted((ens.DATASET / "images").glob("*.[Jj][Pp][Gg]"))
    pairs = [(a, b) for gap in _GAPS for a, b in zip(photos, photos[gap:])
             if len(images[a.name][3] & images[b.name][3]) >= _MIN_SHARED]
    failed = {k: "weights not downloaded" for k in MATCHERS if not hub.downloaded(k)}
    keys = [k for k in MATCHERS if k not in failed]
    found, broke = run_matchers(ens.HypothesisStore(args.store), keys, pairs)
    failed.update(broke)
    rows = []
    for (a, b), mine in zip(pairs, found):
        if not mine:
            raise SystemExit(f"no matcher ran (failed: {failed})")
        rows.append(score_pair(mine, images[a.name], images[b.name], cameras[images[a.name][2]], Image.open(a).width))
    report = {
        "reference": "COLMAP camera poses (multi-view geometry from SIFT, not surveyed ground truth)",
        "status": "partial" if failed else "complete", "failed_branches": failed, "pairs": len(pairs),
        "settings": {"gaps": _GAPS, "min_shared_points": _MIN_SHARED, "inlier_px": _INLIER_PX,
                     "ransac_px": _RANSAC_PX, "flow_forward_backward_px": _FB_PX, "flow_stride": _STRIDE},
        "sources": summarise(rows),
        "per_pair": [{"photos": [a.name, b.name], "sources": row} for (a, b), row in zip(pairs, rows)],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_pair"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
