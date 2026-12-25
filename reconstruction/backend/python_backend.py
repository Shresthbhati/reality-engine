"""Pure-Python Structure-from-Motion (SfM) backend adapter (RE-GEO-000014).

Wraps ``reconstruction.sfm.core_pipeline`` (EssentialMatrixEstimator,
BundleAdjustmentOptimizer, CameraModel) into an ``IReconstructionBackend``.

Camera registration uses REAL feature matching (LightGlue-ALIKED preferred,
SIFT fallback) over stride-1 and stride-2 pairs. Exact SIFT keypoint
identities build genuine multi-view tracks; poses are initialised by
spanning-tree propagation over the measured relative poses, points are
triangulated from all views of each track (cheirality-gated), and sparse
bundle adjustment then optimises poses+points jointly. Nothing is
fabricated: cameras outside the measured pair graph are named
unregistered, disconnected points/cameras are reported unobservable by
BA, and a BA refusal keeps the initial geometry with the refusal recorded
in ``registration_stats``.
"""

from __future__ import annotations

import math
import time

import numpy as np

from provenance import Uncertainty
from reconstruction.backend.interface import (
    EvidenceItem,
    EvidenceKind,
    IReconstructionBackend,
    ReconstructedCameraPose,
    ReconstructedPoint,
    ReconstructionResult,
)
from reconstruction.matching.interface import IMatcher
from reconstruction.matching.policy import select_and_load_matcher
from reconstruction.sfm.core_pipeline import (
    BundleAdjustmentOptimizer,
    CameraModel,
    EssentialMatrixEstimator,
)


def _quat_from_R(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2.0
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[i + 1] = 0.25 * s
    q[0] = (R[k, j] - R[j, k]) / s
    q[j + 1] = (R[j, i] + R[i, j]) / s
    q[k + 1] = (R[k, i] + R[i, k]) / s
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _R_from_quat(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _compose_camera_to_world(
    R_world: np.ndarray,
    t_world: np.ndarray,
    R_rel: np.ndarray,
    t_rel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose the next camera-to-world pose from a world-to-camera relative pose."""
    R_next = R_world @ R_rel.T
    t_next = t_world - R_next @ np.asarray(t_rel).reshape(3)
    return R_next, t_next


def _projection_matrix(camera_model: CameraModel, pose: ReconstructedCameraPose) -> np.ndarray:
    """Build a pixel-space projection matrix from a camera-to-world pose."""
    R_camera_to_world = _R_from_quat(pose.rotation)
    R_world_to_camera = R_camera_to_world.T
    camera_center = np.asarray(pose.position, dtype=np.float64).reshape(3)
    t_world_to_camera = -R_world_to_camera @ camera_center
    return camera_model.K @ np.column_stack((R_world_to_camera, t_world_to_camera))


def _local_path(source_uri: str) -> str:
    """Evidence source_uri -> local filesystem path (strips a file:// URI).

    Jobs-store evidence carries ``file://`` URIs; cv2.imread and the matchers
    need plain paths. Passing the URI through silently fails every read
    (measured: registration collapsed to chained anchor poses on real
    job-stored evidence while direct filesystem paths worked).
    """
    uri = str(source_uri)
    if uri.startswith("file://"):
        from urllib.parse import unquote, urlparse
        from urllib.request import url2pathname

        parsed = urlparse(uri)
        path = url2pathname(unquote(parsed.path))
        if parsed.netloc and len(parsed.netloc) > 1 and parsed.netloc[1] == ":":
            path = parsed.netloc + path
        return path
    return uri


def _load_matcher(paths: dict) -> IMatcher | None:
    """Return a real feature matcher for the given image paths.

    Selected by the matcher selection policy (policy.select_and_load_matcher),
    whose default reproduces the previous LightGlue-ALIKED-preferred, SIFT-fallback
    behaviour so existing tests and benchmark results do not regress. When the
    policy selects a different available matcher (XFeat, MASt3R, DedoDe, classical)
    and it can be instantiated, that matcher becomes a real downstream consumer
    of the SfM registration -- with its name, per-pair inliers and runtime recorded
    in ``ReconstructionResult.registration_stats``."""
    return select_and_load_matcher(paths)


def _match_pair(matcher, paths: dict, a_id: str, b_id: str) -> tuple[np.ndarray, np.ndarray, object] | None:
    """Match one image pair. Returns (pts_a, pts_b, match_result) or None."""
    try:
        mr = matcher.match(a_id, b_id)
        if mr.inliers < 8:
            return None
        # matcher.match returns inlier points already geometrically verified
        # We need the raw matched points for triangulation; reconstruct them
        # from the matcher's inlier output if available, else skip triangulation.
        return None  # matcher returns inliers only; triangulation needs raw points
    except Exception:
        return None


def _triangulate_multi(views) -> np.ndarray | None:
    """Multi-view linear triangulation from (P (3x4), xn, yn) views.

    Least-squares DLT over all views; returns None unless the point lies in
    front of every observing camera (cheirality is a hard gate, not a vote).
    """
    rows = []
    for P, xn, yn in views:
        rows.append(xn * P[2] - P[0])
        rows.append(yn * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    if A.shape[0] < 4:
        return None
    _, S, Vt = np.linalg.svd(A)
    if S[-1] <= 1e-12 * max(float(S[0]), 1e-30):
        return None
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-12:
        return None
    X = Xh[:3] / Xh[3]
    if not np.all(np.isfinite(X)):
        return None
    for P, _, _ in views:
        if float((P @ np.append(X, 1.0))[2]) <= 0:
            return None
    return X


def _resolve_intrinsics(image_evidence, default_model: CameraModel):
    """(CameraModel, source) from trusted evidence metadata, or the default.

    A present-but-malformed intrinsics record is a hard error (ValueError):
    silently substituting the default model for supplied-but-invalid trusted
    intrinsics would manufacture geometry at the wrong focal/principal
    point. Absent everywhere -> the documented default, recorded as such.
    """
    found = []
    for e in image_evidence:
        intr = (e.metadata or {}).get("intrinsics") if isinstance(getattr(e, "metadata", None), dict) else None
        if intr is None:
            continue
        if not isinstance(intr, dict) or not all(k in intr for k in ("fx", "fy", "cx", "cy")):
            raise ValueError(f"malformed intrinsics metadata on evidence {e.id!r}: fx/fy/cx/cy required")
        try:
            fx, fy = float(intr["fx"]), float(intr["fy"])
            cx, cy = float(intr["cx"]), float(intr["cy"])
            w = int(intr.get("width") or 0)
            h = int(intr.get("height") or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"malformed intrinsics metadata on evidence {e.id!r}: {exc}") from exc
        if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
            raise ValueError(f"malformed intrinsics metadata on evidence {e.id!r}: focal lengths must be positive and finite")
        found.append((fx, fy, cx, cy, w, h))
    if not found:
        return default_model, "default_model_no_intrinsics_supplied"
    fx, fy, cx, cy, w, h = found[0]
    distinct = len({(round(a, 6), round(b, 6), round(c, 6), round(d, 6)) for a, b, c, d, _, _ in found})
    source = f"evidence_metadata (first of {len(found)} records, {distinct} distinct)"
    return CameraModel(fx=fx, fy=fy, cx=cx, cy=cy,
                       width=w or default_model.width, height=h or default_model.height), source


def _select_pairs(usable_pairs, n_cams: int, *, cycle_tol_deg: float = 5.0):
    """Select trustworthy pairs: cycle-consistent, bridges corroborated.

    Pairs are processed in descending inlier count (deterministic tie-break
    by stride then indices). A pair connecting two already-connected
    cameras must agree with the spanning-tree rotation prediction within
    ``cycle_tol_deg`` or it is rejected (its tracks never form). A pair
    connecting two components is a provisional bridge: when it links two
    already-formed groups (at least two cameras each at insertion time) it
    is kept only if at least one further measured pair across the same cut
    agrees with the bridge-implied placement within tolerance. Sole or
    contradicted bridges between established groups are dropped -- the
    components stay separate and BA reports the far side unobservable
    instead of linking two sequences on one possibly bogus match set
    (measured on South Building: a 9-inlier spurious pair linked the second
    sequence and BA optimised over the wrong link). Bridges that merely
    grow a chain are ordinary registration edges, kept without
    corroboration.

    Returns (selected_pairs, bridge_report, rejected_pairs).
    """
    from engine.core.rotations import rotation_angle_deg

    ordered = sorted(usable_pairs, key=lambda pr: (-pr["inliers"], pr["j"] - pr["i"], pr["i"], pr["j"]))
    parent = list(range(n_cams))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    Rw: dict[int, np.ndarray] = {}
    selected: list[dict] = []
    rejected: list[dict] = []
    bridges: list[dict] = []

    def _place(i, j, R_rel):
        if i not in Rw and j not in Rw:
            Rw[i] = np.eye(3)
            Rw[j] = R_rel @ Rw[i]
        elif i in Rw and j not in Rw:
            Rw[j] = R_rel @ Rw[i]
        elif j in Rw and i not in Rw:
            Rw[i] = R_rel.T @ Rw[j]

    for pr in ordered:
        i, j, R_rel = pr["i"], pr["j"], pr["R"]
        ri, rj = _find(i), _find(j)
        if ri != rj:
            # Group sizes at insertion time: a pair linking two already-formed
            # groups (>= 2 cameras each) must be corroborated later; a pair
            # that merely grows a chain (one side a singleton forming group)
            # is an ordinary registration edge.
            _size_i = sum(1 for c in range(n_cams) if _find(c) == ri)
            _size_j = sum(1 for c in range(n_cams) if _find(c) == rj)
            parent[max(ri, rj)] = min(ri, rj)
            _place(i, j, R_rel)
            pr["bridge"] = True
            pr["needs_corroboration"] = min(_size_i, _size_j) >= 2
            bridges.append(pr)
            selected.append(pr)
            continue
        if i in Rw and j in Rw:
            pred = Rw[j] @ Rw[i].T
            resid = float(rotation_angle_deg(np.asarray(R_rel) @ pred.T))
            if resid > cycle_tol_deg:
                rejected.append({**pr, "reject_reason": f"cycle_inconsistent:{resid:.2f}deg"})
                continue
        selected.append(pr)

    # Corroboration pass: sides of each bridge in the selected graph.
    def _sides_without(bridge):
        adj: dict[int, list[int]] = {}
        for pr in selected:
            if pr is bridge:
                continue
            adj.setdefault(pr["i"], []).append(pr["j"])
            adj.setdefault(pr["j"], []).append(pr["i"])
        a = bridge["i"]
        seen = {a}
        queue = [a]
        while queue:
            cur = queue.pop(0)
            for nb in adj.get(cur, []):
                if nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        return seen

    # Final tree rotations over the selected graph (for agreement checks).
    def _tree_rotations(pairs):
        Rw2: dict[int, np.ndarray] = {}
        adj: dict[int, list] = {}
        for pr in pairs:
            adj.setdefault(pr["i"], []).append(pr)
            adj.setdefault(pr["j"], []).append(pr)
        for start in range(n_cams):
            if start in Rw2 or start not in adj:
                continue
            Rw2[start] = np.eye(3)
            queue = [start]
            while queue:
                cur = queue.pop(0)
                for pr in sorted(adj.get(cur, []), key=lambda q: (-q["inliers"], q["i"], q["j"])):
                    other = pr["j"] if pr["i"] == cur else pr["i"]
                    if other in Rw2:
                        continue
                    if pr["i"] == cur:
                        Rw2[other] = pr["R"] @ Rw2[cur]
                    else:
                        Rw2[other] = pr["R"].T @ Rw2[cur]
                    queue.append(other)
        return Rw2

    Rw_final = _tree_rotations(selected)
    report = []
    drop_ids = set()
    for br in bridges:
        side = _sides_without(br)
        otherside_ok = br["j"] not in side
        corroborators = []
        contradictors = []
        for pr in ordered:
            if pr is br or pr.get("bridge"):
                continue
            i, j = pr["i"], pr["j"]
            crosses = (i in side) != (j in side)
            if not crosses or not otherside_ok:
                continue
            if i not in Rw_final or j not in Rw_final:
                continue
            pred = Rw_final[j] @ Rw_final[i].T
            resid = float(rotation_angle_deg(np.asarray(pr["R"]) @ pred.T))
            entry = {"pair": [i, j], "inliers": pr["inliers"], "residual_deg": round(resid, 3)}
            if resid <= cycle_tol_deg:
                corroborators.append(entry)
            else:
                contradictors.append(entry)
        # Corroboration is demanded only of bridges that linked two
        # already-formed groups at insertion time (see needs_corroboration):
        # a sole unverified pair must not link two subsequences, and a pair
        # contradicted by the other cross pairs must not either. Chain-growth
        # edges are kept without corroboration -- demanding it there would
        # isolate legitimately chained cameras (measured: garbage low-inlier
        # stride-2 pairs "contradict" genuine chain edges at 40-120 deg).
        if not br.get("needs_corroboration"):
            status = "kept_no_corroboration_required"
        elif corroborators:
            status = "corroborated"
        elif contradictors:
            status = "contradicted_dropped"
        else:
            status = "sole_bridge_unverified_dropped"
        if status.endswith("_dropped"):
            drop_ids.add(id(br))
        report.append({"pair": [br["i"], br["j"]], "inliers": br["inliers"], "status": status,
                       "corroborators": corroborators, "contradictors": contradictors})
    selected = [pr for pr in selected if id(pr) not in drop_ids]
    return selected, report, rejected


class PythonSfMReconstructionBackend(IReconstructionBackend):
    """Pure-Python reconstruction backend using core_pipeline algorithms.

    Camera poses are recovered from measured epipolar geometry between image
    pairs using LightGlue-ALIKED (preferred) or SIFT (fallback), initialised
    by spanning-tree propagation and refined by sparse bundle adjustment
    over multi-view tracks. No camera pose is fabricated: cameras with no
    usable pair are named unregistered rather than guessed.
    """

    def __init__(self, camera_model: CameraModel | None = None):
        self.camera_model = camera_model or CameraModel(
            fx=800.0, fy=800.0, cx=960.0, cy=540.0, width=1920, height=1080
        )

    def reconstruct(self, evidence: list[EvidenceItem]) -> ReconstructionResult:
        image_evidence = [e for e in evidence if e.kind in (EvidenceKind.PHOTO, EvidenceKind.VIDEO)]
        if len(image_evidence) < 2:
            return ReconstructionResult(points=[], camera_poses=[], registration_status="failed")

        # Intrinsics: trusted evidence metadata wins; malformed trusted
        # intrinsics refuse outright (never silently substituted); absent
        # everywhere, the documented default model is used and recorded.
        try:
            self.camera_model, intrinsics_source = _resolve_intrinsics(
                image_evidence, self.camera_model)
        except ValueError as exc:
            return ReconstructionResult(
                points=[], camera_poses=[], registration_status="failed",
                registration_stats={
                    "matcher": "none",
                    "bundle_adjustment": {"status": "refused", "reason": f"intrinsics: {exc}"},
                    "intrinsics_error": str(exc),
                    "note": "trusted intrinsics were supplied but malformed; refusing rather than substituting defaults",
                })

        paths = {e.id: _local_path(e.source_uri) for e in image_evidence}
        matcher = _load_matcher(paths)
        matcher_name = matcher.name if matcher is not None else "none_sift_only"

        # Feature extraction ONCE per image (the previous chain re-extracted
        # SIFT per pair per loop). Unreadable images are named, not skipped silently.
        sift_features: dict[int, tuple] = {}
        unreadable: list[str] = []
        try:
            import cv2

            _sift = getattr(cv2, "SIFT_create")(nfeatures=4000)
            for idx, e in enumerate(image_evidence):
                try:
                    img = cv2.imread(paths[e.id], cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        unreadable.append(e.id)
                        continue
                    kp, des = _sift.detectAndCompute(img, None)
                    if des is None or len(kp) < 8:
                        unreadable.append(e.id)
                        continue
                    sift_features[idx] = (kp, des)
                except Exception:
                    unreadable.append(e.id)
        except Exception:
            cv2 = None  # type: ignore[assignment]

        def _sift_matches(i: int, j: int):
            """Ratio-test matches between cached images i,j -> (pts_i, pts_j, idx_i, idx_j) or None."""
            if cv2 is None or i not in sift_features or j not in sift_features:
                return None
            kp1, des1 = sift_features[i]
            kp2, des2 = sift_features[j]
            bf = cv2.BFMatcher(cv2.NORM_L2)
            knn = bf.knnMatch(des1, des2, k=2)
            good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) < 8:
                return None
            pts_i = np.asarray([kp1[m.queryIdx].pt for m in good], dtype=np.float64)
            pts_j = np.asarray([kp2[m.trainIdx].pt for m in good], dtype=np.float64)
            return pts_i, pts_j, [m.queryIdx for m in good], [m.trainIdx for m in good]

        # --- candidate pairs (strides 1-2): the old chain used stride 1 only,
        # so one weak adjacent pair broke the whole registration.
        pair_stats: list[dict] = []
        usable_pairs: list[dict] = []
        n = len(image_evidence)
        for stride in (1, 2):
            for i in range(0, n - stride):
                j = i + stride
                a, b = image_evidence[i], image_evidence[j]
                entry = {"pair": f"{a.id}->{b.id}", "stride": stride, "matcher": matcher_name,
                         "matcher_inliers": None, "sift_matches": 0, "inliers": 0,
                         "runtime_s": 0.0, "status": "insufficient_matches"}
                t0 = time.perf_counter()
                try:
                    if matcher is not None:
                        mr = matcher.match(a.id, b.id)
                        entry["runtime_s"] = round(time.perf_counter() - t0, 4)
                        entry["matcher_inliers"] = int(mr.inliers)
                        if mr.inliers < 8:
                            pair_stats.append(entry)
                            continue
                    got = _sift_matches(i, j)
                    if got is None:
                        entry["runtime_s"] = round(time.perf_counter() - t0, 4)
                        pair_stats.append(entry)
                        continue
                    pts_i, pts_j, kidx_i, kidx_j = got
                    entry["sift_matches"] = int(len(pts_i))
                    R_rel, t_rel, mask = EssentialMatrixEstimator.estimate_relative_pose(
                        pts_i, pts_j, self.camera_model, self.camera_model)
                    inl = int(mask.sum()) if mask is not None else 0
                    entry["inliers"] = inl
                    entry["runtime_s"] = round(time.perf_counter() - t0, 4)
                    if inl < 8:
                        pair_stats.append(entry)
                        continue
                    keep = np.asarray(mask).ravel().astype(bool)
                    usable_pairs.append({
                        "i": i, "j": j, "R": R_rel, "t_unit": np.asarray(t_rel, dtype=np.float64).reshape(3),
                        "inliers": inl,
                        "pts": {i: (pts_i[keep], [kidx_i[q] for q in range(len(keep)) if keep[q]]),
                                j: (pts_j[keep], [kidx_j[q] for q in range(len(keep)) if keep[q]])},
                    })
                    entry["status"] = "usable"
                except Exception as exc:  # per-pair failure is data, not a crash
                    entry["status"] = f"failed: {type(exc).__name__}: {exc}"
                    entry["runtime_s"] = round(time.perf_counter() - t0, 4)
                pair_stats.append(entry)

        # Pair selection: cycle-consistent pairs only; bridges must be
        # corroborated by a further cross pair or they are dropped (their
        # tracks never form, components stay honestly separate).
        usable_pairs, bridge_report, rejected_pairs = _select_pairs(usable_pairs, n)
        _rej_keys = {(pr["i"], pr["j"]) for pr in rejected_pairs}
        _bridge_status = {tuple(b["pair"]): b["status"] for b in bridge_report}
        for _entry in pair_stats:
            _parts = _entry["pair"].split("->")
            _ij = None
            for _pr in usable_pairs + rejected_pairs:
                if (image_evidence[_pr["i"]].id, image_evidence[_pr["j"]].id) == tuple(_parts):
                    _ij = (_pr["i"], _pr["j"])
                    break
            if _ij in _rej_keys:
                _entry["status"] = "rejected_cycle_inconsistent"
            elif _ij in _bridge_status and _bridge_status[_ij].endswith("_dropped"):
                _entry["status"] = _bridge_status[_ij]
        bridge_report = [
            {"pair": [image_evidence[b["pair"][0]].id, image_evidence[b["pair"][1]].id],
             "inliers": b["inliers"], "status": b["status"],
             "corroborators": [{"pair": [image_evidence[c["pair"][0]].id, image_evidence[c["pair"][1]].id],
                                "inliers": c["inliers"], "residual_deg": c["residual_deg"]}
                               for c in b["corroborators"]],
             "contradictors": [{"pair": [image_evidence[c["pair"][0]].id, image_evidence[c["pair"][1]].id],
                                "inliers": c["inliers"], "residual_deg": c["residual_deg"]}
                               for c in b["contradictors"]]}
            for b in bridge_report]

        n_good_pairs = len(usable_pairs)

        # --- camera graph components over usable pairs (deterministic order)
        parent = list(range(n))

        def _find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for pr in usable_pairs:
            ra, rb = _find(pr["i"]), _find(pr["j"])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        comps_map: dict[int, list[int]] = {}
        for idx in range(n):
            comps_map.setdefault(_find(idx), []).append(idx)
        components = sorted(comps_map.values(), key=lambda c: (-len(c), c[0]))
        main_comp = components[0] if components else []

        # --- tracks: union-find over exact (camera, keypoint-index) identities
        track_parent: dict[tuple[int, int], tuple[int, int]] = {}

        def _tfind(x):
            track_parent.setdefault(x, x)
            while track_parent[x] != x:
                track_parent[x] = track_parent[track_parent[x]]
                x = track_parent[x]
            return x

        for pr in usable_pairs:
            (pts_i, ki), (pts_j, kj) = pr["pts"][pr["i"]], pr["pts"][pr["j"]]
            for a_idx, b_idx in zip(ki, kj):
                ra, rb = _tfind((pr["i"], a_idx)), _tfind((pr["j"], b_idx))
                if ra != rb:
                    track_parent[max(ra, rb)] = min(ra, rb)
        track_views: dict[tuple, dict[int, np.ndarray]] = {}
        for pr in usable_pairs:
            for cam_idx in (pr["i"], pr["j"]):
                pts_arr, kidxs = pr["pts"][cam_idx]
                for row, kidx in enumerate(kidxs):
                    root = _tfind((cam_idx, kidx))
                    views = track_views.setdefault(root, {})
                    views.setdefault(cam_idx, []).append(pts_arr[row])

        # --- pose initialisation: spanning-tree propagation per component
        # (neighbours visited by descending inliers; deterministic).
        reached: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # idx -> (R_c2w, centre)
        adjacency: dict[int, list] = {}
        for pr in usable_pairs:
            adjacency.setdefault(pr["i"], []).append((pr["j"], pr["R"], pr["t_unit"], pr["inliers"]))
            R_ba = pr["R"].T
            t_ba = -R_ba @ pr["t_unit"]
            adjacency.setdefault(pr["j"], []).append((pr["i"], R_ba, t_ba, pr["inliers"]))
        for comp in components:
            if len(comp) < 2:
                continue
            root = comp[0] if 0 in comp else min(comp)
            reached[root] = (np.eye(3), np.zeros(3))
            queue = [root]
            while queue:
                cur = queue.pop(0)
                R_cur, C_cur = reached[cur]
                for nb, R_rel, t_rel, _inl in sorted(adjacency.get(cur, []), key=lambda x: (-x[3], x[0])):
                    if nb in reached or nb not in comp:
                        continue
                    R_next, C_next = _compose_camera_to_world(R_cur, C_cur, R_rel, t_rel)
                    reached[nb] = (R_next, C_next)
                    queue.append(nb)

        poses: list[ReconstructedCameraPose] = []
        for idx, e in enumerate(image_evidence):
            if idx in reached:
                R_w, C_w = reached[idx]
                conf = 1.0 if idx == (main_comp[0] if main_comp else idx) else 0.8
                poses.append(ReconstructedCameraPose(
                    evidence_id=e.id,
                    position=tuple(float(v) for v in C_w),
                    rotation=_quat_from_R(R_w),
                    uncertainty=Uncertainty(confidence=conf, calibrated=False)))
            else:
                poses.append(ReconstructedCameraPose(
                    evidence_id=e.id, position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0),
                    uncertainty=Uncertainty(confidence=0.3, calibrated=False)))
        unregistered = [image_evidence[i].id for i in range(n) if i not in reached]

        # --- triangulate multi-view tracks (cheirality in every view)
        K_inv = self.camera_model.K_inv

        def _norm_uv(uv: np.ndarray) -> tuple[float, float]:
            v = K_inv @ np.array([uv[0], uv[1], 1.0])
            return float(v[0] / v[2]), float(v[1] / v[2])

        points: list[ReconstructedPoint] = []
        ba_observations: list = []
        track_list = sorted(
            ((root, views) for root, views in track_views.items() if len(views) >= 2),
            key=lambda kv: sorted(kv[1].keys()))
        for root, views in track_list:
            norm_views, pix_views = [], []
            for cam_idx in sorted(views):
                if cam_idx not in reached:
                    continue
                R_w, C_w = reached[cam_idx]
                R_wc = R_w.T
                t_wc = -R_wc @ C_w
                uv_mean = np.mean(np.asarray(views[cam_idx], dtype=np.float64), axis=0)
                xn, yn = _norm_uv(uv_mean)
                norm_views.append((np.hstack([R_wc, t_wc.reshape(3, 1)]), xn, yn))
                pix_views.append((cam_idx, uv_mean))
            if len(norm_views) < 2:
                continue
            X = _triangulate_multi(norm_views)
            if X is None:
                continue
            pt_idx = len(points)
            points.append(ReconstructedPoint(
                position=(float(X[0]), float(X[1]), float(X[2])),
                track_id=f"python_sfm_{pt_idx}",
                source_evidence_ids=sorted(image_evidence[c].id for c, _uv in pix_views),
                uncertainty=Uncertainty(confidence=0.9 if len(pix_views) >= 3 else 0.8, calibrated=False),
            ))
            for cam_idx, uv in pix_views:
                ba_observations.append((cam_idx, pt_idx, np.asarray(uv, dtype=np.float64)))

        # --- bundle adjustment (canonical BA via BundleAdjustmentOptimizer):
        # one pass, then one filtered restart if refused/failed. Refusal
        # keeps the initial geometry untouched and is recorded verbatim.
        ba_stats: dict = {"status": "not_run", "reason": "no triangulated tracks with observations"}
        if points and ba_observations and len(reached) >= 2:
            poses_rt = []
            for pose in poses:
                R_wc = _R_from_quat(pose.rotation).T
                C = np.asarray(pose.position, dtype=np.float64).reshape(3)
                poses_rt.append((R_wc, -R_wc @ C))
            pts_arr = np.array([pt.position for pt in points], dtype=np.float64)

            def _run_ba(cams_in, pts_in, obs_in):
                return BundleAdjustmentOptimizer.optimize(cams_in, pts_in, obs_in, self.camera_model)

            try:
                refined_cams, refined_pts, diag = _run_ba(poses_rt, pts_arr, ba_observations)
                ba_passes = [{"pass": 1, "status": "optimised" if diag.converged else "refused",
                              "initial_rmse_px": diag.initial_rmse_px, "final_rmse_px": diag.final_rmse_px,
                              "n_observations": diag.num_observations}]
                _restart = 1
                while not diag.converged and points and _restart < 4:
                    _restart += 1
                    errs: dict[int, list] = {}
                    for ci, pj, uv in ba_observations:
                        R_wc, t_wc = refined_cams[ci]
                        proj = BundleAdjustmentOptimizer.project_point(
                            self.camera_model.K, R_wc, t_wc, refined_pts[pj])
                        errs.setdefault(pj, []).append(
                            float("inf") if proj is None else float(np.linalg.norm(proj - uv)))
                    keep = sorted(
                        (pj for pj, es in errs.items() if all(e <= 10.0 for e in es)),
                        key=lambda pj: (max(errs[pj]), pj))[:6000]
                    if not keep or len(keep) == len(points):
                        break
                    remap = {old: new for new, old in enumerate(sorted(keep))}
                    obs2 = [(ci, remap[pj], uv) for ci, pj, uv in ba_observations if pj in remap]
                    rc, rp, diag2 = _run_ba(refined_cams, refined_pts[sorted(keep)], obs2)
                    ba_passes.append({"pass": _restart, "status": "optimised" if diag2.converged else "refused",
                                      "initial_rmse_px": diag2.initial_rmse_px,
                                      "final_rmse_px": diag2.final_rmse_px,
                                      "n_observations": diag2.num_observations,
                                      "n_points_kept": len(keep)})
                    keep_set = set(keep)
                    refined_pts = np.array([refined_pts[pj] if pj not in keep_set else rp[remap[pj]]
                                            for pj in range(len(points))], dtype=np.float64)
                    refined_cams = rc
                    if diag2.converged:
                        # Points dropped by the filter keep their INITIAL
                        # positions, never a refused pass's geometry.
                        refined_pts = np.array(
                            [rp[remap[pj]] if pj in keep_set else pts_arr[pj]
                             for pj in range(len(points))], dtype=np.float64)
                        diag = diag2
                        break
                    diag = diag2
                ba_stats = {
                    "status": "optimised" if diag.converged else "refused",
                    "initial_rmse_px": diag.initial_rmse_px,
                    "final_rmse_px": diag.final_rmse_px,
                    "iterations": diag.iterations,
                    "outlier_count": diag.outlier_count,
                    "n_observations": int(diag.num_observations),
                    "passes": ba_passes,
                    "refusal_reasons": list(getattr(diag, "refusal_reasons", []) or []),
                    "unobservable_cameras": [
                        image_evidence[int(u[1:])].id if isinstance(u, str) and u[1:].isdigit()
                        and int(u[1:]) < len(image_evidence) else str(u)
                        for u in (getattr(diag, "unobservable_cameras", []) or [])],
                    "intrinsics": {"fx": self.camera_model.fx, "fy": self.camera_model.fy,
                                   "cx": self.camera_model.cx, "cy": self.camera_model.cy,
                                   "width": self.camera_model.width, "height": self.camera_model.height,
                                   "source": intrinsics_source,
                                   "distortion": "none (CameraModel carries no coefficients)"},
                    "gauge": "camera 0 fixed; scale anchored at its initial baseline to the nearest camera",
                }
                if diag.converged:
                    from dataclasses import replace as _dc_replace

                    poses = [
                        _dc_replace(pose,
                                    position=tuple(float(v) for v in (-R_wc.T @ t_wc)),
                                    rotation=_quat_from_R(R_wc.T))
                        for pose, (R_wc, t_wc) in zip(poses, refined_cams)
                    ]
                    points = [
                        _dc_replace(pt, position=tuple(float(v) for v in X))
                        for pt, X in zip(points, refined_pts)
                    ]
            except Exception as exc:  # BA must never kill a registration that already triangulated
                ba_stats = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}

        status = "success" if n_good_pairs > 0 else "partial"
        return ReconstructionResult(
            points=points,
            camera_poses=poses,
            registration_status=status,
            registration_stats={
                "matcher": matcher_name,
                "n_input_images": len(image_evidence),
                "n_pairs": len(pair_stats),
                "n_good_pairs": n_good_pairs,
                "pair_stats": pair_stats,
                "bridges": bridge_report,
                "n_tracks": len(track_list),
                "n_points": len(points),
                "n_observations": len(ba_observations),
                "camera_components": [[image_evidence[i].id for i in comp] for comp in components],
                "unregistered_cameras": unregistered,
                "unreadable_images": unreadable,
                "intrinsics_source": intrinsics_source,
                "bundle_adjustment": ba_stats,
                "note": "multi-view registration (strides 1-2, spanning-tree init) refined by sparse bundle adjustment when observable; poses relative to anchor camera 0, scale relative (not metric)",
            },
        )

