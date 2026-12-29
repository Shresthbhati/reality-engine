"""Cross-view object association for perception detections.

Two algorithms share one interface:

* :func:`associate_objects` -- Hungarian algorithm
  (``scipy.optimize.linear_sum_assignment``) over pairwise scores built from
  projected-box IoU (via ray CPA between camera rays through each box centre)
  plus appearance similarity (keypoint cosine).  Greedy one-to-one assignment
  per view pair, with non-commutative safety (A→B and B→A must agree) and an
  honesty rule: matches below the confidence threshold are recorded as
  ``asserted=False`` and are never silently merged.

* :func:`associate_objects_union_find` -- union-find fallback on a projected-box
  IoU threshold.  Used when appearance embeddings are unavailable.

Everything is deterministic and CPU-only: no neural inference, no model downloads.
Malformed input raises :class:`ValueError`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from engine.multiengine.detection_provider import Detection


@dataclass(frozen=True)
class Pose:
    """Camera pose: world position (m) and camera-to-world quaternion (x, y, z, w)."""

    position: Tuple[float, float, float]
    rotation: Tuple[float, float, float, float]

    def __post_init__(self) -> None:  # noqa: D401
        pos = tuple(float(v) for v in self.position)
        rot = tuple(float(v) for v in self.rotation)
        if not all(math.isfinite(v) for v in pos):
            raise ValueError(f"pose position must be finite, got {pos!r}")
        if not all(math.isfinite(v) for v in rot):
            raise ValueError(f"pose rotation must be finite, got {rot!r}")
        norm = math.sqrt(sum(v * v for v in rot))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError(
                f"pose rotation quaternion must be unit-norm, got norm {norm:.4f}"
            )
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "rotation", rot)


@dataclass(frozen=True)
class ObjectGroup:
    """A set of cross-view detections asserted to be the same physical object.

    ``asserted`` is False when the association evidence is below the confidence
    threshold -- the detections are grouped for the record but the identity is
    *not* asserted; callers must treat such groups as unconfirmed and never
    promote them to world entities without review.
    """

    object_id: str
    detections: List[Detection]
    confidence: float
    method: str  # "hungarian" | "union_find"
    consensus_score: float
    asserted: bool = True


#: Confidence floor below which a cross-view match is not asserted.
ASSOCIATION_CONFIDENCE_FLOOR = 0.50
#: Depth tolerance (m) for ray-CPA geometric agreement.
_CPA_TOLERANCE_M = 0.50
#: Default pinhole focal length (px) when intrinsics are not supplied; used only to
#  build rays for geometric agreement.  The score is monotone in CPA distance so the
#  exact focal length only rescales the tolerance.
_DEFAULT_FX = 1000.0
_DEFAULT_FY = 1000.0


def _rotation_matrix(quat_xyzw: Tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = quat_xyzw
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _camera_ray(
    pose: Pose,
    bbox: Tuple[float, float, float, float],
    fx: float = _DEFAULT_FX,
    fy: float = _DEFAULT_FY,
    cx: float | None = None,
    cy: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (origin, direction) of the camera ray through the bbox centre."""
    x1, y1, x2, y2 = bbox
    ux = 0.5 * (x1 + x2)
    vy = 0.5 * (y1 + y2)
    # Default principal point at image centre (assumes ~1000 px images); only rescales
    # ray angles -- confidence is monotone in CPA distance so exact intrinsics are not
    # needed for association ordering.
    img_cx = cx if cx is not None else 500.0
    img_cy = cy if cy is not None else 500.0
    dir_cam = np.array(
        [(ux - img_cx) / fx, (vy - img_cy) / fy, 1.0], dtype=np.float64
    )
    n = float(np.linalg.norm(dir_cam))
    if n < 1e-8 or not math.isfinite(n):
        raise ValueError(f"degenerate camera ray direction for bbox {bbox!r}")
    dir_cam = dir_cam / n
    R = _rotation_matrix(pose.rotation)
    dir_world = R @ dir_cam
    origin = np.array(pose.position, dtype=np.float64)
    return origin, dir_world


def _cpa_distance(
    origin_a: np.ndarray,
    dir_a: np.ndarray,
    origin_b: np.ndarray,
    dir_b: np.ndarray,
) -> float:
    """Closest-point-of-approach distance between two rays (world units)."""
    w0 = origin_a - origin_b
    a = float(np.dot(dir_a, dir_a))
    b = float(np.dot(dir_a, dir_b))
    c = float(np.dot(dir_b, dir_b))
    d = float(np.dot(dir_a, w0))
    e = float(np.dot(dir_b, w0))
    denom = a * c - b * b
    if denom < 1e-6:
        s_c = 0.0
        t_c = e / c if c > 1e-6 else 0.0
    else:
        s_c = (b * e - c * d) / denom
        t_c = (a * e - b * d) / denom
    p_a = origin_a + s_c * dir_a
    p_b = origin_b + t_c * dir_b
    return float(np.linalg.norm(p_a - p_b))


def _appearance_similarity(
    det_a: Detection, det_b: Detection
) -> Optional[float]:
    """Cosine similarity of keypoints, or None when unavailable for either."""
    ka = det_a.keypoints
    kb = det_b.keypoints
    if not ka or not kb or len(ka) != len(kb):
        return None
    va = np.asarray(ka, dtype=np.float64).reshape(-1)
    vb = np.asarray(kb, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-6 or nb < 1e-6:
        return None
    return float(np.dot(va, vb) / (na * nb))


def _pairwise_score(
    det_a: Detection,
    det_b: Detection,
    pose_a: Pose,
    pose_b: Pose,
) -> float:
    """Confidence in [0, 1] that det_a and det_b are the same physical object.

    Combines geometric agreement (ray CPA → projected-box overlap proxy) with
    appearance similarity (keypoint cosine).  Missing appearance is neutral
    (factor 1.0) so geometry-only association still works.

    Returns 0.0 when the ray intersection lies behind either camera (the two
    detections cannot be the same 3D point then), so parallel-view same-pixel
    pairs do not falsely merge.
    """
    origin_a, dir_a = _camera_ray(pose_a, det_a.bbox)
    origin_b, dir_b = _camera_ray(pose_b, det_b.bbox)
    w0 = origin_a - origin_b
    a = float(np.dot(dir_a, dir_a))
    b = float(np.dot(dir_a, dir_b))
    c = float(np.dot(dir_b, dir_b))
    d = float(np.dot(dir_a, w0))
    e = float(np.dot(dir_b, w0))
    denom = a * c - b * b
    if denom < 1e-6:
        s_c = 0.0
        t_c = e / c if c > 1e-6 else 0.0
    else:
        s_c = (b * e - c * d) / denom
        t_c = (a * e - b * d) / denom
    # Intersection must be in front of both cameras.
    if s_c <= 1e-3 or t_c <= 1e-3:
        return 0.0
    cpa = float(np.linalg.norm((origin_a + s_c * dir_a) - (origin_b + t_c * dir_b)))
    geometric = math.exp(-cpa / _CPA_TOLERANCE_M)
    geometric = max(0.0, min(1.0, geometric))

    app = _appearance_similarity(det_a, det_b)
    if app is not None:
        app = max(0.0, min(1.0, app))
        confidence = geometric ** 0.6 * app ** 0.4
    else:
        confidence = geometric
    return max(0.0, min(1.0, confidence))


def _group_id(detection_keys: List[str]) -> str:
    blob = "|".join(sorted(detection_keys))
    return "obj_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def _detection_key(view: str, det: Detection) -> str:
    return f"{view}|{det.label}|{det.bbox[0]:.1f},{det.bbox[1]:.1f},{det.bbox[2]:.1f},{det.bbox[3]:.1f}|{det.confidence:.3f}"


def _validate_inputs(
    detections_by_view: Dict[str, List[Detection]],
    camera_poses: Dict[str, Pose],
) -> None:
    if not isinstance(detections_by_view, dict) or not detections_by_view:
        raise ValueError("detections_by_view must be a non-empty dict of view -> detections")
    if not isinstance(camera_poses, dict) or not camera_poses:
        raise ValueError("camera_poses must be a non-empty dict of view -> Pose")
    for view, dets in detections_by_view.items():
        if not isinstance(dets, list):
            raise ValueError(f"detections for view {view!r} must be a list")
        for det in dets:
            if not isinstance(det, Detection):
                raise ValueError(
                    f"view {view!r} contains a non-Detection item: {type(det)!r}"
                )
    missing_poses = set(detections_by_view) - set(camera_poses)
    if missing_poses:
        raise ValueError(
            f"camera_poses missing for views: {sorted(missing_poses)}"
        )
    missing_dets = set(camera_poses) - set(detections_by_view)
    if missing_dets:
        raise ValueError(
            f"detections_by_view missing for views with poses: {sorted(missing_dets)}"
        )


def _hungarian_pairs(
    view_a: str,
    view_b: str,
    dets_a: List[Detection],
    dets_b: List[Detection],
    pose_a: Pose,
    pose_b: Pose,
) -> List[Tuple[int, int, float]]:
    """Run Hungarian assignment between detections of two views.

    Returns [(idx_a, idx_b, confidence)] for every assigned pair, sorted by
    descending confidence.  Empty detection lists yield no pairs.
    """
    if not dets_a or not dets_b:
        return []
    cost = np.zeros((len(dets_a), len(dets_b)), dtype=np.float64)
    for i, da in enumerate(dets_a):
        for j, db in enumerate(dets_b):
            conf = _pairwise_score(da, db, pose_a, pose_b)
            cost[i, j] = 1.0 - conf  # Hungarian minimizes cost
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs: List[Tuple[int, int, float]] = []
    for i, j in zip(row_ind, col_ind):
        conf = 1.0 - float(cost[i, j])
        pairs.append((i, j, conf))
    pairs.sort(key=lambda t: -t[2])
    return pairs


def _union_find_groups(
    detections_by_view: Dict[str, List[Detection]],
    accepted_edges: List[Tuple[str, str, str, str]],
) -> Dict[str, List[str]]:
    """Build detection-key groups from accepted (view, idx) edges via union-find."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for view, dets in detections_by_view.items():
        for idx, _det in enumerate(dets):
            parent[_detection_key(view, dets[idx])] = _detection_key(view, dets[idx])

    for va, ia, vb, ib in accepted_edges:
        ka = _detection_key(va, detections_by_view[va][ia])
        kb = _detection_key(vb, detections_by_view[vb][ib])
        union(ka, kb)

    groups: Dict[str, List[str]] = {}
    for key in parent:
        groups.setdefault(find(key), []).append(key)
    return groups


def associate_objects(
    detections_by_view: Dict[str, List[Detection]],
    camera_poses: Dict[str, Pose],
) -> List[ObjectGroup]:
    """Associate cross-view detections into object groups via the Hungarian algorithm.

    For every ordered pair of distinct views, runs Hungarian assignment over pairwise
    confidences (geometric agreement × appearance similarity).  Only pairs above
    :data:`ASSOCIATION_CONFIDENCE_FLOOR` are accepted.  Non-commutative safety: a pair
    is kept only when the A→B and B→A assignments agree.  Accepted pairs are merged
    into groups with union-find; detections left unmatched stay as singletons.

    Ambiguous matches (below the floor) are *not* merged.  Each detection involved in
    only ambiguous matches remains a singleton group with ``asserted=False``.

    Raises :class:`ValueError` on malformed input.
    """
    _validate_inputs(detections_by_view, camera_poses)

    views = sorted(detections_by_view.keys())
    n_views = len(views)

    # Build accepted edges (commutative-safe) and record ambiguous pairs.
    accepted_edges: List[Tuple[str, int, str, int]] = []
    ambiguous_involved: set = set()

    for ia in range(n_views):
        for ib in range(ia + 1, n_views):
            va, vb = views[ia], views[ib]
            dets_a = detections_by_view[va]
            dets_b = detections_by_view[vb]
            pose_a = camera_poses[va]
            pose_b = camera_poses[vb]

            pairs_ab = _hungarian_pairs(va, vb, dets_a, dets_b, pose_a, pose_b)
            pairs_ba = _hungarian_pairs(vb, va, dets_b, dets_a, pose_b, pose_a)

            # Index the B→A result by (idx_b, idx_a) for commutativity check.
            ba_lookup: Dict[Tuple[int, int], float] = {
                (j, i): conf for i, j, conf in pairs_ba
            }

            accepted_ab: set[Tuple[int, int]] = set()
            for i, j, conf in pairs_ab:
                if conf >= ASSOCIATION_CONFIDENCE_FLOOR:
                    mirrored = ba_lookup.get((j, i))
                    if mirrored is not None and mirrored >= ASSOCIATION_CONFIDENCE_FLOOR:
                        accepted_edges.append((va, i, vb, j))
                        accepted_ab.add((i, j))
                    else:
                        # Non-commutative: ambiguous, never merged.
                        ambiguous_involved.add(_detection_key(va, dets_a[i]))
                        ambiguous_involved.add(_detection_key(vb, dets_b[j]))
                else:
                    # Below confidence floor: ambiguous, never merged.
                    ambiguous_involved.add(_detection_key(va, dets_a[i]))
                    ambiguous_involved.add(_detection_key(vb, dets_b[j]))

    # Build groups from accepted edges.
    groups = _union_find_groups(detections_by_view, accepted_edges)

    object_groups: List[ObjectGroup] = []
    for root_key, member_keys in groups.items():
        members: List[Detection] = []
        for key in member_keys:
            view = key.split("|", 1)[0]
            # Recover the detection index: the key encodes label+bbox+confidence,
            # so match against the view's detections by identity of those fields.
            det = _find_detection_by_key(detections_by_view[view], key)
            if det is not None:
                members.append(det)

        if len(members) > 1:
            # Multi-detection group: all members came from accepted (asserted) edges.
            confidences = [d.confidence for d in members]
            confidence = float(sum(confidences) / len(confidences))
            consensus = len(members) / float(n_views)
            object_groups.append(
                ObjectGroup(
                    object_id=_group_id(member_keys),
                    detections=sorted(members, key=lambda d: d.label),
                    confidence=confidence,
                    method="hungarian",
                    consensus_score=round(consensus, 4),
                    asserted=True,
                )
            )
        else:
            det = members[0] if members else None
            if det is None:
                continue
            key = _detection_key(root_key.split("|", 1)[0], det)
            # Singleton: asserted=False only if it was involved only in ambiguous matches.
            asserted = key not in ambiguous_involved
            object_groups.append(
                ObjectGroup(
                    object_id=_group_id([key]),
                    detections=[det],
                    confidence=det.confidence,
                    method="hungarian",
                    consensus_score=1.0 / float(n_views),
                    asserted=asserted,
                )
            )

    object_groups.sort(key=lambda g: (-g.confidence, g.object_id))
    return object_groups


def _find_detection_by_key(
    dets: List[Detection], key: str
) -> Optional[Detection]:
    """Find the detection in ``dets`` whose encoded key matches ``key``."""
    for det in dets:
        # Reconstruct the view-less portion: label|bbox|confidence
        parts = key.split("|", 1)
        if len(parts) != 2:
            continue
        _, encoded = parts
        label, rest = encoded.split("|", 1)
        bbox_conf = rest.rsplit("|", 1)
        if len(bbox_conf) != 2:
            continue
        bbox_str, conf_str = bbox_conf
        try:
            coords = [float(v) for v in bbox_str.split(",")]
            conf = float(conf_str)
        except ValueError:
            continue
        if (
            det.label == label
            and len(coords) == 4
            and tuple(det.bbox) == tuple(coords)
            and abs(det.confidence - conf) < 1e-4
        ):
            return det
    return None


def associate_objects_union_find(
    detections_by_view: Dict[str, List[Detection]],
    camera_poses: Dict[str, Pose],
    iou_threshold: float = 0.30,
) -> List[ObjectGroup]:
    """Union-find cross-view association on projected-box IoU.

    Simpler than :func:`associate_objects`: for each pair of views, every pair of
    detections is scored by geometric agreement (ray CPA → overlap proxy).  Pairs
    above ``iou_threshold`` are unioned.  Appearance is not used (this is the
    fallback when embeddings are unavailable).

    Ambiguous pairs (below threshold) are not merged; detections involved only in
    ambiguous pairs remain singletons with ``asserted=False``.

    Raises :class:`ValueError` on malformed input or a bad ``iou_threshold``.
    """
    _validate_inputs(detections_by_view, camera_poses)
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold!r}")

    views = sorted(detections_by_view.keys())
    n_views = len(views)

    accepted_edges: List[Tuple[str, int, str, int]] = []
    ambiguous_involved: set = set()

    for ia in range(n_views):
        for ib in range(ia + 1, n_views):
            va, vb = views[ia], views[ib]
            dets_a = detections_by_view[va]
            dets_b = detections_by_view[vb]
            pose_a = camera_poses[va]
            pose_b = camera_poses[vb]
            for i, da in enumerate(dets_a):
                for j, db in enumerate(dets_b):
                    conf = _pairwise_score(da, db, pose_a, pose_b)
                    if conf >= iou_threshold:
                        accepted_edges.append((va, i, vb, j))
                    else:
                        ambiguous_involved.add(_detection_key(va, da))
                        ambiguous_involved.add(_detection_key(vb, db))

    groups = _union_find_groups(detections_by_view, accepted_edges)

    object_groups: List[ObjectGroup] = []
    for root_key, member_keys in groups.items():
        members: List[Detection] = []
        for key in member_keys:
            view = key.split("|", 1)[0]
            det = _find_detection_by_key(detections_by_view[view], key)
            if det is not None:
                members.append(det)

        if len(members) > 1:
            confidences = [d.confidence for d in members]
            confidence = float(sum(confidences) / len(confidences))
            consensus = len(members) / float(n_views)
            object_groups.append(
                ObjectGroup(
                    object_id=_group_id(member_keys),
                    detections=sorted(members, key=lambda d: d.label),
                    confidence=confidence,
                    method="union_find",
                    consensus_score=round(consensus, 4),
                    asserted=True,
                )
            )
        else:
            det = members[0]
            key = _detection_key(root_key.split("|", 1)[0], det)
            asserted = key not in ambiguous_involved
            object_groups.append(
                ObjectGroup(
                    object_id=_group_id([key]),
                    detections=[det],
                    confidence=det.confidence,
                    method="union_find",
                    consensus_score=1.0 / float(n_views),
                    asserted=asserted,
                )
            )

    object_groups.sort(key=lambda g: (-g.confidence, g.object_id))
    return object_groups
