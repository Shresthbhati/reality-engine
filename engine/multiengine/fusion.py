"""Multi-view fusion and spatial consistency for Reality Engine.

Pure CPU, numpy-only. No neural inference, no model downloads, no COLMAP re-runs.

Provides:

* :func:`fuse_point_clouds` -- merge multi-view point clouds into one unified
  world-space cloud (per-camera pose transform, voxel duplicate removal).
* :func:`fuse_depth_maps` -- fuse multi-view depth maps into a consistent depth
  field (back-project to world space, voxel median voting, mark inconsistent
  voxels).
* :func:`align_cameras` -- align camera poses using loop-closure constraints
  (least-squares pose graph over the translations).
* :func:`detect_disconnected_components` -- voxel-based connected-component
  analysis of a point cloud.

Every function is honest about empty/missing input: an empty collection yields an
empty result (``provenance="UNKNOWN"``, ``consistency=None``, etc.), never a
fabricated value. Malformed input (``None``, wrong shape, mismatched counts,
out-of-range indices) raises :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from world_ir.camera import CameraIntrinsics

#: Default voxel edge (metres) used for point-cloud duplicate removal when none
#: is supplied.
DEFAULT_VOXEL_TOL_M = 0.01

#: Voxel connectivity for connected-component analysis (26 = all faces/edges/corners).
DEFAULT_CONNECTIVITY = 26


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class FusedPointCloud:
    """A unified multi-view point cloud in world space.

    ``provenance`` is ``"UNKNOWN"`` and ``confidence`` is ``None`` when the
    input held no point clouds; otherwise the cloud is ``RECONSTRUCTED`` from
    real observed points and ``confidence`` reflects multi-view support.
    """

    points: np.ndarray          # (N, 3) world-space points
    normals: np.ndarray | None  # (N, 3) or None
    colors: np.ndarray | None   # (N, 3) or None
    uncertainties: np.ndarray | None  # (N,) or None; lower = more views agreed
    provenance: str             # "UNKNOWN" | "RECONSTRUCTED"
    confidence: float | None    # None when empty


@dataclass
class FusedDepth:
    """A consistent multi-view depth field in the reference (first) view's frame.

    ``consistency_map`` is ``None`` when no depth maps were supplied.
    """

    depth_map: np.ndarray          # (H, W) fused depth in reference-view frame
    consistency_map: np.ndarray | None  # (H, W) agreement in [0, 1] or None
    coverage_map: np.ndarray       # (H, W) fraction of views observing each pixel
    view_counts: np.ndarray        # (H, W) int views contributing per pixel


@dataclass
class AlignedCameras:
    """Camera poses after loop-closure alignment.

    ``aligned_poses`` is a list of ``{"position": (x,y,z), "rotation": (w,x,y,z)}``
    dicts. Rotations are left as-supplied; the linear least-squares pass aligns
    translations only. ``alignment_errors`` is ``None`` when there were no loop
    closures, otherwise per-closure residual magnitudes.
    """

    aligned_poses: list[dict[str, tuple[float, float, float] | tuple[float, float, float, float]]]
    alignment_errors: list[float] | None
    loop_closures_resolved: int


@dataclass
class DisconnectedComponents:
    """Voxel-based connected components of a point cloud."""

    num_components: int
    component_sizes: list[int]          # point count per component
    largest_component_ids: list[int]    # point indices in the largest component
    recommendations: list[str]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _field(cloud: Any, name: str) -> Any:
    if isinstance(cloud, dict):
        return cloud.get(name)
    return getattr(cloud, name, None)


def _as_point_array(points: Any, label: str) -> np.ndarray:
    if points is None:
        raise ValueError(f"{label} points must not be None")
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{label} points must be an (N, 3) array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} points contain non-finite coordinates")
    return arr


def _pose_arrays(pose: Any, label: str) -> tuple[np.ndarray, np.ndarray]:
    pos = _field(pose, "position")
    rot = _field(pose, "rotation")
    if pos is None:
        raise ValueError(f"{label} camera pose has no position")
    if rot is None:
        raise ValueError(f"{label} camera pose has no rotation")
    p = np.asarray(pos, dtype=float)
    r = np.asarray(rot, dtype=float)
    if p.shape != (3,):
        raise ValueError(f"{label} position must be a 3-vector, got shape {p.shape}")
    if r.shape != (4,):
        raise ValueError(f"{label} rotation must be a (w, x, y, z) quaternion, got shape {r.shape}")
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        raise ValueError(f"{label} camera pose contains non-finite values")
    return p, r


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n2 = w * w + x * x + y * y + z * z
    if not n2 > 0.0:
        raise ValueError("quaternion has zero norm")
    inv = 1.0 / math.sqrt(n2)
    w, x, y, z = w * inv, x * inv, y * inv, z * inv
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def _intrinsics_array(intrinsics: Any, label: str) -> tuple[float, float, float, float]:
    if isinstance(intrinsics, CameraIntrinsics):
        return float(intrinsics.fx), float(intrinsics.fy), float(intrinsics.cx), float(intrinsics.cy)
    arr = np.asarray(intrinsics, dtype=float)
    if arr.shape != (4,):
        raise ValueError(f"{label} intrinsics must be a (fx, fy, cx, cy) 4-vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} intrinsics contain non-finite values")
    return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])


def _backproject_depth(
    depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, R: np.ndarray, t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project valid depth pixels to world space.

    Returns (world_points (M,3), pixel_coords (M,2), depths (M,)).
    OpenCV convention: x right, y down, z forward; depth = z.
    """
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0.0)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return np.empty((0, 3)), np.empty((0, 2), dtype=int), np.empty((0,))
    v, u = np.divmod(idx, w)
    z = depth[v, u].astype(float)
    pc = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
    world = pc @ R.T + t
    return world, np.stack([u, v], axis=1), z


# --------------------------------------------------------------------------- #
# 1. Point-cloud fusion
# --------------------------------------------------------------------------- #
def fuse_point_clouds(
    point_clouds: Sequence[Any],
    camera_poses: Sequence[Any],
    voxel_tol_m: float = DEFAULT_VOXEL_TOL_M,
) -> FusedPointCloud:
    """Fuse multi-view point clouds into one unified world-space cloud.

    Each point cloud is transformed into world space using its camera pose
    (camera-to-world), then all clouds are merged and duplicates within
    ``voxel_tol_m`` are removed (first occurrence kept).

    Support (confidence, uncertainty) counts distinct views per voxel: repeated
    views, several points of one view and re-fed :class:`FusedPointCloud` inputs
    add none.

    Raises :class:`ValueError`` on malformed input. Empty input yields an empty
    cloud with ``provenance="UNKNOWN"`` and ``confidence=None``.
    """
    if point_clouds is None:
        raise ValueError("point_clouds must not be None")
    if camera_poses is None:
        raise ValueError("camera_poses must not be None")
    clouds = list(point_clouds)
    poses = list(camera_poses)
    if len(clouds) != len(poses):
        raise ValueError(
            f"point_clouds ({len(clouds)}) and camera_poses ({len(poses)}) must have the same length"
        )
    if voxel_tol_m is None or not (float(voxel_tol_m) > 0.0):
        raise ValueError(f"voxel_tol_m must be positive, got {voxel_tol_m!r}")
    voxel_tol_m = float(voxel_tol_m)

    if len(clouds) == 0:
        return FusedPointCloud(
            points=np.empty((0, 3)), normals=None, colors=None, uncertainties=None,
            provenance="UNKNOWN", confidence=None,
        )

    all_points: list[np.ndarray] = []
    all_normals: list[np.ndarray] | None = []
    all_colors: list[np.ndarray] | None = []
    point_views: list[np.ndarray] = []
    normals_complete = True
    colors_complete = True
    for cloud, pose in zip(clouds, poses, strict=True):
        pts = _as_point_array(_field(cloud, "points"), "point cloud")
        p, r = _pose_arrays(pose, "camera")
        R = _quat_to_rot(r)
        all_points.append(pts @ R.T + p)
        normals = _field(cloud, "normals")
        if normals is None or normals_complete is False:
            normals_complete = False
            all_normals = None
        else:
            normals = np.asarray(normals, dtype=float)
            if normals.shape != pts.shape:
                normals_complete = False
                all_normals = None
            else:
                all_normals.append(normals @ R.T)
        colors = _field(cloud, "colors")
        if colors is None or colors_complete is False:
            colors_complete = False
            all_colors = None
        else:
            colors = np.asarray(colors, dtype=float)
            if colors.shape != pts.shape:
                colors_complete = False
                all_colors = None
            else:
                all_colors.append(colors)
        # -1: already-fused input, never counted as support.
        view = -1
        if not isinstance(cloud, FusedPointCloud):
            view = next(
                (i for i, seen in enumerate(all_points[:-1]) if np.array_equal(seen, all_points[-1])),
                len(all_points) - 1,
            )
        point_views.append(np.full(len(pts), view))

    points = np.vstack(all_points)
    # Voxel duplicate removal: keep the first point per voxel, track how many
    # source points (across all views) fell into each kept voxel.
    voxels = np.floor(points / voxel_tol_m).astype(np.int64)
    _, first_idx, inverse = np.unique(voxels, axis=0, return_index=True, return_inverse=True)
    views = np.concatenate(point_views)
    pairs = np.unique(np.stack([inverse.ravel(), views], axis=1)[views >= 0], axis=0)
    counts = np.maximum(np.bincount(pairs[:, 0], minlength=len(first_idx)), 1)
    order = np.argsort(first_idx)
    keep = first_idx[order]
    kept_counts = counts[order]

    fused_points = points[keep]
    fused_normals = np.vstack(all_normals)[keep] if (normals_complete and all_normals) else None
    fused_colors = np.vstack(all_colors)[keep] if (colors_complete and all_colors) else None
    # Uncertainty drops with multi-view support: 1 / sqrt(n_distinct_views).
    fused_uncertainties = 1.0 / np.sqrt(kept_counts.astype(float))
    # Confidence = mean per-point multi-view support, capped at 1.
    support = np.minimum(kept_counts.astype(float) / 3.0, 1.0)
    confidence = float(support.mean()) if len(support) else None

    return FusedPointCloud(
        points=fused_points,
        normals=fused_normals,
        colors=fused_colors,
        uncertainties=fused_uncertainties,
        provenance="RECONSTRUCTED",
        confidence=confidence,
    )


# --------------------------------------------------------------------------- #
# 2. Depth fusion
# --------------------------------------------------------------------------- #
def fuse_depth_maps(
    depth_maps: Sequence[np.ndarray],
    camera_poses: Sequence[Any],
    camera_intrinsics: Sequence[Any],
    voxel_size_m: float | None = None,
) -> FusedDepth:
    """Fuse multi-view depth maps into a consistent depth field.

    Each depth map is back-projected to world space via its camera pose and
    intrinsics. World points are voxelized; within each voxel the median
    position wins and voxels backed by multiple agreeing views are marked
    consistent. The result is expressed in the reference (first) view's frame.

    Raises :class:`ValueError`` on malformed input. No depth maps yields an
    empty depth map with ``consistency_map=None``.
    """
    if depth_maps is None:
        raise ValueError("depth_maps must not be None")
    if camera_poses is None:
        raise ValueError("camera_poses must not be None")
    if camera_intrinsics is None:
        raise ValueError("camera_intrinsics must not be None")
    maps = list(depth_maps)
    poses = list(camera_poses)
    intrinsics = list(camera_intrinsics)
    if not (len(maps) == len(poses) == len(intrinsics)):
        raise ValueError(
            "depth_maps, camera_poses and camera_intrinsics must have the same length "
            f"(got {len(maps)}, {len(poses)}, {len(intrinsics)})"
        )
    if len(maps) == 0:
        return FusedDepth(
            depth_map=np.empty((0, 0)), consistency_map=None,
            coverage_map=np.empty((0, 0)), view_counts=np.empty((0, 0), dtype=int),
        )

    ref_depth = np.asarray(maps[0], dtype=float)
    if ref_depth.ndim != 2:
        raise ValueError(f"depth maps must be 2D arrays, reference map has shape {ref_depth.shape}")
    h, w = ref_depth.shape
    n_views = len(maps)

    # Parse all poses / intrinsics up front (validates input).
    parsed: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]] = []
    for i, (pose, intr) in enumerate(zip(poses, intrinsics, strict=True)):
        p, r = _pose_arrays(pose, f"camera {i}")
        parsed.append((p, _quat_to_rot(r), _intrinsics_array(intr, f"camera {i} intrinsics")))

    # Back-project every valid pixel into world space.
    world_pts: list[np.ndarray] = []
    view_ids: list[int] = []
    for vi, (depth, (t, R, (fx, fy, cx, cy))) in enumerate(zip(maps, parsed, strict=True)):
        depth = np.asarray(depth, dtype=float)
        if depth.shape != (h, w):
            raise ValueError(
                f"depth map {vi} has shape {depth.shape}; expected {(h, w)}"
            )
        pts, _px, _z = _backproject_depth(depth, fx, fy, cx, cy, R, t)
        if len(pts):
            world_pts.append(pts)
            view_ids.append(np.full(len(pts), vi, dtype=int))

    if not world_pts:
        # Nothing valid to fuse: return the reference map as-is with zero confidence.
        valid = np.isfinite(ref_depth) & (ref_depth > 0.0)
        return FusedDepth(
            depth_map=ref_depth.copy(),
            consistency_map=np.where(valid, 1.0 / n_views, 0.0),
            coverage_map=np.where(valid, 1.0 / n_views, 0.0),
            view_counts=np.where(valid, 1, 0).astype(int),
        )

    P = np.vstack(world_pts)
    V = np.concatenate(view_ids)

    if voxel_size_m is None:
        extent = float(np.max(P.max(axis=0) - P.min(axis=0))) if len(P) else 1.0
        voxel_size_m = max(extent * 0.005, 1e-6)
    if not (voxel_size_m > 0.0):
        raise ValueError(f"voxel_size_m must be positive, got {voxel_size_m!r}")

    voxels = np.floor(P / voxel_size_m).astype(np.int64)
    uniq, inverse = np.unique(voxels, axis=0, return_inverse=True)
    n_vox = len(uniq)
    fused_pos = np.zeros((n_vox, 3), dtype=float)
    consistency = np.zeros(n_vox, dtype=float)
    view_count = np.zeros(n_vox, dtype=int)
    for k in range(n_vox):
        mask = inverse == k
        pts = P[mask]
        fused_pos[k] = np.median(pts, axis=0)
        spread = float(np.max(np.linalg.norm(pts - fused_pos[k], axis=1))) if len(pts) else 0.0
        agreement = 1.0 / (1.0 + spread / voxel_size_m)
        fraction = len(np.unique(V[mask])) / float(n_views)
        consistency[k] = agreement * fraction
        view_count[k] = int(len(np.unique(V[mask])))

    # Express in the reference view's frame.
    t0, R0, (fx0, fy0, cx0, cy0) = parsed[0]
    ref_forward = R0 @ np.array([0.0, 0.0, 1.0])
    valid = np.isfinite(ref_depth) & (ref_depth > 0.0)

    depth_map = ref_depth.copy()
    consistency_map = np.zeros((h, w), dtype=float)
    coverage_map = np.zeros((h, w), dtype=float)
    view_counts_map = np.zeros((h, w), dtype=int)

    if len(fused_pos) and valid.any():
        from scipy.spatial import cKDTree
        tree = cKDTree(fused_pos)
        yv, xv = np.nonzero(valid)
        z = ref_depth[yv, xv]
        p_ref = np.stack([(xv - cx0) / fx0 * z, (yv - cy0) / fy0 * z, z], axis=1) @ R0.T + t0
        dists, idxs = tree.query(p_ref, k=1)
        radius = 2.0 * voxel_size_m
        for (yy, xx), d, k in zip(zip(yv, xv), dists, idxs, strict=True):
            if d <= radius and view_count[k] >= 1:
                fused_depth = float(np.dot(fused_pos[k] - t0, ref_forward))
                if fused_depth > 0.0:
                    depth_map[yy, xx] = fused_depth
                consistency_map[yy, xx] = float(consistency[k])
                coverage_map[yy, xx] = float(view_count[k]) / float(n_views)
                view_counts_map[yy, xx] = int(view_count[k])
            else:
                consistency_map[yy, xx] = 0.0

    return FusedDepth(
        depth_map=depth_map,
        consistency_map=consistency_map,
        coverage_map=coverage_map,
        view_counts=view_counts_map,
    )


# --------------------------------------------------------------------------- #
# 3. Multi-camera alignment
# --------------------------------------------------------------------------- #
def _parse_loop_closure(lc: Any, n: int, label: str) -> tuple[int, int, np.ndarray, np.ndarray]:
    if isinstance(lc, dict):
        try:
            i = int(lc["i"])
            j = int(lc["j"])
            pos = np.asarray(lc["position"], dtype=float)
            rot = np.asarray(lc["rotation"], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} loop closure {lc!r} is malformed: {exc}") from exc
    else:
        try:
            i, j, pos, rot = lc
            i = int(i)
            j = int(j)
            pos = np.asarray(pos, dtype=float)
            rot = np.asarray(rot, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} loop closure {lc!r} must be (i, j, position, rotation): {exc}") from exc
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"{label} loop closure camera indices ({i}, {j}) out of range for {n} cameras")
    if pos.shape != (3,):
        raise ValueError(f"{label} loop closure position must be a 3-vector, got shape {pos.shape}")
    if rot.shape != (4,):
        raise ValueError(f"{label} loop closure rotation must be a (w, x, y, z) quaternion, got shape {rot.shape}")
    if not (np.isfinite(pos).all() and np.isfinite(rot).all()):
        raise ValueError(f"{label} loop closure contains non-finite values")
    return i, j, pos, rot


def align_cameras(
    camera_poses: Sequence[Any],
    loop_closures: Sequence[Any],
) -> AlignedCameras:
    """Align camera poses using loop-closure constraints.

    Each loop closure ``(i, j, T_ij)`` states that camera ``j``'s position equals
    camera ``i``'s position rotated by ``T_ij``'s rotation applied to ``T_ij``'s
    translation. Translations are aligned by linear least squares (camera 0 fixed
    as gauge); rotations are left as-supplied.

    Raises :class:`ValueError`` on malformed input. No loop closures yields the
    original poses with ``alignment_errors=None``.
    """
    if camera_poses is None:
        raise ValueError("camera_poses must not be None")
    if loop_closures is None:
        raise ValueError("loop_closures must not be None")
    poses = list(camera_poses)
    closures = list(loop_closures)
    n = len(poses)

    positions = np.zeros((n, 3), dtype=float)
    quats = np.zeros((n, 4), dtype=float)
    rot_mats = np.zeros((n, 3, 3), dtype=float)
    for k, pose in enumerate(poses):
        p, r = _pose_arrays(pose, f"camera {k}")
        positions[k] = p
        quats[k] = r
        rot_mats[k] = _quat_to_rot(r)

    if len(closures) == 0:
        aligned_poses = [
            {"position": tuple(float(v) for v in positions[k]),
             "rotation": tuple(float(v) for v in quats[k])}
            for k in range(n)
        ]
        return AlignedCameras(aligned_poses=aligned_poses, alignment_errors=None, loop_closures_resolved=0)

    parsed_closures = [_parse_loop_closure(lc, n, "align_cameras") for lc in closures]

    # Linear least squares over translations of cameras 1..n-1 (camera 0 fixed).
    unknown = list(range(1, n))
    ucol = {cam: 3 * idx for idx, cam in enumerate(unknown)}
    n_unk = len(unknown)
    A_rows: list[np.ndarray] = []
    b_rows: list[float] = []
    for (i, j, t_ij, _r_ij) in parsed_closures:
        Ri = rot_mats[i]
        rhs = Ri @ t_ij
        for axis in range(3):
            row = np.zeros(3 * n_unk, dtype=float)
            if j != 0:
                row[ucol[j] + axis] = 1.0
            if i != 0:
                row[ucol[i] + axis] -= 1.0
            bval = float(rhs[axis])
            if j == 0:
                bval -= float(positions[0, axis])
            if i == 0:
                bval += float(positions[0, axis])
            A_rows.append(row)
            b_rows.append(bval)

    A = np.vstack(A_rows) if A_rows else np.zeros((0, 3 * n_unk))
    b = np.array(b_rows, dtype=float) if b_rows else np.zeros((0,))
    if n_unk > 0 and A.shape[0] > 0:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    else:
        sol = np.zeros(3 * n_unk, dtype=float)

    aligned = positions.copy()
    for idx, cam in enumerate(unknown):
        aligned[cam] = sol[3 * idx:3 * idx + 3]

    # Per-closure residual after alignment (original rotations).
    errors: list[float] = []
    for (i, j, t_ij, _r_ij) in parsed_closures:
        Ri = rot_mats[i]
        residual = aligned[j] - aligned[i] - Ri @ t_ij
        errors.append(float(np.linalg.norm(residual)))

    aligned_poses = [
        {"position": tuple(float(v) for v in aligned[k]),
         "rotation": tuple(float(v) for v in quats[k])}
        for k in range(n)
    ]
    return AlignedCameras(
        aligned_poses=aligned_poses,
        alignment_errors=errors,
        loop_closures_resolved=len(parsed_closures),
    )


# --------------------------------------------------------------------------- #
# 4. Disconnected component detection
# --------------------------------------------------------------------------- #
def detect_disconnected_components(
    point_cloud: Any, threshold: float
) -> DisconnectedComponents:
    """Detect disconnected components in a point cloud via voxel connectivity.

    Points are voxelized at ``threshold``; occupied voxels are linked when they
    touch (26-connectivity) and connected components are extracted.

    Raises :class:`ValueError`` on malformed input. An empty cloud yields
    ``num_components=0``.
    """
    if point_cloud is None:
        raise ValueError("point_cloud must not be None")
    if threshold is None or not (float(threshold) > 0.0):
        raise ValueError(f"threshold must be positive, got {threshold!r}")
    threshold = float(threshold)
    pts = _as_point_array(_field(point_cloud, "points"), "point cloud")

    if len(pts) == 0:
        return DisconnectedComponents(
            num_components=0, component_sizes=[], largest_component_ids=[],
            recommendations=["point cloud is empty; no components to detect"],
        )

    voxels = np.floor(pts / threshold).astype(np.int64)
    uniq, inverse = np.unique(voxels, axis=0, return_inverse=True)
    occupied = {tuple(v) for v in uniq.tolist()}

    deltas = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) != (0, 0, 0)
    ]

    parent = {v: v for v in occupied}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for v in occupied:
        for d in deltas:
            nb = (v[0] + d[0], v[1] + d[1], v[2] + d[2])
            if nb in occupied:
                union(v, nb)

    comp_of_voxel = {v: find(v) for v in occupied}
    comp_points: dict[int, list[int]] = {}
    for pt_idx, v in enumerate(inverse.tolist()):
        root = comp_of_voxel[tuple(uniq[v].tolist())]
        comp_points.setdefault(root, []).append(pt_idx)

    sizes = sorted((len(idxs) for idxs in comp_points.values()), reverse=True)
    largest = max(comp_points.values(), key=len) if comp_points else []
    total = len(pts)
    largest_share = len(largest) / total if total else 0.0

    recommendations: list[str] = []
    num_components = len(sizes)
    if num_components > 1:
        recommendations.append(
            f"point cloud splits into {num_components} disconnected components; "
            f"register additional overlapping views or loop closures to bridge them"
        )
        if largest_share < 0.7:
            recommendations.append(
                f"largest component holds only {largest_share:.0%} of points; "
                "the reconstruction is fragmented"
            )
    else:
        recommendations.append("single connected component; no disconnection detected")

    return DisconnectedComponents(
        num_components=num_components,
        component_sizes=[int(s) for s in sizes],
        largest_component_ids=sorted(int(i) for i in largest),
        recommendations=recommendations,
    )


__all__ = [
    "FusedPointCloud",
    "FusedDepth",
    "AlignedCameras",
    "DisconnectedComponents",
    "fuse_point_clouds",
    "fuse_depth_maps",
    "align_cameras",
    "detect_disconnected_components",
    "DEFAULT_VOXEL_TOL_M",
    "DEFAULT_CONNECTIVITY",
]
