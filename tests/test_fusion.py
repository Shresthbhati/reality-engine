"""Tests for engine/multiengine/fusion.py: multi-view fusion and spatial consistency.

Pure CPU, numpy-only. No GPU, no model downloads, no COLMAP re-runs.
"""
from __future__ import annotations

import numpy as np
import pytest

from engine.multiengine.fusion import (
    AlignedCameras,
    DisconnectedComponents,
    FusedDepth,
    FusedPointCloud,
    align_cameras,
    detect_disconnected_components,
    fuse_depth_maps,
    fuse_point_clouds,
)


# --------------------------------------------------------------------------- #
# 1. Point-cloud fusion
# --------------------------------------------------------------------------- #
def _cloud(points, normals=None, colors=None):
    cloud = {"points": np.asarray(points, dtype=float)}
    if normals is not None:
        cloud["normals"] = np.asarray(normals, dtype=float)
    if colors is not None:
        cloud["colors"] = np.asarray(colors, dtype=float)
    return cloud


def _pose(position, rotation=(1.0, 0.0, 0.0, 0.0)):
    return {"position": tuple(float(v) for v in position),
            "rotation": tuple(float(v) for v in rotation)}


def test_fuse_point_clouds_two_clouds_merge_and_deduplicate():
    c1 = _cloud([[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]])
    c2 = _cloud([[0, 0, 0], [1, 0, 0], [2, 2, 2]],
                normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]])
    result = fuse_point_clouds([c1, c2], [_pose((0, 0, 0)), _pose((0, 0, 0))])
    assert isinstance(result, FusedPointCloud)
    # shared (0,0,0) and (1,0,0) collapse -> 4 unique points
    assert result.points.shape == (4, 3)
    assert result.provenance == "RECONSTRUCTED"
    assert result.confidence is not None and 0.0 < result.confidence <= 1.0
    assert result.normals is not None and result.normals.shape == (4, 3)
    assert result.uncertainties is not None and len(result.uncertainties) == 4


def test_fuse_point_clouds_empty_is_unknown():
    result = fuse_point_clouds([], [])
    assert result.points.shape == (0, 3)
    assert result.normals is None
    assert result.colors is None
    assert result.uncertainties is None
    assert result.provenance == "UNKNOWN"
    assert result.confidence is None


def test_fuse_point_clouds_mismatched_counts_raise():
    with pytest.raises(ValueError):
        fuse_point_clouds([_cloud([[0, 0, 0]])], [_pose((0, 0, 0)), _pose((1, 0, 0))])


def test_fuse_point_clouds_malformed_pose_raises():
    with pytest.raises(ValueError):
        fuse_point_clouds([_cloud([[0, 0, 0]])], [{"position": (0, 0, 0)}])  # no rotation


# --------------------------------------------------------------------------- #
# 2. Depth fusion
# --------------------------------------------------------------------------- #
def _intrinsics(fx=4.0, fy=4.0, cx=3.5, cy=3.5):
    return (fx, fy, cx, cy)


def test_fuse_depth_maps_two_maps_produce_consistency_map():
    h = w = 8
    depth1 = np.ones((h, w), dtype=float) * 2.0
    depth2 = np.ones((h, w), dtype=float) * 2.0
    result = fuse_depth_maps([depth1, depth2],
                             [_pose((0, 0, 0)), _pose((0, 0, 0))],
                             [_intrinsics(), _intrinsics()])
    assert isinstance(result, FusedDepth)
    assert result.depth_map.shape == (h, w)
    assert result.consistency_map is not None
    assert result.consistency_map.shape == (h, w)
    assert result.coverage_map.shape == (h, w)
    assert result.view_counts.shape == (h, w)
    assert result.view_counts.max() == 2  # both views observe every pixel


def test_fuse_depth_maps_no_maps_is_empty():
    result = fuse_depth_maps([], [], [])
    assert result.depth_map.shape == (0, 0)
    assert result.consistency_map is None


def test_fuse_depth_maps_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        fuse_depth_maps([np.ones((4, 4))], [_pose((0, 0, 0))], [_intrinsics(), _intrinsics()])


def test_fuse_depth_maps_wrong_map_shape_raise():
    with pytest.raises(ValueError):
        fuse_depth_maps([np.ones((4, 4)), np.ones((5, 5))],
                        [_pose((0, 0, 0)), _pose((0, 0, 0))],
                        [_intrinsics(), _intrinsics()])


# --------------------------------------------------------------------------- #
# 3. Multi-camera alignment
# --------------------------------------------------------------------------- #
def test_align_cameras_loop_closures_reduce_error():
    # Camera 1 is placed 10 m away but a loop closure says it should be 1 m from camera 0.
    poses = [_pose((0, 0, 0)), _pose((10, 0, 0))]
    closures = [{"i": 0, "j": 1, "position": (1.0, 0.0, 0.0), "rotation": (1.0, 0.0, 0.0, 0.0)}]
    result = align_cameras(poses, closures)
    assert isinstance(result, AlignedCameras)
    assert result.loop_closures_resolved == 1
    assert result.alignment_errors is not None and len(result.alignment_errors) == 1
    # after alignment camera 1 moved close to the 1 m constraint (error reduced)
    assert abs(result.aligned_poses[1]["position"][0] - 1.0) < 2.0
    assert max(result.alignment_errors) < 2.0


def test_align_cameras_no_closures_keeps_original_poses():
    poses = [_pose((0, 0, 0)), _pose((10, 0, 0))]
    result = align_cameras(poses, [])
    assert result.alignment_errors is None
    assert result.loop_closures_resolved == 0
    assert result.aligned_poses[1]["position"][0] == 10.0


def test_align_cameras_out_of_range_index_raises():
    poses = [_pose((0, 0, 0))]
    with pytest.raises(ValueError):
        align_cameras(poses, [{"i": 0, "j": 5, "position": (1, 0, 0), "rotation": (1, 0, 0, 0)}])


# --------------------------------------------------------------------------- #
# 4. Disconnected components
# --------------------------------------------------------------------------- #
def test_detect_disconnected_components_two_clusters():
    rng = np.random.default_rng(0)
    pts = np.vstack([
        rng.normal(0.0, 0.1, (20, 3)),
        rng.normal(10.0, 0.1, (20, 3)),
    ])
    result = detect_disconnected_components({"points": pts}, 0.5)
    assert isinstance(result, DisconnectedComponents)
    assert result.num_components == 2
    assert sorted(result.component_sizes) == [20, 20]
    assert len(result.largest_component_ids) == 20


def test_detect_disconnected_components_empty_is_zero():
    result = detect_disconnected_components({"points": np.empty((0, 3))}, 0.5)
    assert result.num_components == 0
    assert result.component_sizes == []
    assert result.largest_component_ids == []


def test_detect_disconnected_components_bad_threshold_raises():
    with pytest.raises(ValueError):
        detect_disconnected_components({"points": np.zeros((3, 3))}, 0.0)
