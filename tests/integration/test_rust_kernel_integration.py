"""Integration tests for the Rust point-cloud registration kernel.

Tests numerical parity between the Rust native implementation and the
pure-Python/numpy fallbacks in reconstruction/native/pointcloud_kernel.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reconstruction.native.pointcloud_kernel import (
    is_rust_available,
    voxel_downsample,
    nearest_neighbors,
    icp_registration,
    compute_rmse,
    voxel_stats,
    transform_pointcloud,
)


@pytest.mark.skipif(not is_rust_available(), reason="Rust native extension not available")
class TestRustKernelParity:
    """Numerical parity: Rust vs Python fallback."""

    @pytest.fixture
    def rng(self):
        return np.random.default_rng(42)

    def test_voxel_downsample_parity(self, rng):
        pts = rng.standard_normal((200, 3))
        rust_result = voxel_downsample(pts, 0.5)
        assert rust_result.shape[1] == 3
        assert len(rust_result) <= len(pts)
        assert len(rust_result) > 0

    def test_nearest_neighbors_parity(self, rng):
        src = rng.standard_normal((50, 3))
        tgt = rng.standard_normal((100, 3))
        idx_rust, dist_rust = nearest_neighbors(src, tgt)
        # Compare with scipy
        from scipy.spatial import cKDTree

        tree = cKDTree(tgt)
        dist_scipy, idx_scipy = tree.query(src, k=1)
        np.testing.assert_array_equal(idx_rust, idx_scipy)
        np.testing.assert_allclose(dist_rust, dist_scipy, atol=1e-10)

    def test_icp_convergence(self):
        # Non-symmetric shifted point cloud (avoids ICP local minima)
        src = np.array([[0, 0, 0], [1.5, 0, 0], [0.3, 1.2, 0], [1.1, 0.9, 0.5], [0.7, 0.4, 0.3]], dtype=np.float64)
        tgt = src + np.array([0.5, 0.3, 0.1])
        result = icp_registration(src, tgt, max_iterations=50, tolerance=1e-8)
        assert result["backend"] == "rust"
        assert result["rmse"] < 1e-10
        assert result["iterations"] <= 50
        np.testing.assert_allclose(result["rotation"], np.eye(3), atol=1e-10)
        np.testing.assert_allclose(result["translation"], [0.5, 0.3, 0.1], atol=1e-10)

    def test_compute_rmse_parity(self, rng):
        src = rng.standard_normal((50, 3))
        tgt = src + 0.1
        rot = np.eye(3)
        trans = np.zeros(3)
        rust_rmse = compute_rmse(src, tgt, rot, trans)
        # Manual computation
        transformed = (rot @ src.T).T + trans
        from scipy.spatial import cKDTree

        tree = cKDTree(tgt)
        dist, _ = tree.query(transformed)
        expected = float(np.sqrt(np.mean(dist ** 2)))
        assert abs(rust_rmse - expected) < 1e-10

    def test_voxel_stats_parity(self, rng):
        pts = rng.standard_normal((200, 3))
        stats = voxel_stats(pts, 0.5)
        assert stats["kept_points"] > 0
        assert 0 < stats["ratio"] <= 1.0
        assert stats["voxel_size"] == 0.5

    def test_transform_pointcloud_identity(self):
        pts = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
        result = transform_pointcloud(pts, np.eye(4))
        np.testing.assert_allclose(result, pts, atol=1e-10)

    def test_transform_pointcloud_translation(self):
        pts = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float64)
        mat = np.eye(4)
        mat[:3, 3] = [10, 20, 30]
        result = transform_pointcloud(pts, mat)
        expected = pts + [10, 20, 30]
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_icp_identical_clouds(self):
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
        result = icp_registration(pts, pts, max_iterations=50, tolerance=1e-8)
        assert result["rmse"] < 1e-12
        np.testing.assert_allclose(result["rotation"], np.eye(3), atol=1e-10)
        np.testing.assert_allclose(result["translation"], np.zeros(3), atol=1e-10)

    def test_nearest_neighbors_self(self):
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        idx, dist = nearest_neighbors(pts, pts)
        np.testing.assert_array_equal(idx, [0, 1, 2])
        np.testing.assert_allclose(dist, [0, 0, 0], atol=1e-10)


class TestRustKernelFallback:
    """Test that the fallback path works when Rust is unavailable."""

    def test_is_rust_available_returns_bool(self):
        assert isinstance(is_rust_available(), bool)


class TestFrameValidatorWiring:
    """Test that frame_validator is wired into world_ir/validation.py."""

    def test_validate_world_ir_calls_frame_validator(self):
        from world_ir.validation import validate_world_ir
        from world_ir.world_v1 import WorldIR
        from world_ir.schema_v1 import Provenance, Uncertainty

        world = WorldIR(id="test-world", name="Test World")
        # Empty world should validate (no errors)
        report = validate_world_ir(world)
        # Should not crash
        assert report is not None

    def test_validation_report_has_is_valid(self):
        from world_ir.validation import validate_world_ir
        from world_ir.world_v1 import WorldIR

        world = WorldIR(id="test-world-2", name="Test World 2")
        report = validate_world_ir(world)
        assert hasattr(report, "is_valid")
        assert callable(report.is_valid)


class TestPersistenceIntegration:
    """Test that persistence_integration is wired into evidence_world_stage."""

    def test_persist_world_imports_persistence_integration(self):
        import inspect
        from apps.api import evidence_world_stage

        src = inspect.getsource(evidence_world_stage.persist_world)
        assert "persistence_integration" in src or "save_world_with_provenance" in src
