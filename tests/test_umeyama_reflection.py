"""Known-ground-truth Umeyama Sim(3) tests including reflection and degeneracy."""

from __future__ import annotations

import numpy as np
import pytest

from engine.evaluation.multi_engine_comparator import ComparativeEvaluationHarness


def test_umeyama_recovers_known_similarity_with_reflected_svd_sign():
    rng = np.random.default_rng(7)
    src = rng.normal(size=(12, 3)) * np.array([3.0, 1.0, 0.4])
    # Proper rotation (det=+1) that triggers the SVD reflection-sign correction.
    R_true = np.diag([1.0, -1.0, -1.0])
    s_true, t_true = 2.5, np.array([1.0, -2.0, 0.5])
    dst = (s_true * (R_true @ src.T)).T + t_true

    s, R, t = ComparativeEvaluationHarness.align_umeyama_sim3(src, dst)
    assert abs(s - s_true) < 1e-9
    assert np.allclose(R, R_true, atol=1e-9)
    assert np.allclose(t, t_true, atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    assert np.allclose((s * (R @ src.T)).T + t, dst, atol=1e-9)


def test_umeyama_refuses_degenerate_point_sets():
    same = np.zeros((5, 3))
    collinear = np.array([[float(i), 0.0, 0.0] for i in range(5)])
    with pytest.raises(ValueError, match="zero-variance"):
        ComparativeEvaluationHarness.align_umeyama_sim3(same, same + 1.0)
    with pytest.raises(ValueError, match="collinear"):
        ComparativeEvaluationHarness.align_umeyama_sim3(collinear, collinear * 2.0)
