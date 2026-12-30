"""Numerical accuracy tests for canonical SO(3) helpers in engine.core.rotations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.core.rotations import _skew, rotation_angle_deg, rotation_exp, rotation_log


@pytest.mark.parametrize("deg", [1e-9, 1e-7, 1e-6, 1e-4, 1e-3, 0.01, 0.1, 1.0, 45.0, 90.0, 179.9999, 180.0])
def test_rotation_angle_deg_matches_known_ground_truth(deg: float):
    axis = np.array([1.0, 2.0, -0.5])
    axis /= np.linalg.norm(axis)
    w = axis * math.radians(deg)
    R = rotation_exp(w)
    got = rotation_angle_deg(R)
    # Near identity the absolute error must stay far below the true angle (atan2, not acos).
    assert abs(got - deg) <= max(1e-9, 1e-6 * deg), (deg, got)
    assert abs(got - deg) < deg * 1e-3 or deg < 1e-9


@pytest.mark.parametrize("deg", [1e-9, 1e-7, 1e-6, 1e-3, 0.5, 90.0, 179.999, 180.0])
def test_rotation_log_exp_round_trip_at_small_and_large_angles(deg: float):
    axis = np.array([0.3, -0.7, 0.2])
    axis /= np.linalg.norm(axis)
    w = axis * math.radians(deg)
    R = rotation_exp(w)
    back = rotation_exp(rotation_log(R))
    assert np.allclose(back, R, atol=1e-9)
    if deg < 90.0:
        assert np.allclose(rotation_log(R), w, atol=1e-9)


def test_rotation_log_is_exact_infinitesimal_generator_near_identity():
    w = np.array([1e-11, -2e-11, 3e-11])
    R = rotation_exp(w)
    assert np.allclose(rotation_log(R), w, atol=1e-20)


def test_rotation_composition_geodesic_angle():
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    R = rotation_exp(a * math.radians(30.0)) @ rotation_exp(b * math.radians(20.0))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(R) - 1.0) < 1e-12
    assert rotation_angle_deg(R) > 0.0
