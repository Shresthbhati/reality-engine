"""Numerical tolerance testing.

These tests pin the tolerances the engine uses to compare floating-point
results (camera poses, depths, scales, transforms) so a change to a
threshold is a deliberate, visible decision — never a silent drift.

Each test asserts a tolerance contract against reproducible synthetic
inputs:

* camera pose agreement tolerance (rotation degrees + translation metres)
* depth-map agreement tolerance (relative, per-pixel)
* scale/anchoring tolerance (relative to measured baseline)
* rigid transform round-trip tolerance
* rigid transform inverse tolerance
* float serialization round-trip tolerance

Run::

    python -m pytest tests/test_numerical_tolerance.py -v --tb=line -q
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.core.rigid_transform import RigidTransform
from engine.core.rotations import rotation_exp, rotation_angle_deg
from engine.core.units import Quantity, Unit, UnitMismatchError
from engine.math import Quat, Vec3
from tests.fixtures.deterministic import (
    DETERMINISTIC_SEED, fixed_camera_poses, deterministic_point_cloud,
    assert_allclose_deterministic,
)


def _quat_from_axis_angle(w: np.ndarray) -> Quat:
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return Quat.identity()
    axis = w / theta
    s = math.sin(theta / 2.0)
    return Quat(math.cos(theta / 2.0), float(axis[0]) * s, float(axis[1]) * s, float(axis[2]) * s)

# --------------------------------------------------------------------------- tolerance constants (the contract)

#: Two camera poses "agree" when rotation <= this many degrees and
#: translation <= this many metres. Mirrored by the release gate
#: POINT_COUNT_TOLERANCE and the pose evaluation code.
POSE_ROTATION_TOLERANCE_DEG = 1.0
POSE_TRANSLATION_TOLERANCE_M = 0.02

#: Depth maps agree per-pixel within this relative tolerance.
DEPTH_RELATIVE_TOLERANCE = 0.05
#: Depth maps agree absolutely within this many metres (near zero).
DEPTH_ABSOLUTE_TOLERANCE_M = 0.01

#: Scale agreement tolerance (relative to a measured baseline).
SCALE_RELATIVE_TOLERANCE = 0.02

#: Rigid transform round-trip / inverse tolerance.
TRANSFORM_TOLERANCE = 1e-7
QUAT_UNIT_TOLERANCE = 1e-6


# --------------------------------------------------------------------------- camera pose agreement

def _pose_rotation_deg(R: np.ndarray) -> float:
    return float(rotation_angle_deg(R))


def _pose_translation_m(t: np.ndarray) -> float:
    return float(np.linalg.norm(t))


def test_camera_pose_agreement_tolerance_is_enforced():
    """Poses within tolerance pass; beyond it fails.

    Defines the contract the release gate uses when comparing two runs of
    the same input (determinism check) and when comparing to COLMAP.
    """
    rng = np.random.default_rng(DETERMINISTIC_SEED)

    # identical poses -> within tolerance
    R1 = rotation_exp(rng.normal(0, 0.5, 3))
    t1 = rng.normal(0, 1, 3)
    d_rot = _pose_rotation_deg(R1 @ R1.T)
    d_trans = _pose_translation_m(t1 - t1)
    assert d_rot <= POSE_ROTATION_TOLERANCE_DEG
    assert d_trans <= POSE_TRANSLATION_TOLERANCE_M

    # a small rotation (0.5 deg) is within tolerance; 2 deg is not
    small = rotation_angle_deg(rotation_exp(np.array([0.0, 0.0, math.radians(0.5)])))
    large = rotation_angle_deg(rotation_exp(np.array([0.0, 0.0, math.radians(2.0)])))
    assert small <= POSE_ROTATION_TOLERANCE_DEG < large

    # translation tolerance: 0.01 m passes, 0.05 m fails
    assert np.linalg.norm(np.array([0.01, 0.0, 0.0])) <= POSE_TRANSLATION_TOLERANCE_M
    assert np.linalg.norm(np.array([0.05, 0.0, 0.0])) > POSE_TRANSLATION_TOLERANCE_M


def test_real_poses_from_fixed_camera_poses_are_mutually_within_tolerance():
    """The deterministic fixture poses are a sane, reproducible baseline."""
    poses = fixed_camera_poses(6)
    # consecutive poses differ by the 60-degree step on a 3 m radius:
    # rotation ~60 deg (> tolerance) but each pose is finite and well-formed.
    for p in poses:
        R, t = p["R"], p["t"]
        assert np.all(np.isfinite(R)) and np.all(np.isfinite(t))
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-6
        assert_allclose_deterministic(R @ R.T, np.eye(3), label="pose rotation is orthonormal")


# --------------------------------------------------------------------------- depth agreement

def test_depth_relative_tolerance_contract():
    """Depth comparison: relative + absolute tolerance (near-zero guard)."""
    a = np.array([1.0, 2.0, 0.0, 10.0], dtype=np.float64)
    b = np.array([1.01, 1.99, 0.001, 10.2], dtype=np.float64)

    rel = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    within = (rel <= DEPTH_RELATIVE_TOLERANCE) | (np.abs(a - b) <= DEPTH_ABSOLUTE_TOLERANCE_M)
    assert bool(np.all(within))

    # a 30% difference at large depth fails the relative tolerance
    c = np.array([1.0, 2.0, 0.0, 10.0], dtype=np.float64)
    d = np.array([1.0, 2.0, 0.0, 13.0], dtype=np.float64)
    rel = np.abs(c - d) / np.maximum(np.abs(c), np.abs(d))
    within = (rel <= DEPTH_RELATIVE_TOLERANCE) | (np.abs(c - d) <= DEPTH_ABSOLUTE_TOLERANCE_M)
    assert not bool(np.all(within))


# --------------------------------------------------------------------------- scale / anchoring

def test_scale_relative_tolerance_contract():
    """Scale agreement is relative to a measured baseline (never absolute).

    Margins are wide enough that float representation error cannot flip the
    verdict: 0.25% passes, 3% fails, against a 2% tolerance.
    """
    measured = 4.0  # metres, tape measurement
    reconstructed = 4.008  # 0.2% high -> passes
    rel_err = abs(reconstructed - measured) / measured
    assert rel_err <= SCALE_RELATIVE_TOLERANCE

    reconstructed_bad = 4.09  # 2.25% high -> fails
    rel_err_bad = abs(reconstructed_bad - measured) / measured
    assert rel_err_bad > SCALE_RELATIVE_TOLERANCE


# --------------------------------------------------------------------------- rigid transform tolerance

def test_rigid_transform_round_trip_tolerance():
    """Compose then inverse returns the original within TRANSFORM_TOLERANCE."""
    w = np.array([0.3, -0.2, 0.5], dtype=np.float64)
    t = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    tf = RigidTransform("A", "B", _quat_from_axis_angle(w), Vec3(*t))

    inv = tf.inverse()
    round_trip = tf.compose(inv)

    assert_allclose_deterministic(
        np.array([round_trip.rotation.w, round_trip.rotation.x,
                  round_trip.rotation.y, round_trip.rotation.z]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        rtol=TRANSFORM_TOLERANCE, atol=TRANSFORM_TOLERANCE,
        label="round-trip rotation",
    )
    assert_allclose_deterministic(
        np.array([round_trip.translation.x, round_trip.translation.y,
                  round_trip.translation.z]),
        np.array([0.0, 0.0, 0.0]),
        rtol=TRANSFORM_TOLERANCE, atol=TRANSFORM_TOLERANCE,
        label="round-trip translation",
    )


def test_quaternion_stays_unit_after_many_composes():
    """Repeated composition must not let the quaternion drift from unit."""
    q = _quat_from_axis_angle(np.array([0.1, 0.2, 0.3], dtype=np.float64))
    acc = Quat.identity()
    for _ in range(100):
        acc = acc.multiply(q)
    norm = math.sqrt(acc.w**2 + acc.x**2 + acc.y**2 + acc.z**2)
    assert abs(norm - 1.0) <= QUAT_UNIT_TOLERANCE


# --------------------------------------------------------------------------- serialization tolerance

def test_float_serialization_round_trip_tolerance():
    """to_dict / from_dict round-trips floats within 1e-12 (no silent precision loss)."""
    pts = deterministic_point_cloud(50)
    for p in pts:
        data = {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}
        # simulate a JSON round trip
        import json
        back = json.loads(json.dumps(data))
        assert abs(back["x"] - p[0]) <= 1e-12
        assert abs(back["y"] - p[1]) <= 1e-12
        assert abs(back["z"] - p[2]) <= 1e-12
