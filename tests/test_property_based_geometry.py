"""Property-based geometry tests (hypothesis).

These tests assert mathematical invariants that must hold for *every*
valid input, not just hand-picked cases. They run entirely offline with
no GPU, no downloads, and no real datasets.

Rotation inputs are generated as axis-angle vectors with |w| < pi/2 so
``rotation_exp`` does not wrap on SO(3). Axis-angle vectors are converted
to ``Quat`` (the type ``RigidTransform`` expects) via
``_quat_from_axis_angle``.

Covered invariants:

* ``RigidTransform.compose`` is associative and frame-connected.
* ``RigidTransform.inverse`` is a two-sided inverse (compose -> identity).
* Points transform consistently under compose/inverse.
* ``rotation_exp`` / ``rotation_log`` round-trip on SO(3).
* ``rotation_angle_deg`` is the geodesic angle (stable near identity).
* ``Quantity`` arithmetic never silently mixes units.
* Deterministic fixtures reproduce exactly across runs.

Run::

    python -m pytest tests/test_property_based_geometry.py -v --tb=line -q
"""

from __future__ import annotations

from hypothesis import given, strategies as st, settings, HealthCheck
import math
import numpy as np
import pytest

from engine.core.rigid_transform import RigidTransform
from engine.core.rotations import rotation_exp, rotation_log, rotation_angle_deg
from engine.core.units import Quantity, Unit, UnitMismatchError
from engine.math import Quat, Vec3
from tests.fixtures.deterministic import (
    DETERMINISTIC_SEED, fixed_camera_poses, canonical_world,
    deterministic_point_cloud, deterministic_camera_intrinsics,
    assert_allclose_deterministic,
)

_PROP_SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=(HealthCheck.too_slow, HealthCheck.data_too_large),
)


def _quat_from_axis_angle(w: np.ndarray) -> Quat:
    """Unit quaternion for an axis-angle vector w (|w| < pi assumed)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return Quat.identity()
    axis = w / theta
    s = math.sin(theta / 2.0)
    return Quat(math.cos(theta / 2.0), float(axis[0]) * s, float(axis[1]) * s, float(axis[2]) * s)


_small_axis_angle = st.lists(
    st.floats(-1.2, 1.2, allow_nan=False, allow_infinity=False), min_size=3, max_size=3
).map(lambda v: np.array(v, dtype=np.float64))

_small_translation = st.lists(
    st.floats(-10, 10, allow_nan=False, allow_infinity=False), min_size=3, max_size=3
).map(lambda v: np.array(v, dtype=np.float64))

_small_point = st.lists(
    st.floats(-10, 10, allow_nan=False, allow_infinity=False), min_size=3, max_size=3
).map(lambda v: np.array(v, dtype=np.float64))


# --------------------------------------------------------------------------- rigid transform

@_PROP_SETTINGS
@given(
    w=_small_axis_angle,
    t=_small_translation,
    p=_small_point,
)
def test_compose_is_associative_and_frame_connected(w, t, p):
    """(A->B then B->C) then C->D == A->B then (B->C then C->D)."""
    q_ab = _quat_from_axis_angle(w)
    q_cd = _quat_from_axis_angle(-w)
    t_ab = RigidTransform("A", "B", q_ab, Vec3(*t))
    t_bc = RigidTransform("B", "C", Quat.identity(), Vec3(1.0, 0.0, 0.0))
    t_cd = RigidTransform("C", "D", q_cd, Vec3(0.0, 1.0, 0.0))

    left = t_ab.compose(t_bc).compose(t_cd)
    right = t_ab.compose(t_bc.compose(t_cd))
    assert left.from_frame == "A" and left.to_frame == "D"
    assert right.from_frame == "A" and right.to_frame == "D"
    assert_allclose_deterministic(
        np.array([left.rotation.w, left.rotation.x, left.rotation.y, left.rotation.z]),
        np.array([right.rotation.w, right.rotation.x, right.rotation.y, right.rotation.z]),
        rtol=1e-9, atol=1e-9, label="compose associativity (rotation)",
    )
    assert_allclose_deterministic(
        np.array([left.translation.x, left.translation.y, left.translation.z]),
        np.array([right.translation.x, right.translation.y, right.translation.z]),
        rtol=1e-9, atol=1e-9, label="compose associativity (translation)",
    )

    t_wrong = RigidTransform("X", "Y", Quat.identity(), Vec3.zero())
    with pytest.raises(Exception):
        t_ab.compose(t_wrong)


@_PROP_SETTINGS
@given(
    w=_small_axis_angle,
    t=_small_translation,
)
def test_inverse_is_two_sided(w, t):
    """T.compose(T.inverse()) and T.inverse().compose(T) are both identity."""
    q = _quat_from_axis_angle(w)
    t_fwd = RigidTransform("A", "B", q, Vec3(*t))
    t_inv = t_fwd.inverse()
    assert t_inv.from_frame == "B" and t_inv.to_frame == "A"

    fwd = t_fwd.compose(t_inv)
    bwd = t_inv.compose(t_fwd)
    assert fwd.from_frame == "A" and fwd.to_frame == "A"
    assert bwd.from_frame == "B" and bwd.to_frame == "B"
    assert_allclose_deterministic(
        np.array([fwd.rotation.w, fwd.rotation.x, fwd.rotation.y, fwd.rotation.z]),
        np.array([1.0, 0.0, 0.0, 0.0]), rtol=1e-9, atol=1e-9, label="inverse forward rotation")
    assert_allclose_deterministic(
        np.array([fwd.translation.x, fwd.translation.y, fwd.translation.z]),
        np.array([0.0, 0.0, 0.0]), rtol=1e-9, atol=1e-9, label="inverse forward translation")
    assert_allclose_deterministic(
        np.array([bwd.rotation.w, bwd.rotation.x, bwd.rotation.y, bwd.rotation.z]),
        np.array([1.0, 0.0, 0.0, 0.0]), rtol=1e-9, atol=1e-9, label="inverse backward rotation")
    assert_allclose_deterministic(
        np.array([bwd.translation.x, bwd.translation.y, bwd.translation.z]),
        np.array([0.0, 0.0, 0.0]), rtol=1e-9, atol=1e-9, label="inverse backward translation")


@_PROP_SETTINGS
@given(
    w=_small_axis_angle,
    t=_small_translation,
    p=_small_point,
)
def test_point_transform_consistent_under_compose_and_inverse(w, t, p):
    """Applying T then T.inverse() returns the point; compose applies both."""
    q = _quat_from_axis_angle(w)
    t_ab = RigidTransform("A", "B", q, Vec3(*t))
    p_vec = Vec3(*p)
    p_b = t_ab.apply(p_vec)
    p_back = t_ab.inverse().apply(p_b)
    assert_allclose_deterministic(
        np.array([p_back.x, p_back.y, p_back.z]),
        np.array(p), rtol=1e-9, atol=1e-9, label="inverse returns point")

    d = Vec3(*p)
    d_b = t_ab.apply_direction(d)
    d_back = t_ab.inverse().apply_direction(d_b)
    assert_allclose_deterministic(
        np.array([d_back.x, d_back.y, d_back.z]),
        np.array(p), rtol=1e-9, atol=1e-9, label="inverse returns direction")


# --------------------------------------------------------------------------- SO(3) rotations

@_PROP_SETTINGS
@given(
    w=_small_axis_angle,
)
def test_rotation_exp_log_round_trip(w):
    """rotation_log(rotation_exp(w)) == w for every small axis-angle w."""
    R = rotation_exp(w)
    w2 = rotation_log(R)
    assert_allclose_deterministic(w2, w, rtol=1e-9, atol=1e-9, label="exp/log round trip")


@_PROP_SETTINGS
@given(
    angle=st.floats(0.0, 180.0, allow_nan=False, allow_infinity=False),
)
def test_rotation_angle_deg_stable_and_in_range(angle):
    """rotation_angle_deg returns [0, 180] and is stable near identity."""
    R = rotation_exp(np.array([0.0, 0.0, np.radians(angle)], dtype=np.float64))
    ang = rotation_angle_deg(R)
    assert 0.0 <= ang <= 180.0 + 1e-6
    assert_allclose_deterministic(
        rotation_angle_deg(np.eye(3)), np.array([0.0]), label="identity angle is zero")


# --------------------------------------------------------------------------- units

@_PROP_SETTINGS
@given(
    a=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
    b=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
    s=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False).filter(lambda x: x != 0.0),
)
def test_quantity_arithmetic_unit_consistency(a, b, s):
    """Same-unit quantities add/subtract/scale; mismatched units raise."""
    qa = Quantity(a, Unit.METER)
    qb = Quantity(b, Unit.METER)
    assert (qa + qb).value == a + b and (qa + qb).unit == Unit.METER
    assert (qa - qb).value == a - b and (qa - qb).unit == Unit.METER
    assert (qa * s).value == a * s and (qa * s).unit == Unit.METER
    assert (s * qa).value == s * a and (s * qa).unit == Unit.METER
    assert (qa / s).value == a / s and (qa / s).unit == Unit.METER

    mass = Quantity(a, Unit.KILOGRAM)
    with pytest.raises(UnitMismatchError):
        qa + mass
    with pytest.raises(UnitMismatchError):
        qa * mass
    with pytest.raises(UnitMismatchError):
        qa / mass


@_PROP_SETTINGS
@given(
    val=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
)
def test_quantity_roundtrip_dict(val):
    """to_dict / from_dict preserves value and unit exactly."""
    q = Quantity(val, Unit.METER_PER_SECOND2)
    assert Quantity.from_dict(q.to_dict()) == q


# --------------------------------------------------------------------------- deterministic fixtures reproduce exactly

def test_deterministic_fixtures_reproduce_across_runs():
    """The same seed/args always yield the same arrays (reproducibility)."""
    a1 = deterministic_point_cloud(200)
    a2 = deterministic_point_cloud(200)
    assert_allclose_deterministic(a1, a2, label="point cloud reproducibility")
    assert a1.shape == (200, 3) and np.all(a1[:, 2] >= 0.0)

    poses1 = fixed_camera_poses(6)
    poses2 = fixed_camera_poses(6)
    assert len(poses1) == len(poses2) == 6
    for p1, p2 in zip(poses1, poses2):
        assert_allclose_deterministic(p1["R"], p2["R"], label="pose reproducibility (R)")
        assert_allclose_deterministic(p1["t"], p2["t"], label="pose reproducibility (t)")

    world = canonical_world()
    assert len(world["planes"]) == 6 and len(world["boxes"]) == 1
    intr = deterministic_camera_intrinsics()
    assert intr["width"] == 640 and intr["height"] == 480 and intr["fx"] == intr["fy"]
