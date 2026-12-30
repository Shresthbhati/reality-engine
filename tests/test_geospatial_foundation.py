"""Round-trip and numerical-precision tests for Reality Engine's geospatial
foundation (coordinate frames, units, axis order, georeferencing, scale).

Covers the owned surface:
- engine.core.rigid_transform (RigidTransform, named frames)
- world_ir.coordinates (Transform with explicit scale, CoordinateMetadata,
  CoordinateRegistry chaining)
- world_ir.geo (GeoAnchor local <-> geographic)
- reconstruction.calibration.transforms (WGS84 <-> ECEF <-> ENU)
- reconstruction.scale.georeferencing (Umeyama Sim(3), GNSS georeferencing)
- reconstruction.scale.teaser_solver (TEASER++ Sim(3) scale recovery)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.core.rigid_transform import Quat, RigidTransform, Vec3
from reconstruction.calibration.transforms import (
    ecef_to_geodetic,
    enu_to_geodetic,
    geodetic_to_ecef,
    geodetic_to_enu,
)
from reconstruction.scale.georeferencing import (
    GeodeticPoint,
    align_georeference_ransac,
    enu_to_lla,
    georeference_world_from_gnss,
    lla_to_ecef,
    lla_to_enu,
    solve_umeyama_sim3,
)
from reconstruction.scale.teaser_solver import TeaserRegistrationSolver
from world_ir.coordinates import CoordinateMetadata, Frame, Transform
from world_ir.geo import GeoAnchor
from world_ir.world_v1 import WorldIR

# ---------------------------------------------------------------------------
# 1. WGS84 <-> ECEF round-trip (two independent implementations agree)
# ---------------------------------------------------------------------------


def test_wgs84_ecef_roundtrip_submillimeter():
    cases = [
        (37.7749, -122.4194, 30.5),   # San Francisco
        (51.5074, -0.1278, 15.0),     # London
        (35.6762, 139.6503, 40.0),    # Tokyo
        (-33.8688, 151.2093, 25.0),   # Sydney
        (0.0, 0.0, 0.0),              # equator / prime meridian
        (89.0, 0.0, 100.0),           # near pole
    ]
    for lat, lon, alt in cases:
        ecef = geodetic_to_ecef(lat, lon, alt)
        x, y, z = ecef.x, ecef.y, ecef.z
        # numpy implementation (georeferencing)
        x_n = lla_to_ecef(lat, lon, alt)
        assert abs(x - float(x_n[0])) < 1e-6
        assert abs(y - float(x_n[1])) < 1e-6
        assert abs(z - float(x_n[2])) < 1e-6
        lat_b, lon_b, alt_b = ecef_to_geodetic(ecef)
        assert abs(lat_b - lat) < 1e-7, f"latitude {lat_b} vs {lat}"
        assert abs(lon_b - lon) < 1e-7, f"longitude {lon_b} vs {lon}"
        assert abs(alt_b - alt) < 1e-3, f"altitude {alt_b} vs {alt}"


def test_lla_enu_roundtrip_consistent_across_modules():
    """The calibration-transforms ENU and georeferencing ENU must agree."""
    ref_lat, ref_lon, ref_alt = 37.7749, -122.4194, 10.0
    points = [
        (37.7758, -122.4180, 15.0),
        (37.7740, -122.4205, 5.0),
        (37.7760, -122.4210, 22.0),
    ]
    for lat, lon, alt in points:
        a = geodetic_to_enu(lat, lon, alt, ref_lat, ref_lon, ref_alt)
        b = lla_to_enu(lat, lon, alt, ref_lat, ref_lon, ref_alt)
        assert abs(a.x - float(b[0])) < 1e-6
        assert abs(a.y - float(b[1])) < 1e-6
        assert abs(a.z - float(b[2])) < 1e-6
        # inverse path
        lat_b, lon_b, alt_b = enu_to_geodetic(a.x, a.y, a.z, ref_lat, ref_lon, ref_alt)
        assert abs(lat_b - lat) < 1e-6
        assert abs(lon_b - lon) < 1e-6
        assert abs(alt_b - alt) < 1e-2


# ---------------------------------------------------------------------------
# 2. GeoAnchor local <-> geographic round-trip + export precision
# ---------------------------------------------------------------------------


def test_geoanchor_local_geographic_roundtrip():
    anchor = GeoAnchor(latitude=37.7749, longitude=-122.4194, altitude_m=50.0, heading_deg=30.0)
    local_points = [(0.0, 0.0, 0.0), (10.0, 20.0, 5.0), (-50.0, 100.0, -10.0)]
    for x, y, z in local_points:
        lat, lon, alt = anchor.local_to_geographic(x, y, z)
        x_b, y_b, z_b = anchor.geographic_to_local(lat, lon, alt)
        assert abs(x_b - x) < 1e-3, f"x {x_b} vs {x}"
        assert abs(y_b - y) < 1e-3, f"y {y_b} vs {y}"
        assert abs(z_b - z) < 1e-3, f"z {z_b} vs {z}"


def test_geoanchor_export_preserves_coordinate_metadata():
    """to_dict/from_dict must round-trip exactly (no lossy rounding)."""
    anchor = GeoAnchor(
        latitude=37.77492812,
        longitude=-122.41941516,
        altitude_m=50.123456,
        heading_deg=30.123456,
        crs="EPSG:4326",
        accuracy_m=1.2345,
        source="gnss_sensor",
    )
    back = GeoAnchor.from_dict(anchor.to_dict())
    assert back.latitude == anchor.latitude
    assert back.longitude == anchor.longitude
    assert back.altitude_m == anchor.altitude_m
    assert back.heading_deg == anchor.heading_deg
    assert back.crs == anchor.crs
    assert back.source == anchor.source
    assert back.accuracy_m == anchor.accuracy_m


# ---------------------------------------------------------------------------
# 3. RigidTransform named-frame round-trip (core)
# ---------------------------------------------------------------------------


def test_rigid_transform_compose_inverse_roundtrip():
    t_ab = RigidTransform(
        from_frame="A",
        to_frame="B",
        rotation=Quat.identity(),
        translation=Vec3(1.0, 2.0, 3.0),
    )
    t_bc = RigidTransform(
        from_frame="B",
        to_frame="C",
        rotation=Quat.identity(),
        translation=Vec3(4.0, 5.0, 6.0),
    )
    t_ac = t_ab.compose(t_bc)
    assert t_ac.from_frame == "A"
    assert t_ac.to_frame == "C"
    p_a = Vec3(1.0, 0.0, 0.0)
    p_c_direct = t_ac.apply(p_a)
    p_c_steps = t_bc.apply(t_ab.apply(p_a))
    assert p_c_direct == p_c_steps
    # inverse round-trip: A->B->A ~ identity
    t_aba = t_ab.compose(t_ab.inverse())
    assert t_aba.from_frame == "A" and t_aba.to_frame == "A"
    assert t_aba.apply(p_a) == p_a
    # mis-ordered chain must raise
    with pytest.raises(Exception):
        t_ab.compose(RigidTransform(from_frame="X", to_frame="Y"))


# ---------------------------------------------------------------------------
# 4. world_ir.coordinates Transform: scale-aware compose / inverse round-trip
# ---------------------------------------------------------------------------


def _sim3_matrix(R: np.ndarray, t: np.ndarray, scale: float) -> tuple:
    """Rigid [R | t] matrix; scale is carried separately in Transform.scale."""
    return (
        (float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(t[0])),
        (float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(t[1])),
        (float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(t[2])),
        (0.0, 0.0, 0.0, 1.0),
    )


def test_coordinates_transform_scale_roundtrip():
    theta = math.radians(25.0)
    R = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                  [math.sin(theta), math.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    t = np.array([10.0, -5.0, 3.0])
    scale = 2.5
    T = Transform(
        source_frame=Frame.WORLD,
        target_frame=Frame.ENU,
        matrix=_sim3_matrix(R, t, scale),
        scale=scale,
    )
    p = np.array([1.0, 2.0, 3.0])
    expected = scale * (R @ p) + t
    got = T.apply(tuple(p))
    assert abs(got[0] - expected[0]) < 1e-9
    assert abs(got[1] - expected[1]) < 1e-9
    assert abs(got[2] - expected[2]) < 1e-9
    # inverse round-trip
    T_inv = T.inverse()
    assert T_inv.source_frame == Frame.ENU and T_inv.target_frame == Frame.WORLD
    assert abs(T_inv.scale - (1.0 / scale)) < 1e-12
    p_back = T_inv.apply(got)
    assert abs(p_back[0] - p[0]) < 1e-8
    assert abs(p_back[1] - p[1]) < 1e-8
    assert abs(p_back[2] - p[2]) < 1e-8
    # dict round-trip keeps scale
    T2 = Transform.from_dict(T.to_dict())
    assert T2.scale == scale
    assert T2.apply(tuple(p)) == T.apply(tuple(p))


def test_coordinates_transform_then_composes_scale():
    R1 = np.eye(3)
    t1 = np.array([1.0, 0.0, 0.0])
    s1 = 2.0
    R2 = np.eye(3)
    t2 = np.array([0.0, 3.0, 0.0])
    s2 = 4.0
    T1 = Transform(source_frame=Frame.CAMERA, target_frame=Frame.SESSION_LOCAL,
                   matrix=_sim3_matrix(R1, t1, s1), scale=s1)
    T2 = Transform(source_frame=Frame.SESSION_LOCAL, target_frame=Frame.WORLD,
                   matrix=_sim3_matrix(R2, t2, s2), scale=s2)
    T = T1.then(T2)
    assert T.scale == s1 * s2 == 8.0
    p = np.array([1.0, 2.0, 3.0])
    expected = s2 * (R2 @ (s1 * (R1 @ p) + t1)) + t2
    got = T.apply(tuple(p))
    assert abs(got[0] - expected[0]) < 1e-9
    assert abs(got[1] - expected[1]) < 1e-9
    assert abs(got[2] - expected[2]) < 1e-9
    # then with inverse returns identity-ish
    T_round = T1.then(T2).then(T2.inverse()).then(T1.inverse())
    assert abs(T_round.scale - 1.0) < 1e-9
    assert abs(T_round.apply((1.0, 2.0, 3.0))[0] - 1.0) < 1e-8


# ---------------------------------------------------------------------------
# 5. CoordinateMetadata canonical representation round-trip
# ---------------------------------------------------------------------------


def test_coordinate_metadata_roundtrip():
    meta = CoordinateMetadata(
        frame="ENU@37.7749,-122.4194",
        unit="meter",
        axis_order="East-North-Up",
        vertical_datum="ellipsoidal",
        crs="EPSG:4326",
        reference_origin=(37.7749, -122.4194, 10.0),
        epoch=1609459200.0,
    )
    back = CoordinateMetadata.from_dict(meta.to_dict())
    assert back.frame == meta.frame
    assert back.unit == meta.unit
    assert back.axis_order == meta.axis_order
    assert back.vertical_datum == meta.vertical_datum
    assert back.crs == meta.crs
    assert back.reference_origin == meta.reference_origin
    assert back.epoch == meta.epoch

    # unset fields are None, never assumed
    bare = CoordinateMetadata(frame="CAMERA")
    assert bare.unit == "meter"  # default
    assert bare.axis_order is None
    assert bare.vertical_datum is None
    assert bare.crs is None
    assert bare.reference_origin is None
    assert bare.epoch is None
    assert CoordinateMetadata.from_dict(bare.to_dict()) == bare


# ---------------------------------------------------------------------------
# 6. Chained-transform accumulated numerical error (precision)
# ---------------------------------------------------------------------------


def test_chained_transform_accumulated_error_bounded():
    """Composing then inverting N small random transforms must not drift."""
    rng = np.random.default_rng(0)
    N = 50
    transforms = []
    frame_names = [f"F{i}" for i in range(N + 1)]
    for i in range(N):
        angle = rng.uniform(-0.1, 0.1)
        R = np.array([[math.cos(angle), -math.sin(angle), 0.0],
                      [math.sin(angle), math.cos(angle), 0.0],
                      [0.0, 0.0, 1.0]])
        t = rng.uniform(-0.5, 0.5, 3)
        s = rng.uniform(0.99, 1.01)
        transforms.append(Transform(
            source_frame=frame_names[i], target_frame=frame_names[i + 1],
            matrix=_sim3_matrix(R, t, s), scale=s,
        ))
    chain = transforms[0]
    for tr in transforms[1:]:
        chain = chain.then(tr)
    inv = chain.inverse()
    p = (12.3, -4.5, 7.8)
    p_fwd = chain.apply(p)
    p_back = inv.apply(p_fwd)
    err = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, p_back)))
    assert err < 1e-6, f"accumulated round-trip error {err:.3e} over {N} transforms"
    assert abs(chain.scale) > 0.0


# ---------------------------------------------------------------------------
# 7. Umeyama Sim(3) scale recovery precision
# ---------------------------------------------------------------------------


def test_umeyama_scale_recovery_precision():
    rng = np.random.default_rng(1)
    src = rng.uniform(-10.0, 10.0, size=(30, 3))
    gt_scale = 1.7
    theta = math.radians(40.0)
    R = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                  [math.sin(theta), math.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    t = np.array([50.0, -25.0, 8.0])
    dst = gt_scale * (src @ R.T) + t
    s, Rr, tr = solve_umeyama_sim3(src, dst, with_scale=True)
    assert abs(s - gt_scale) < 1e-6
    np.testing.assert_allclose(Rr, R, atol=1e-6)
    np.testing.assert_allclose(tr, t, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. TEASER++ scale recovery (estimate_scale path)
# ---------------------------------------------------------------------------


def test_teaser_scale_recovery():
    rng = np.random.default_rng(2)
    src = rng.uniform(-5.0, 5.0, size=(25, 3))
    gt_scale = 0.8
    theta = math.radians(15.0)
    R = np.array([[math.cos(theta), -math.sin(theta), 0.0],
                  [math.sin(theta), math.cos(theta), 0.0],
                  [0.0, 0.0, 1.0]])
    t = np.array([1.0, 2.0, 3.0])
    target = gt_scale * (src @ R.T) + t + rng.normal(0, 0.001, size=src.shape)
    result = TeaserRegistrationSolver(noise_bound=0.01).solve(src, target, estimate_scale=True)
    assert abs(result.scale - gt_scale) < 1e-3
    assert result.inlier_count == 25


# ---------------------------------------------------------------------------
# 9. GNSS georeferencing: world Transform carries scale explicitly + inverse OK
# ---------------------------------------------------------------------------


def test_georeferencing_world_transform_scale_explicit():
    world = WorldIR()
    camera_poses = [
        ("cam_01", np.array([0.0, 0.0, 0.0])),
        ("cam_02", np.array([10.0, 0.0, 0.0])),
        ("cam_03", np.array([20.0, 0.0, 0.0])),
        ("cam_04", np.array([20.0, 15.0, 0.0])),
        ("cam_05", np.array([0.0, 15.0, 0.0])),
    ]
    ref_lat, ref_lon, ref_alt = 28.6139, 77.2090, 215.0
    ref_origin = GeodeticPoint(ref_lat, ref_lon, ref_alt)
    gnss_records = []
    for ev_id, local_xyz in camera_poses:
        enu_e = float(local_xyz[0]) + 100.0
        enu_n = float(local_xyz[1]) + 200.0
        enu_u = float(local_xyz[2])
        lat, lon, alt = enu_to_lla(enu_e, enu_n, enu_u, ref_lat, ref_lon, ref_alt)
        gnss_records.append((ev_id, lat, lon, alt))
    result = georeference_world_from_gnss(
        world=world,
        camera_poses=camera_poses,
        gnss_records=gnss_records,
        reference_origin=ref_origin,
    )
    assert result.success
    tf = world.transforms["world_to_enu"]
    assert tf.source_frame == Frame.WORLD
    assert tf.target_frame == Frame.ENU
    # scale carried explicitly, not smuggled into the matrix diagonal
    assert abs(tf.scale - 1.0) < 1e-6
    # Transform.apply reproduces the Sim(3): p_enu = 1.0*(R@p) + t
    p_local = camera_poses[0][1]
    got = tf.apply(tuple(p_local))
    expected = tuple(np.array([100.0, 200.0, 0.0]))
    assert abs(got[0] - expected[0]) < 1e-3
    assert abs(got[1] - expected[1]) < 1e-3
    assert abs(got[2] - expected[2]) < 1e-3
    # inverse maps ENU back to local
    p_back = tf.inverse().apply(got)
    assert abs(p_back[0] - p_local[0]) < 1e-3
    assert abs(p_back[1] - p_local[1]) < 1e-3
    assert abs(p_back[2] - p_local[2]) < 1e-3


def test_ransac_outlier_scale_recovery():
    ref_origin = GeodeticPoint(37.7749, -122.4194, 10.0)
    src_pts = np.array([[i * 5.0, i * 0.5, i * 0.2] for i in range(12)], dtype=np.float64)
    gt_scale = 1.05
    dst = gt_scale * src_pts + np.array([50.0, 25.0, 2.0])
    dst[3] += np.array([25.0, -30.0, 15.0])   # multipath outlier
    dst[7] += np.array([-40.0, 35.0, -20.0])  # multipath outlier
    result = align_georeference_ransac(src_pts, dst, ref_origin, max_inlier_residual_m=2.0)
    assert result.success
    assert abs(result.diagnostics.scale_factor - gt_scale) < 1e-3
    assert 3 not in result.inlier_indices
    assert 7 not in result.inlier_indices
