"""Unit tests for ``reconstruction.multiscale.frame_chain.FrameChain``.

Synthetic fixtures: known Sim(3) transforms between hierarchy levels, known scale
drift, known cycle inconsistency. CPU-only, Sim(3) math only.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from engine.multiengine.alignment import FrameGraph, Sim3
from reconstruction.multiscale.frame_chain import (
    ChainLink,
    FrameChain,
    LevelReport,
)
from reconstruction.similarity import umeyama


def _sim3(scale: float, yaw_deg: float, translation: tuple[float, float, float]) -> Sim3:
    """Build a Sim3 with rotation about +Z by yaw_deg."""
    theta = math.radians(yaw_deg)
    R = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return Sim3.from_arrays(scale, R, np.array(translation, dtype=float))


def _make_graph() -> FrameGraph:
    g = FrameGraph()
    for fid in ("room", "storey", "building", "plot", "block"):
        g.add_frame(
            __import__("engine.multiengine.alignment", fromlist=["Frame"]).Frame(
                fid, scale_state="unknown"
            )
        )
    return g


def _chain_with_levels() -> FrameChain:
    g = _make_graph()
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        _sim3(1.0, 10.0, (1.0, 2.0, 0.0)),
        source="umeyama_room_storey",
        scale_anchored=False,
        child_level="room",
        parent_level="storey",
    )
    c.add_link(
        "storey",
        "building",
        _sim3(1.0, -5.0, (3.0, -1.0, 0.0)),
        source="umeyama_storey_building",
        scale_anchored=False,
        child_level="storey",
        parent_level="building",
    )
    c.add_link(
        "building",
        "plot",
        _sim3(1.0, 0.0, (10.0, 5.0, 0.0)),
        source="umeyama_building_plot",
        scale_anchored=False,
        child_level="building",
        parent_level="plot",
    )
    return c


def test_composes_known_transforms():
    """Room->storey->building->plot composition matches hand-computed Sim(3)."""
    chain = _chain_with_levels()
    reports = chain.compose_to_root("room")
    assert len(reports) == 4  # room, storey, building, plot

    root = reports[-1]
    assert root.frame_id == "plot"
    assert root.parent_frame is None

    # Expected: room->storey (s=1, yaw=10, t=(1,2,0)) then storey->building (s=1, yaw=-5, t=(3,-1,0))
    # then building->plot (s=1, yaw=0, t=(10,5,0))
    # Composed scale = 1.0
    assert root.cumulative_scale == pytest.approx(1.0, abs=1e-9)
    # Composed rotation = 10 + (-5) + 0 = 5 deg about Z
    assert root.cumulative_rot_deg == pytest.approx(5.0, abs=1e-6)
    # Composed translation: t_plot = t_bp + R_bp @ (s_bp * (t_sb + R_sb @ t_rs))
    # R_bp = I, so t_plot = (10,5,0) + (3,-1,0) + R(-5deg) @ (1,2,0)
    R5 = np.array(
        [
            [math.cos(math.radians(-5.0)), -math.sin(math.radians(-5.0)), 0.0],
            [math.sin(math.radians(-5.0)), math.cos(math.radians(-5.0)), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    t_rs = np.array([1.0, 2.0, 0.0])
    expected_t = np.array([10.0, 5.0, 0.0]) + np.array([3.0, -1.0, 0.0]) + R5 @ t_rs
    assert root.cumulative_translation == pytest.approx(
        tuple(float(v) for v in expected_t), abs=1e-6
    )


def test_level_reports_in_order():
    """Reports are ordered leaf -> root."""
    chain = _chain_with_levels()
    reports = chain.compose_to_root("room")
    assert [r.frame_id for r in reports] == ["room", "storey", "building", "plot"]
    assert [r.level for r in reports] == ["room", "storey", "building", "plot"]
    assert reports[0].cumulative_scale == 1.0
    assert reports[0].cumulative_rot_deg == 0.0
    assert reports[0].cumulative_translation == (0.0, 0.0, 0.0)


def test_scale_drift_detected_on_anchored_link():
    """A scale-anchored link with scale != 1.0 flags drift."""
    g = FrameGraph()
    for fid in ("room", "storey"):
        from engine.multiengine.alignment import Frame

        g.add_frame(Frame(fid, scale_state="metric"))
    c = FrameChain(g, drift_tolerance=0.05)
    c.add_link(
        "room",
        "storey",
        _sim3(1.08, 0.0, (0.0, 0.0, 0.0)),
        source="calibrated",
        scale_anchored=True,
        child_level="room",
        parent_level="storey",
    )
    report = c.report("room")
    assert report["drift_detected"] is True
    assert report["scale_consistent"] is False
    assert any(link["drift_detected"] for link in report["links"])
    assert "1.08" in report["drift_detail"]


def test_no_drift_on_unanchored_link():
    """An unanchored (SfM-gauge) link with scale != 1.0 does not flag drift."""
    g = FrameGraph()
    for fid in ("room", "storey"):
        from engine.multiengine.alignment import Frame

        g.add_frame(Frame(fid, scale_state="relative"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        _sim3(2.5, 0.0, (0.0, 0.0, 0.0)),
        source="umeyama_sfm",
        scale_anchored=False,
        child_level="room",
        parent_level="storey",
    )
    report = c.report("room")
    assert report["drift_detected"] is False
    assert report["scale_consistent"] is True
    assert report["cumulative_scale"] == pytest.approx(2.5)


def test_uncertainty_propagation():
    """Relative scale and rotation uncertainties accumulate in quadrature."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey", "building"):
        g.add_frame(Frame(fid, scale_state="unknown"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        _sim3(1.0, 0.0, (0.0, 0.0, 0.0)),
        source="a",
        scale_anchored=False,
        scale_uncertainty=0.02,
        rot_uncertainty_deg=1.0,
        trans_uncertainty=0.05,
        child_level="room",
        parent_level="storey",
    )
    c.add_link(
        "storey",
        "building",
        _sim3(1.0, 0.0, (0.0, 0.0, 0.0)),
        source="b",
        scale_anchored=False,
        scale_uncertainty=0.03,
        rot_uncertainty_deg=2.0,
        trans_uncertainty=0.07,
        child_level="storey",
        parent_level="building",
    )
    reports = c.compose_to_root("room")
    root = reports[-1]
    assert root.scale_uncertainty == pytest.approx(math.sqrt(0.02**2 + 0.03**2), abs=1e-6)
    assert root.rot_uncertainty_deg == pytest.approx(math.sqrt(1.0**2 + 2.0**2), abs=1e-6)
    assert root.trans_uncertainty == pytest.approx(math.sqrt(0.05**2 + 0.07**2), abs=1e-6)


def test_json_serialisable():
    """The full report round-trips through JSON."""
    chain = _chain_with_levels()
    report = chain.report("room")
    payload = json.dumps(report)
    assert isinstance(payload, str)
    loaded = json.loads(payload)
    assert loaded["leaf_frame"] == "room"
    assert loaded["root_frame"] == "plot"
    assert loaded["cumulative_scale"] == pytest.approx(1.0)
    assert len(loaded["levels"]) == 4
    assert len(loaded["links"]) == 3


def test_chain_from_umeyama_estimated_transforms():
    """End-to-end: estimate Sim(3) from synthetic point correspondences via umeyama, then chain."""
    rng = np.random.default_rng(7)
    pts_room = rng.uniform(-5, 5, size=(10, 3))
    pts_room[:, 2] = 0.0  # planar room floor

    # Known transform: storey = 1.0 * R(8deg) @ room + (2.0, -1.0, 0.0)
    gt_scale = 1.0
    gt_yaw = 8.0
    gt_t = np.array([2.0, -1.0, 0.0])
    theta = math.radians(gt_yaw)
    R_gt = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    pts_storey = gt_scale * (pts_room @ R_gt.T) + gt_t

    s, R, t = umeyama(pts_room, pts_storey)
    sim = Sim3.from_arrays(s, R, t)

    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    g.add_frame(Frame("room", scale_state="unknown"))
    g.add_frame(Frame("storey", scale_state="unknown"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        sim,
        source="umeyama",
        scale_anchored=False,
        n_correspondences=10,
        child_level="room",
        parent_level="storey",
    )
    reports = c.compose_to_root("room")
    assert reports[1].cumulative_scale == pytest.approx(gt_scale, abs=1e-4)
    assert abs(reports[1].cumulative_rot_deg - gt_yaw) < 1.0
    et = reports[1].cumulative_translation
    assert et is not None
    assert abs(et[0] - gt_t[0]) < 0.1
    assert abs(et[1] - gt_t[1]) < 0.1


def test_cycle_inconsistency_vs_direct_link():
    """Composed room->storey->building transform vs an independently measured direct room->building transform.

    Since a frame chain is a tree (one parent per frame), the direct room->building measurement is not
    added as a second parent link. Instead it is compared against the composed result to expose
    cycle inconsistency (round-trip disagreement).
    """
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey", "building"):
        g.add_frame(Frame(fid, scale_state="unknown"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        _sim3(1.0, 10.0, (1.0, 0.0, 0.0)),
        source="a",
        child_level="room",
        parent_level="storey",
    )
    c.add_link(
        "storey",
        "building",
        _sim3(1.0, 0.0, (4.0, 0.0, 0.0)),
        source="b",
        child_level="storey",
        parent_level="building",
    )

    reports = c.compose_to_root("room")
    # Composed room->building translation: t_rs + t_sb = (1,0,0) + (4,0,0) = (5,0,0)
    # (storey->building has zero rotation, so no rotation of t_rs)
    expected_t = np.array([1.0, 0.0, 0.0]) + np.array([4.0, 0.0, 0.0])
    composed = reports[-1].cumulative_translation
    assert composed is not None
    assert composed == pytest.approx(tuple(float(v) for v in expected_t), abs=1e-6)

    # Independent direct measurement room->building (identity, disagreeing with composed)
    direct_t = np.array([0.0, 0.0, 0.0])
    err = float(np.linalg.norm(np.array(composed) - direct_t))
    assert err > 0.5  # meaningful cycle inconsistency


def test_cycle_reported_in_full_report():
    """The full report exposes scale drift on an anchored link in the chain."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey", "building"):
        g.add_frame(Frame(fid, scale_state="metric"))
    c = FrameChain(g, drift_tolerance=0.05)
    c.add_link(
        "room",
        "storey",
        _sim3(1.08, 10.0, (1.0, 0.0, 0.0)),
        source="a",
        scale_anchored=True,
        child_level="room",
        parent_level="storey",
    )
    c.add_link(
        "storey",
        "building",
        _sim3(1.0, 0.0, (4.0, 0.0, 0.0)),
        source="b",
        child_level="storey",
        parent_level="building",
    )
    report = c.report("room")
    assert report["drift_detected"] is True
    assert report["scale_consistent"] is False
    assert abs(report["cumulative_scale"] - 1.08) < 1e-6
    assert report["cumulative_rotation_deg"] == pytest.approx(10.0, abs=1e-6)


def test_single_frame_leaf_is_root():
    """A frame with no parent links is its own root: identity report."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    g.add_frame(Frame("room", scale_state="unknown"))
    c = FrameChain(g)
    reports = c.compose_to_root("room")
    assert len(reports) == 1
    assert reports[0].frame_id == "room"
    assert reports[0].parent_frame is None
    assert reports[0].cumulative_scale == 1.0
    assert reports[0].cumulative_rot_deg == 0.0
    assert reports[0].cumulative_translation == (0.0, 0.0, 0.0)


def test_unknown_leaf_raises():
    """compose_to_root on an unknown frame raises."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    g.add_frame(Frame("room", scale_state="unknown"))
    c = FrameChain(g)
    with pytest.raises(ValueError):
        c.compose_to_root("no-such-frame")


def test_registration_error_metrics():
    """Per-link metrics: rotation degrees, translation error, n_correspondences, rms_residual."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    g.add_frame(Frame("room", scale_state="unknown"))
    g.add_frame(Frame("storey", scale_state="unknown"))
    c = FrameChain(g)
    sim = _sim3(1.0, 30.0, (5.0, 5.0, 0.0))
    c.add_link(
        "room",
        "storey",
        sim,
        source="test",
        scale_anchored=False,
        n_correspondences=25,
        rms_residual=0.03,
        child_level="room",
        parent_level="storey",
    )
    report = c.report("room")
    link = report["links"][0]
    assert link["scale"] == pytest.approx(1.0)
    assert link["n_correspondences"] == 25
    assert link["rms_residual"] == pytest.approx(0.03)
    # Rotation of the link itself (30 deg about Z) -- cumulative rot at storey level
    assert report["levels"][1]["cumulative_rotation_deg"] == pytest.approx(30.0, abs=1e-6)
    et = report["levels"][1]["cumulative_translation"]
    assert et is not None
    assert et == pytest.approx((5.0, 5.0, 0.0), abs=1e-6)


def test_drift_tolerance_custom():
    """Custom drift tolerance changes the drift verdict."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey"):
        g.add_frame(Frame(fid, scale_state="metric"))
    c = FrameChain(g, drift_tolerance=0.20)
    c.add_link(
        "room",
        "storey",
        _sim3(1.08, 0.0, (0.0, 0.0, 0.0)),
        source="calibrated",
        scale_anchored=True,
        child_level="room",
        parent_level="storey",
    )
    report = c.report("room")
    assert report["drift_detected"] is False  # 0.08 < 0.20
    assert report["scale_consistent"] is True


def test_multiple_parents_raises():
    """A frame with two parent links raises."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey_a", "storey_b"):
        g.add_frame(Frame(fid, scale_state="unknown"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey_a",
        _sim3(1.0, 0.0, (0.0, 0.0, 0.0)),
        source="a",
        child_level="room",
        parent_level="storey",
    )
    with pytest.raises(ValueError):
        c.add_link(
            "room",
            "storey_b",
            _sim3(1.0, 0.0, (0.0, 0.0, 0.0)),
            source="b",
            child_level="room",
            parent_level="storey",
        )


def test_cycle_in_graph_raises():
    """A cycle in parent links raises on compose."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey"):
        g.add_frame(Frame(fid, scale_state="unknown"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        _sim3(1.0, 0.0, (0.0, 0.0, 0.0)),
        source="a",
        child_level="room",
        parent_level="storey",
    )
    c.add_link(
        "storey",
        "room",
        _sim3(1.0, 0.0, (0.0, 0.0, 0.0)),
        source="b",
        child_level="storey",
        parent_level="room",
    )
    with pytest.raises(ValueError):
        c.compose_to_root("room")


def test_scale_consistency_across_levels():
    """All-anchored chain with scales near 1.0 reports scale_consistent=True."""
    g = FrameGraph()
    from engine.multiengine.alignment import Frame

    for fid in ("room", "storey", "building"):
        g.add_frame(Frame(fid, scale_state="metric"))
    c = FrameChain(g)
    c.add_link(
        "room",
        "storey",
        _sim3(1.01, 0.0, (0.0, 0.0, 0.0)),
        source="a",
        scale_anchored=True,
        child_level="room",
        parent_level="storey",
    )
    c.add_link(
        "storey",
        "building",
        _sim3(0.99, 0.0, (0.0, 0.0, 0.0)),
        source="b",
        scale_anchored=True,
        child_level="storey",
        parent_level="building",
    )
    report = c.report("room")
    # 1.01 * 0.99 = 0.9999, within tolerance
    assert report["scale_consistent"] is True
    assert report["cumulative_scale"] == pytest.approx(0.9999, abs=1e-6)


def test_link_to_dict_jsonable():
    """ChainLink.to_dict is JSON-serialisable."""
    link = ChainLink(
        child_frame="room",
        parent_frame="storey",
        transform=_sim3(1.5, 45.0, (1.0, 2.0, 3.0)),
        source="test",
        scale_anchored=True,
        n_correspondences=10,
        rms_residual=0.05,
        scale_uncertainty=0.02,
        rot_uncertainty_deg=1.5,
        trans_uncertainty=0.1,
    )
    d = link.to_dict()
    json.dumps(d)  # must not raise
    assert d["transform"]["scale"] == pytest.approx(1.5)
    expected_rot = np.array(
        [
            [math.cos(math.radians(45.0)), -math.sin(math.radians(45.0)), 0.0],
            [math.sin(math.radians(45.0)), math.cos(math.radians(45.0)), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    got_rot = np.array(d["transform"]["rotation"], dtype=float)
    np.testing.assert_allclose(got_rot, expected_rot, atol=1e-6)
    assert d["transform"]["translation"] == pytest.approx([1.0, 2.0, 3.0])


def test_level_report_to_dict_jsonable():
    """LevelReport.to_dict is JSON-serialisable."""
    lr = LevelReport(
        level="room",
        frame_id="room",
        parent_frame="storey",
        cumulative_scale=1.0,
        cumulative_rot_deg=5.0,
        cumulative_translation=(1.0, 2.0, 0.0),
        scale_uncertainty=0.02,
        rot_uncertainty_deg=1.0,
        trans_uncertainty=0.05,
        drift_detected=False,
        drift_detail=None,
        scale_consistent=True,
    )
    d = lr.to_dict()
    json.dumps(d)  # must not raise
    assert d["level"] == "room"
    assert d["cumulative_scale"] == 1.0
    assert d["cumulative_translation"] == [1.0, 2.0, 0.0]
