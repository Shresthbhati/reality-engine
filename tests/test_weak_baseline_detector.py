"""Tests for weak-baseline detector (weak_baseline_detector.py).

Tests baseline angle classification, weak/strong baseline detection,
and multi-camera baseline analysis.
"""

from __future__ import annotations

import pytest

from engine.multiengine.weak_baseline_detector import (
    BaselineInfo,
    BaselineReport,
    DEFAULT_MIN_ANGLE_DEG,
    DEFAULT_GOOD_ANGLE_DEG,
    DEFAULT_MIN_BASELINE_TO_DEPTH,
    DEFAULT_GOOD_BASELINE_TO_DEPTH,
    analyze_baseline,
    analyze_all_baselines,
    classify_baseline,
    recommend_baseline_improvements,
)


# ---------------------------------------------------------------------------
# classify_baseline tests
# ---------------------------------------------------------------------------

def test_classify_weak_small_angle():
    """Angle below threshold => weak, regardless of depth."""
    enabled, reason = classify_baseline(
        angle_deg=2.0,
        baseline_to_depth=0.5,
        min_angle_deg=DEFAULT_MIN_ANGLE_DEG,
    )
    assert enabled is True
    assert reason is not None
    assert "angle" in reason.lower()


def test_classify_strong_large_angle():
    """Large angle => strong baseline."""
    enabled, reason = classify_baseline(
        angle_deg=45.0,
        baseline_to_depth=0.1,
        min_angle_deg=DEFAULT_MIN_ANGLE_DEG,
        good_angle_deg=DEFAULT_GOOD_ANGLE_DEG,
    )
    assert enabled is False
    assert reason is None


def test_classify_weak_low_b2d():
    """Small baseline/depth ratio => weak, even with good angle."""
    enabled, reason = classify_baseline(
        angle_deg=60.0,
        baseline_to_depth=0.01,
        min_angle_deg=DEFAULT_MIN_ANGLE_DEG,
        good_angle_deg=DEFAULT_GOOD_ANGLE_DEG,
        min_baseline_to_depth=DEFAULT_MIN_BASELINE_TO_DEPTH,
        good_baseline_to_depth=DEFAULT_GOOD_BASELINE_TO_DEPTH,
    )
    assert enabled is True
    assert reason is not None
    assert "baseline/depth" in reason.lower()


def test_classify_strong_good_b2d():
    """Good baseline/depth ratio => strong."""
    enabled, reason = classify_baseline(
        angle_deg=30.0,
        baseline_to_depth=0.2,
        min_angle_deg=DEFAULT_MIN_ANGLE_DEG,
        good_angle_deg=DEFAULT_GOOD_ANGLE_DEG,
        min_baseline_to_depth=DEFAULT_MIN_BASELINE_TO_DEPTH,
        good_baseline_to_depth=DEFAULT_GOOD_BASELINE_TO_DEPTH,
    )
    assert enabled is False
    assert reason is None


# ---------------------------------------------------------------------------
# analyze_baseline tests
# ---------------------------------------------------------------------------

def test_analyze_baseline_weak():
    info = analyze_baseline(
        "cam_a", "cam_b",
        viewing_dir_a=(1.0, 0.0, 0.0),
        viewing_dir_b=(1.0, 0.01, 0.0),  # nearly same direction
        position_a=(0.0, 0.0, 0.0),
        position_b=(1.0, 0.0, 0.0),
        depth_m=10.0,
    )
    assert info.camera_id_a == "cam_a"
    assert info.camera_id_b == "cam_b"
    assert info.baseline_angle_deg < DEFAULT_MIN_ANGLE_DEG
    assert info.is_weak is True
    assert info.reason is not None
    assert "angle" in info.reason.lower()


def test_analyze_baseline_strong():
    info = analyze_baseline(
        "cam_a", "cam_b",
        viewing_dir_a=(1.0, 0.0, 0.0),
        viewing_dir_b=(0.0, 1.0, 0.0),  # 90 deg apart
        position_a=(0.0, 0.0, 0.0),
        position_b=(5.0, 0.0, 0.0),
        depth_m=10.0,
    )
    assert info.baseline_angle_deg > DEFAULT_GOOD_ANGLE_DEG
    assert info.is_weak is False
    assert info.reason is None
    assert info.baseline_distance_m == 5.0
    assert abs(info.baseline_to_depth_ratio - 0.5) < 1e-6


def test_analyze_baseline_no_positions():
    info = analyze_baseline(
        "cam_a", "cam_b",
        viewing_dir_a=(1.0, 0.0, 0.0),
        viewing_dir_b=(0.0, 1.0, 0.0),
    )
    assert info.baseline_distance_m is None
    assert info.baseline_to_depth_ratio is None
    assert info.is_weak is False  # angle is good (90 deg)


def test_analyze_baseline_no_depth():
    info = analyze_baseline(
        "cam_a", "cam_b",
        viewing_dir_a=(1.0, 0.0, 0.0),
        viewing_dir_b=(1.0, 0.01, 0.0),
        position_a=(0.0, 0.0, 0.0),
        position_b=(0.5, 0.0, 0.0),
        depth_m=None,
    )
    assert info.baseline_to_depth_ratio is None
    # Small angle => still weak even without depth
    assert info.is_weak is True


# ---------------------------------------------------------------------------
# analyze_all_baselines tests
# ---------------------------------------------------------------------------

def test_analyze_all_baselines_all_weak():
    cameras = {
        "c1": (0.0, 0.0, 0.0),
        "c2": (0.1, 0.0, 0.0),
        "c3": (0.2, 0.0, 0.0),
    }
    views = {
        "c1": (1.0, 0.0, 0.0),
        "c2": (1.0, 0.01, 0.0),
        "c3": (1.0, 0.02, 0.0),
    }
    report = analyze_all_baselines(cameras, views)
    assert report.total_pairs == 3  # 3 choose 2
    assert report.weak_pairs == 3
    assert report.strong_pairs == 0
    assert len(report.weak_camera_ids) == 3
    assert report.min_angle_deg < DEFAULT_MIN_ANGLE_DEG


def test_analyze_all_baselines_all_strong():
    cameras = {
        "c1": (0.0, 0.0, 0.0),
        "c2": (5.0, 0.0, 0.0),
        "c3": (0.0, 5.0, 0.0),
    }
    views = {
        "c1": (1.0, 0.0, 0.0),
        "c2": (0.0, 1.0, 0.0),
        "c3": (-1.0, 0.0, 0.0),
    }
    report = analyze_all_baselines(cameras, views)
    assert report.total_pairs == 3
    assert report.strong_pairs == 3
    assert report.weak_pairs == 0
    assert len(report.weak_camera_ids) == 0


def test_analyze_all_baselines_mixed():
    cameras = {
        "c1": (0.0, 0.0, 0.0),
        "c2": (0.1, 0.0, 0.0),   # close to c1
        "c3": (10.0, 0.0, 0.0),   # far from both
    }
    views = {
        "c1": (1.0, 0.0, 0.0),
        "c2": (1.0, 0.01, 0.0),   # nearly same view as c1
        "c3": (-1.0, 0.0, 0.0),   # opposite view
    }
    report = analyze_all_baselines(cameras, views)
    assert report.total_pairs == 3
    assert report.weak_pairs >= 1  # c1-c2 should be weak
    assert "c1" in report.weak_camera_ids
    assert "c2" in report.weak_camera_ids


def test_analyze_all_baselines_empty():
    report = analyze_all_baselines({}, {})
    assert report.total_pairs == 0
    assert report.weak_pairs == 0
    assert report.strong_pairs == 0
    assert report.min_angle_deg is None
    assert report.max_angle_deg is None
    assert report.mean_angle_deg is None


# ---------------------------------------------------------------------------
# recommend_baseline_improvements tests
# ---------------------------------------------------------------------------

def test_recommend_baseline_improvements_all_strong():
    report = BaselineReport(
        total_pairs=3,
        weak_pairs=0,
        strong_pairs=3,
        weak_camera_ids=set(),
        min_angle_deg=45.0,
        max_angle_deg=90.0,
        mean_angle_deg=60.0,
        mean_baseline_to_depth=0.3,
        weak_pair_details=[],
    )
    recs = recommend_baseline_improvements(report)
    assert len(recs) == 1
    assert "acceptable" in recs[0].lower()


def test_recommend_baseline_improvements_weak():
    report = BaselineReport(
        total_pairs=3,
        weak_pairs=2,
        strong_pairs=1,
        weak_camera_ids={"c1", "c2"},
        min_angle_deg=5.0,
        max_angle_deg=80.0,
        mean_angle_deg=30.0,
        mean_baseline_to_depth=0.02,
        weak_pair_details=[
            BaselineInfo("c1", "c2", 5.0, 0.5, 10.0, 0.05, True, "angle too small"),
            BaselineInfo("c2", "c3", 10.0, 2.0, 10.0, 0.2, False, None),
        ],
    )
    recs = recommend_baseline_improvements(report)
    assert len(recs) >= 2
    assert any("c1" in r for r in recs)
    assert any("c2" in r for r in recs)
    assert any("baseline" in r.lower() for r in recs)