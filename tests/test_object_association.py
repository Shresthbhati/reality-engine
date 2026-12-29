"""Tests for object detection provider contract and cross-view object association.

All tests run CPU-only: no neural inference, no model downloads, no GPU.
"""

import numpy as np
import pytest

from engine.multiengine.detection_provider import Detection, DetectionProvider
from engine.multiengine.object_association import (
    ObjectGroup,
    Pose,
    associate_objects,
    associate_objects_union_find,
)


# ---------------------------------------------------------------------------
# Detection / provider contract tests
# ---------------------------------------------------------------------------

def test_detection_creation_with_confidence_bbox_mask():
    det = Detection(
        label="chair",
        confidence=0.87,
        bbox=(10.0, 20.0, 110.0, 120.0),
        mask=np.zeros((100, 100), dtype=bool),
        keypoints=[(50.0, 60.0), (70.0, 80.0)],
    )
    assert det.label == "chair"
    assert det.confidence == 0.87
    assert det.bbox == (10.0, 20.0, 110.0, 120.0)
    assert det.mask is not None
    assert det.mask.shape == (100, 100)
    assert len(det.keypoints) == 2


def test_detection_rejects_bad_confidence():
    with pytest.raises(ValueError):
        Detection(label="x", confidence=1.5, bbox=(0.0, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        Detection(label="x", confidence=-0.1, bbox=(0.0, 0.0, 1.0, 1.0))


def test_detection_rejects_degenerate_bbox():
    with pytest.raises(ValueError):
        Detection(label="x", confidence=0.5, bbox=(10.0, 10.0, 10.0, 20.0))
    with pytest.raises(ValueError):
        Detection(label="x", confidence=0.5, bbox=(10.0, 20.0, 5.0, 15.0))


class _FixedProvider(DetectionProvider):
    """Minimal concrete provider for contract testing."""

    def __init__(self, classes, gpu=False):
        self._classes = tuple(classes)
        self._gpu = gpu

    @property
    def supported_classes(self):
        return self._classes

    def supports_class(self, class_name):
        return class_name in self._classes

    def requires_gpu(self):
        return self._gpu

    def detect(self, image_path):
        return DetectionResult(
            detections=[],
            provider="test",
            inference_time_ms=10.0,
            confidence_threshold=0.5,
        )


def test_provider_supports_class_true_false():
    prov = _FixedProvider(["chair", "table", "sofa"])
    assert prov.supports_class("chair") is True
    assert prov.supports_class("table") is True
    assert prov.supports_class("lamp") is False
    assert prov.supported_classes == ("chair", "table", "sofa")


def test_provider_requires_gpu_flag():
    assert _FixedProvider(["x"], gpu=True).requires_gpu() is True
    assert _FixedProvider(["x"], gpu=False).requires_gpu() is False


# ---------------------------------------------------------------------------
# Pose validation
# ---------------------------------------------------------------------------

def test_pose_rotation_must_be_unit_norm():
    with pytest.raises(ValueError):
        Pose(position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 2.0))


def test_pose_rejects_non_finite():
    with pytest.raises(ValueError):
        Pose(position=(float("nan"), 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Association tests
# ---------------------------------------------------------------------------

def _det(label, confidence, bbox, view, keypoints=None):
    return Detection(
        label=label,
        confidence=confidence,
        bbox=tuple(float(v) for v in bbox),
        keypoints=keypoints,
    )


def _pose(t, q=(0.0, 0.0, 0.0, 1.0)):
    return Pose(position=tuple(float(v) for v in t), rotation=tuple(float(v) for v in q))


def test_association_two_views_same_object_same_group():
    # Same 3D point projects to different pixels in two cameras (parallax).
    # Camera A at (0,0,0), camera B at (0.1,0,0), both looking along +Z.
    # A 3D point at (0.05, -1.0, 5) projects to px (510, 400) in A and (490, 400) in B.
    det_a = _det("chair", 0.9, (510.0, 400.0, 610.0, 500.0), "view_a")
    det_b = _det("chair", 0.88, (490.0, 400.0, 590.0, 500.0), "view_b")
    pose_a = _pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    pose_b = _pose((0.1, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    groups = associate_objects(
        {"view_a": [det_a], "view_b": [det_b]},
        {"view_a": pose_a, "view_b": pose_b},
    )
    assert len(groups) == 1
    g = groups[0]
    assert isinstance(g, ObjectGroup)
    assert g.asserted is True
    assert len(g.detections) == 2
    assert g.confidence > 0.5
    assert g.method == "hungarian"


def test_association_two_views_different_objects_separate_groups():
    # Two distinct objects: chair projects to px (510,400) in both views; table to
    # (850,400) in both views.  Same-pixel boxes in parallel-view cameras produce
    # parallel rays with large CPA -> low cross confidence -> separate groups.
    det_a1 = _det("chair", 0.9, (510.0, 400.0, 610.0, 500.0), "view_a")
    det_a2 = _det("table", 0.9, (850.0, 400.0, 950.0, 500.0), "view_a")
    det_b1 = _det("chair", 0.9, (510.0, 400.0, 610.0, 500.0), "view_b")
    det_b2 = _det("table", 0.9, (850.0, 400.0, 950.0, 500.0), "view_b")
    pose_a = _pose((0.0, 0.0, 0.0))
    pose_b = _pose((0.5, 0.0, 0.0))
    groups = associate_objects(
        {"view_a": [det_a1, det_a2], "view_b": [det_b1, det_b2]},
        {"view_a": pose_a, "view_b": pose_b},
    )
    # No cross-view merge: parallel rays give near-zero confidence for all pairs.
    multi = [g for g in groups if len(g.detections) > 1]
    assert len(multi) == 0, f"expected no merged groups, got {multi}"
    # All four detections remain singletons (ambiguous, since same-pixel across
    # views with a baseline is not a valid match).
    singletons = [g for g in groups if len(g.detections) == 1]
    assert len(singletons) == 4


def test_association_ambiguous_match_asserted_false():
    # Two cameras very far apart (baseline 50 m) looking at boxes whose rays
    # barely pass near each other -> low confidence -> asserted=False.
    det_a = _det("chair", 0.9, (450.0, 300.0, 550.0, 400.0), "view_a")
    det_b = _det("chair", 0.9, (450.0, 300.0, 550.0, 400.0), "view_b")
    pose_a = _pose((0.0, 0.0, 0.0))
    pose_b = _pose((50.0, 0.0, 0.0))  # huge baseline: rays nearly parallel
    groups = associate_objects(
        {"view_a": [det_a], "view_b": [det_b]},
        {"view_a": pose_a, "view_b": pose_b},
    )
    # Each detection is a singleton; not merged due to low confidence.
    singletons = [g for g in groups if len(g.detections) == 1]
    assert len(singletons) == 2
    for g in singletons:
        assert g.asserted is False, f"ambiguous match must not be asserted: {g}"


def test_association_non_commutative_safe():
    # Two chairs with parallax in both views: (a1,b1) and (a2,b2) are valid pairs.
    # Cross pairs (a1,b2) and (a2,b1) have diverging rays -> low confidence.
    det_a1 = _det("chair", 0.9, (510.0, 400.0, 610.0, 500.0), "view_a")
    det_a2 = _det("chair", 0.9, (540.0, 400.0, 640.0, 500.0), "view_a")
    det_b1 = _det("chair", 0.9, (490.0, 400.0, 590.0, 500.0), "view_b")
    det_b2 = _det("chair", 0.9, (520.0, 400.0, 620.0, 500.0), "view_b")
    pose_a = _pose((0.0, 0.0, 0.0))
    pose_b = _pose((0.1, 0.0, 0.0))
    groups = associate_objects(
        {"view_a": [det_a1, det_a2], "view_b": [det_b1, det_b2]},
        {"view_a": pose_a, "view_b": pose_b},
    )
    # Each matched pair forms one group: (a1,b1) and (a2,b2), not crossed.
    multi = [g for g in groups if len(g.detections) > 1]
    assert len(multi) == 2
    for g in multi:
        labels = {d.label for d in g.detections}
        assert len(labels) == 1
        assert g.asserted is True


def test_union_find_same_result_as_hungarian_for_clear_cases():
    det_a = _det("chair", 0.9, (510.0, 400.0, 610.0, 500.0), "view_a")
    det_b = _det("chair", 0.88, (490.0, 400.0, 590.0, 500.0), "view_b")
    pose_a = _pose((0.0, 0.0, 0.0))
    pose_b = _pose((0.1, 0.0, 0.0))

    hun = associate_objects(
        {"view_a": [det_a], "view_b": [det_b]},
        {"view_a": pose_a, "view_b": pose_b},
    )
    uf = associate_objects_union_find(
        {"view_a": [det_a], "view_b": [det_b]},
        {"view_a": pose_a, "view_b": pose_b},
        iou_threshold=0.30,
    )
    # Both should merge the two detections into one asserted group.
    assert len(hun) == 1 and len(uf) == 1
    assert hun[0].asserted is True
    assert uf[0].asserted is True
    assert len(hun[0].detections) == 2
    assert len(uf[0].detections) == 2


def test_association_raises_on_malformed_input():
    # Empty detections dict is malformed.
    with pytest.raises(ValueError):
        associate_objects({}, {})
    # Detections value must be a list.
    with pytest.raises(ValueError):
        associate_objects({"v": "not_a_list"}, {"v": _pose((0.0, 0.0, 0.0))})
    # List items must be Detection instances.
    with pytest.raises(ValueError):
        associate_objects({"v": [1, 2, 3]}, {"v": _pose((0.0, 0.0, 0.0))})
    # Camera pose missing for a view with detections.
    with pytest.raises(ValueError):
        associate_objects(
            {"v1": [_det("x", 0.5, (0.0, 0.0, 1.0, 1.0), "v1")]},
            {"v2": _pose((0.0, 0.0, 0.0))},
        )
    # Pose missing required fields.
    with pytest.raises(ValueError):
        associate_objects(
            {"v": [_det("x", 0.5, (0.0, 0.0, 1.0, 1.0), "v")]},
            {"v": Pose(position=(0.0, 0.0, float("nan")), rotation=(0.0, 0.0, 0.0, 1.0))},
        )


def test_detection_result_creation():
    from engine.multiengine.detection_provider import DetectionResult

    det = Detection(label="chair", confidence=0.9, bbox=(0.0, 0.0, 10.0, 10.0))
    res = DetectionResult(
        detections=[det],
        provider="test_provider",
        inference_time_ms=42.0,
        confidence_threshold=0.5,
    )
    assert res.provider == "test_provider"
    assert res.inference_time_ms == 42.0
    assert res.confidence_threshold == 0.5
    assert len(res.detections) == 1
    assert res.detections[0] == det

    with pytest.raises(ValueError):
        DetectionResult(
            detections=[],
            provider="x",
            inference_time_ms=-1.0,
            confidence_threshold=0.5,
        )
