"""B1-S4: synthetic detection/segmentation benchmark harness tests.

Tests the harness on synthetic fixtures, not any neural model. No weights are
downloaded and no GPU inference runs.
"""

import json

import numpy as np
import pytest

from perception.detection.synthetic_benchmark_harness import (
    MockDetectionProvider,
    MockSegmentationProvider,
    ProviderUnavailable,
    boundary_iou,
    mask_iou,
    render_synthetic_scene,
    run_benchmark,
)


def _make_image_detection(label, box, score=1.0):
    from perception.detection.interface import ImageDetection

    return ImageDetection(label=label, score=score, box_xyxy=box, source="mock")


def test_render_returns_image_and_known_ground_truth():
    image, scene = render_synthetic_scene()
    assert image.shape == (480, 640, 3)
    assert scene.scene_id == "synthetic_room"
    assert len(scene.objects) == 3
    labels = {o.label for o in scene.objects}
    assert labels == {"door", "window", "box"}
    for obj in scene.objects:
        x0, y0, x1, y1 = obj.box_xyxy
        assert x1 > x0 and y1 > y0
        assert obj.mask.shape == (480, 640)
        assert bool(obj.mask[int((y0 + y1) / 2), int((x0 + x1) / 2)])


def test_perfect_detector_gives_precision_recall_f1_one():
    image, scene = render_synthetic_scene()
    detector = MockDetectionProvider(
        detections=[_make_image_detection(o.label, o.box_xyxy, 1.0) for o in scene.objects]
    )
    segmenter = MockSegmentationProvider(regions=[(o.mask, o.label, 1.0) for o in scene.objects])
    result = run_benchmark(scene, detector=detector, segmenter=segmenter)
    det = result.detection
    assert det["precision"] == 1.0
    assert det["recall"] == 1.0
    assert det["f1"] == 1.0
    assert det["true_positives"] == 3
    assert det["false_positives"] == 0
    assert det["false_negatives"] == 0
    seg = result.segmentation
    assert seg["mean_iou"] == 1.0
    assert seg["mean_boundary_quality"] == 1.0
    assert seg["num_pairs"] == 3


def test_imperfect_detector_records_tp_fp_fn():
    image, scene = render_synthetic_scene()
    door = scene.objects[0]
    # one correct door, one false positive (no GT), one missed GT (window)
    detections = [
        _make_image_detection("door", door.box_xyxy, 0.9),
        _make_image_detection("sofa", (500.0, 500.0, 560.0, 560.0), 0.8),
    ]
    detector = MockDetectionProvider(detections=detections)
    segmenter = MockSegmentationProvider(regions=[])
    result = run_benchmark(scene, detector=detector, segmenter=segmenter)
    det = result.detection
    assert det["true_positives"] == 1
    assert det["false_positives"] == 1
    assert det["false_negatives"] == 2  # window + box missed
    assert det["precision"] == 1 / 2
    assert det["recall"] == 1 / 3
    assert 0.0 < det["f1"] < 1.0


def test_per_class_metrics_are_reported():
    image, scene = render_synthetic_scene()
    detector = MockDetectionProvider(
        detections=[_make_image_detection("door", scene.objects[0].box_xyxy, 1.0)]
    )
    segmenter = MockSegmentationProvider(regions=[])
    result = run_benchmark(scene, detector=detector, segmenter=segmenter)
    pc = result.detection["per_class"]
    assert "door" in pc
    assert "window" in pc
    assert "box" in pc
    assert pc["door"]["true_positives"] == 1
    assert pc["window"]["false_negatives"] == 1
    assert pc["box"]["false_negatives"] == 1


def test_mask_iou_known_values():
    a = np.zeros((10, 10), dtype=bool)
    a[2:5, 2:5] = True
    b = np.zeros((10, 10), dtype=bool)
    b[3:6, 3:6] = True
    iou = mask_iou(a, b)
    # intersection = 4 (cells 3,4 x 3,4); union = 9+9-4 = 14
    assert abs(iou - 4 / 14) < 1e-9
    assert mask_iou(a, a) == 1.0
    c = np.zeros((10, 10), dtype=bool)
    assert mask_iou(a, c) == 0.0


def test_boundary_quality_known_values():
    a = np.zeros((10, 10), dtype=bool)
    a[2:5, 2:5] = True
    b = np.zeros((10, 10), dtype=bool)
    b[2:5, 2:5] = True
    assert boundary_iou(a, b) == 1.0
    c = np.zeros((10, 10), dtype=bool)
    assert boundary_iou(a, c) == 0.0


def test_imperfect_segmenter_gives_iou_below_one():
    image, scene = render_synthetic_scene()
    detector = MockDetectionProvider(
        detections=[_make_image_detection(o.label, o.box_xyxy, 1.0) for o in scene.objects]
    )
    # segmenter returns an eroded (smaller) mask for the door -> IoU < 1
    door = scene.objects[0]
    eroded = door.mask.copy()
    eroded[1:-1, 1:-1] = False
    regions = [(eroded, "door", 0.9)]
    segmenter = MockSegmentationProvider(regions=regions)
    result = run_benchmark(scene, detector=detector, segmenter=segmenter)
    seg = result.segmentation
    assert 0.0 <= seg["mean_iou"] < 1.0
    assert seg["num_pairs"] == 1


def test_result_is_json_serialisable():
    image, scene = render_synthetic_scene()
    detector = MockDetectionProvider(
        detections=[_make_image_detection(o.label, o.box_xyxy, 1.0) for o in scene.objects]
    )
    segmenter = MockSegmentationProvider(regions=[])
    result = run_benchmark(scene, detector=detector, segmenter=segmenter)
    payload = result.to_dict()
    assert payload["confidence"] is None  # unmeasured
    json.dumps(payload)


def test_unavailable_detector_is_refused_no_silent_fallback():
    image, scene = render_synthetic_scene()
    detector = MockDetectionProvider(fail=True)
    segmenter = MockSegmentationProvider(regions=[])
    with pytest.raises(ProviderUnavailable):
        run_benchmark(scene, detector=detector, segmenter=segmenter)


def test_unavailable_segmenter_is_refused():
    image, scene = render_synthetic_scene()
    detector = MockDetectionProvider(
        detections=[_make_image_detection(o.label, o.box_xyxy, 1.0) for o in scene.objects]
    )
    segmenter = MockSegmentationProvider(fail=True)
    with pytest.raises(ProviderUnavailable):
        run_benchmark(scene, detector=detector, segmenter=segmenter)


def test_default_perfect_providers_when_none_given():
    image, scene = render_synthetic_scene()
    result = run_benchmark(scene)
    assert result.detection["precision"] == 1.0
    assert result.detection["recall"] == 1.0
    assert result.segmentation["mean_iou"] == 1.0
    assert result.num_gt_objects == 3
    assert result.num_predictions == 3
