"""CPU-only synthetic detection/segmentation benchmark harness.

Renders a known scene (walls, doors, windows, boxes) with known bounding boxes
and instance masks, then measures a detector/segmenter against synthetic ground
truth: precision/recall/F1, mask IoU, boundary quality, per-class metrics.

No neural model is loaded and no weights are downloaded. A stub/mock provider
returns configured outputs so the harness itself -- not any model -- is under
test.

Results are JSON-serialisable. Confidence is None when unmeasured. An
unavailable provider is refused (no silent fallback).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final

import numpy as np

from perception.detection.interface import ImageDetection
from perception.detection.open_vocab import box_iou

IOU_THRESHOLD_DEFAULT: Final[float] = 0.5
BOUNDARY_WIDTH: Final[int] = 1


class ProviderUnavailable(RuntimeError):
    """Raised when a provider cannot run (refused; never silently falls back)."""


@dataclass(frozen=True)
class SyntheticObject:
    """One ground-truth object in the synthetic scene."""

    instance_id: str
    label: str
    box_xyxy: tuple[float, float, float, float]  # pixels (x_min, y_min, x_max, y_max)
    mask: np.ndarray  # (H, W) bool


@dataclass(frozen=True)
class SyntheticScene:
    scene_id: str
    size: tuple[int, int]  # (height, width) pixels
    objects: tuple[SyntheticObject, ...]


def render_synthetic_scene(
    scene_id: str = "synthetic_room", size: tuple[int, int] = (480, 640)
) -> tuple[np.ndarray, SyntheticScene]:
    """Render a known scene (boxes, doors, windows) with known masks/bboxes.

    Returns the rendered image and the exact ground truth. The image is a
    deterministic synthetic rendering (colored rectangles on a wall); every
    ground-truth box and mask is known exactly.
    """
    h, w = size
    image = np.full((h, w, 3), 110, dtype=np.uint8)  # wall color
    specs = [
        ("door", (100.0, 100.0, 180.0, 400.0), (60, 60, 200)),
        ("window", (300.0, 50.0, 420.0, 180.0), (200, 180, 60)),
        ("box", (200.0, 250.0, 340.0, 380.0), (100, 180, 100)),
    ]
    objects: list[SyntheticObject] = []
    for i, (label, box, color) in enumerate(specs):
        x0, y0, x1, y1 = box
        mask = np.zeros((h, w), dtype=bool)
        mask[int(y0) : int(y1), int(x0) : int(x1)] = True
        image[mask] = color
        objects.append(
            SyntheticObject(
                instance_id=f"obj-{i}",
                label=label,
                box_xyxy=box,
                mask=mask,
            )
        )
    return image, SyntheticScene(scene_id=scene_id, size=size, objects=tuple(objects))


class MockDetectionProvider:
    """Stub detector returning configured detections; no neural model."""

    name = "mock"

    def __init__(self, detections: list[ImageDetection] | None = None, fail: bool = False) -> None:
        self._detections = list(detections or [])
        self.fail = fail

    def available(self) -> tuple[bool, str]:
        if self.fail:
            return False, "mock provider refused"
        return True, "scripted"

    def detect(self, image_rgb: np.ndarray, queries: list[str]) -> list[ImageDetection]:
        if self.fail:
            raise ProviderUnavailable("mock provider refused")
        return list(self._detections)


class MockSegmentationProvider:
    """Stub segmenter returning configured masks; no neural model."""

    name = "mock"

    def __init__(
        self,
        regions: list[tuple[np.ndarray, str, float]] | None = None,
        fail: bool = False,
    ) -> None:
        self._regions = list(regions or [])
        self.fail = fail

    def available(self) -> tuple[bool, str]:
        if self.fail:
            return False, "mock provider refused"
        return True, "scripted"

    def segment(
        self, image_rgb: np.ndarray, boxes: list[tuple[float, float, float, float]]
    ) -> list[tuple[np.ndarray, str, float]]:
        if self.fail:
            raise ProviderUnavailable("mock provider refused")
        return list(self._regions)


def _gt_mask(scene: SyntheticScene, instance_id: str) -> np.ndarray:
    for obj in scene.objects:
        if obj.instance_id == instance_id:
            return obj.mask
    raise KeyError(f"no ground-truth object {instance_id!r}")


def _perfect_detector(scene: SyntheticScene) -> MockDetectionProvider:
    detections = [
        ImageDetection(
            label=obj.label,
            score=1.0,
            box_xyxy=obj.box_xyxy,
            source="mock-perfect",
        )
        for obj in scene.objects
    ]
    return MockDetectionProvider(detections=detections)


def _perfect_segmenter(scene: SyntheticScene) -> MockSegmentationProvider:
    regions = [(obj.mask, obj.label, 1.0) for obj in scene.objects]
    return MockSegmentationProvider(regions=regions)


def _best_pred_box_per_gt(
    preds: list[dict], gts: list[dict], iou_threshold: float
) -> dict[str, tuple[float, float, float, float] | None]:
    """For each GT object, the best same-label predicted box with IoU >= threshold."""
    result: dict[str, tuple[float, float, float, float] | None] = {}
    for g in gts:
        best_box: tuple[float, float, float, float] | None = None
        best_iou = 0.0
        for p in preds:
            if p["label"] != g["label"]:
                continue
            iou = box_iou(p["box_xyxy"], g["box_xyxy"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_box = p["box_xyxy"]
        result[g["instance_id"]] = best_box
    return result


def detection_metrics(
    preds: list[dict],
    gts: list[dict],
    iou_threshold: float = IOU_THRESHOLD_DEFAULT,
) -> dict:
    """Per-class and aggregate precision/recall/F1 for box detections.

    preds: list of {"label", "box_xyxy", "score"}
    gts: list of {"label", "box_xyxy"}
    """
    classes = sorted({p["label"] for p in preds} | {g["label"] for g in gts})
    per_class: dict[str, dict] = {}
    tp_total = fp_total = fn_total = 0
    for cls in classes:
        cls_preds = sorted(
            [p for p in preds if p["label"] == cls], key=lambda p: p["score"], reverse=True
        )
        cls_gts = [g for g in gts if g["label"] == cls]
        matched_gt: set[int] = set()
        tp = fp = 0
        for p in cls_preds:
            best_iou, best_idx = 0.0, -1
            for idx, g in enumerate(cls_gts):
                if idx in matched_gt:
                    continue
                iou = box_iou(p["box_xyxy"], g["box_xyxy"])
                if iou > best_iou:
                    best_iou, best_idx = iou, idx
            if best_iou >= iou_threshold and best_idx != -1:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1
        fn = len(cls_gts) - len(matched_gt)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "support": len(cls_gts),
        }
        tp_total += tp
        fp_total += fp
        fn_total += fn
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp_total,
        "false_positives": fp_total,
        "false_negatives": fn_total,
        "per_class": per_class,
        "iou_threshold": iou_threshold,
    }


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def _erode(mask: np.ndarray, width: int) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if width <= 0:
        return m
    padded = np.pad(m, width, mode="constant", constant_values=False)
    eroded = np.ones_like(m, dtype=bool)
    for di in range(-width, width + 1):
        for dj in range(-width, width + 1):
            eroded &= padded[
                width + di : width + di + m.shape[0], width + dj : width + dj + m.shape[1]
            ]
    return eroded


def _boundary(mask: np.ndarray, width: int = BOUNDARY_WIDTH) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    return np.logical_xor(m, _erode(m, width))


def boundary_iou(mask_a: np.ndarray, mask_b: np.ndarray, width: int = BOUNDARY_WIDTH) -> float:
    ba = _boundary(mask_a, width)
    bb = _boundary(mask_b, width)
    inter = int(np.logical_and(ba, bb).sum())
    union = int(np.logical_or(ba, bb).sum())
    return inter / union if union else 0.0


def segmentation_metrics(pairs: list[dict], iou_threshold: float = IOU_THRESHOLD_DEFAULT) -> dict:
    """pairs: list of {"label", "pred_mask", "gt_mask"} matched pred/gt masks."""
    per_class_vals: dict[str, list[tuple[float, float]]] = {}
    ious: list[float] = []
    boundaries: list[float] = []
    for pair in pairs:
        cls = pair["label"]
        iou = mask_iou(pair["pred_mask"], pair["gt_mask"])
        bq = boundary_iou(pair["pred_mask"], pair["gt_mask"])
        ious.append(iou)
        boundaries.append(bq)
        per_class_vals.setdefault(cls, []).append((iou, bq))
    per_class: dict[str, dict] = {}
    for cls, vals in per_class_vals.items():
        per_class[cls] = {
            "mean_iou": float(np.mean([v[0] for v in vals])),
            "mean_boundary_quality": float(np.mean([v[1] for v in vals])),
            "count": len(vals),
        }
    return {
        "mean_iou": float(np.mean(ious)) if ious else None,
        "mean_boundary_quality": float(np.mean(boundaries)) if boundaries else None,
        "per_class_iou": {cls: v["mean_iou"] for cls, v in per_class.items()},
        "per_class_boundary_quality": {
            cls: v["mean_boundary_quality"] for cls, v in per_class.items()
        },
        "num_pairs": len(pairs),
    }


@dataclass
class BenchmarkResult:
    scene_id: str
    provider_id: str
    provider_name: str
    image_size: tuple[int, int]
    iou_threshold: float
    detection: dict
    segmentation: dict
    confidence: float | None = None  # None = unmeasured (contract)
    num_gt_objects: int = 0
    num_predictions: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = self.confidence
        return d


def run_benchmark(
    scene: SyntheticScene,
    detector: MockDetectionProvider | None = None,
    segmenter: MockSegmentationProvider | None = None,
    iou_threshold: float = IOU_THRESHOLD_DEFAULT,
) -> BenchmarkResult:
    """Run detection + segmentation benchmark on a synthetic scene.

    detector: MockDetectionProvider (None -> perfect detector returning GT boxes).
    segmenter: MockSegmentationProvider (None -> perfect segmenter returning GT masks).

    Refuses (ProviderUnavailable) when a provider is unavailable; never silently
    falls back. No neural model is loaded.
    """
    h, w = scene.size
    image = np.full((h, w, 3), 110, dtype=np.uint8)
    gts = [
        {"instance_id": o.instance_id, "label": o.label, "box_xyxy": o.box_xyxy}
        for o in scene.objects
    ]

    if detector is None:
        detector = _perfect_detector(scene)
    ok, reason = detector.available()
    if not ok:
        raise ProviderUnavailable(f"detector {detector.name!r} unavailable: {reason}")
    preds = detector.detect(image, [o.label for o in scene.objects])
    pred_dicts = [
        {"label": p.label, "box_xyxy": tuple(p.box_xyxy), "score": float(p.score)} for p in preds
    ]
    detection = detection_metrics(
        pred_dicts,
        [{"label": g["label"], "box_xyxy": g["box_xyxy"]} for g in gts],
        iou_threshold,
    )

    if segmenter is None:
        segmenter = _perfect_segmenter(scene)
    ok, reason = segmenter.available()
    if not ok:
        raise ProviderUnavailable(f"segmenter {segmenter.name!r} unavailable: {reason}")

    gt_to_pred_box = _best_pred_box_per_gt(pred_dicts, gts, iou_threshold)
    pairs: list[dict] = []
    for g in gts:
        prompt_box = gt_to_pred_box.get(g["instance_id"])
        if prompt_box is None:
            continue
        regions = segmenter.segment(image, [prompt_box])
        gt_mask = _gt_mask(scene, g["instance_id"])
        best_region = None
        best_iou = -1.0
        for mask, label, score in regions:
            if label != g["label"]:
                continue
            iou = mask_iou(mask, gt_mask)
            if iou > best_iou:
                best_iou = iou
                best_region = (mask, label, score)
        if best_region is None:
            continue
        pairs.append({"label": g["label"], "pred_mask": best_region[0], "gt_mask": gt_mask})

    segmentation = segmentation_metrics(pairs, iou_threshold)

    provider_id = getattr(detector, "name", "unknown") or getattr(segmenter, "name", "unknown")

    return BenchmarkResult(
        scene_id=scene.scene_id,
        provider_id=provider_id,
        provider_name="synthetic",
        image_size=scene.size,
        iou_threshold=iou_threshold,
        detection=detection,
        segmentation=segmentation,
        confidence=None,
        num_gt_objects=len(gts),
        num_predictions=len(preds),
    )
