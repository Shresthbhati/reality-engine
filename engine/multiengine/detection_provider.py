"""Object detection provider contract (BUILD_SPEC §3.4 perception stage).

A :class:`DetectionProvider` is the abstraction boundary between the pipeline and any
concrete detector (Mask R-CNN, Grounding DINO, YOLO-World, ...).  Providers:

* declare the classes they support (``supported_classes`` / ``supports_class``),
* return detections with an explicit confidence score,
* never claim detections they did not make (a provider that cannot see ``class_name`` in
  an image returns no detection for it -- it does not fabricate a low-confidence box).

All dataclasses are frozen and JSON-serialisable so detection results can round-trip
through the evidence ledger and WorldIR metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Detection:
    """A single 2D detection produced by a provider on one image.

    ``bbox`` is ``(x1, y1, x2, y2)`` in pixel coordinates of the source image.
    ``mask`` is an optional HxW boolean mask at the source image's resolution.
    ``keypoints`` are optional (x, y) pixel coordinates used for appearance matching
    across views.
    """

    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    mask: Optional[np.ndarray] = None
    keypoints: Optional[List[Tuple[float, float]]] = None

    def __post_init__(self) -> None:  # noqa: D401 -- dataclass frozen, validate here
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(
                f"detection confidence must be in [0, 1], got {self.confidence!r}"
            )
        x1, y1, x2, y2 = self.bbox
        if not (x2 > x1 and y2 > y1):
            raise ValueError(
                f"detection bbox must have x2 > x1 and y2 > y1, got {self.bbox!r}"
            )
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "bbox", (float(x1), float(y1), float(x2), float(y2)))


@dataclass(frozen=True)
class DetectionResult:
    """Outcome of running one provider on one image.

    ``inference_time_ms`` is the wall time the detector spent (model load excluded).
    ``confidence_threshold`` is the score floor the provider applied internally;
    detections below it are not included in ``detections``.
    """

    detections: List[Detection]
    provider: str
    inference_time_ms: float
    confidence_threshold: float

    def __post_init__(self) -> None:  # noqa: D401
        if self.inference_time_ms < 0:
            raise ValueError(
                f"inference_time_ms must be >= 0, got {self.inference_time_ms!r}"
            )
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0, 1], got "
                f"{self.confidence_threshold!r}"
            )
        object.__setattr__(
            self,
            "detections",
            list(self.detections),
        )


class DetectionProvider(ABC):
    """Abstract contract for object detection providers.

    Subclasses implement ``detect`` and declare which classes they can see.  A provider
    must return ``requires_gpu() == True`` only when it genuinely needs a GPU; the
    pipeline routes CPU-only providers to CPU workers and refuses to run GPU providers
    when the GPU lock is held.
    """

    @property
    @abstractmethod
    def supported_classes(self) -> Tuple[str, ...]:
        """Class names this provider can detect."""

    @abstractmethod
    def supports_class(self, class_name: str) -> bool:
        """Return True when this provider can detect ``class_name``."""

    @abstractmethod
    def requires_gpu(self) -> bool:
        """Return True when this provider needs a GPU; False for CPU-only."""

    @abstractmethod
    def detect(self, image_path: str) -> DetectionResult:
        """Run detection on ``image_path`` and return a :class:`DetectionResult`."""
