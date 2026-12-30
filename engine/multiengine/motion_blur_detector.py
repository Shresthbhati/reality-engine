"""Motion blur detection for reconstruction input images.

Motion blur causes loss of high-frequency detail, reducing the effectiveness of
feature matching and depth estimation. This module detects motion-blurred images
by analyzing edge sharpness using Laplacian and Sobel gradients.

Motion blur detection is CPU-only: OpenCV (cv2) + NumPy. No GPU, no model weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

__all__ = [
    "MotionBlurResult",
    "detect_motion_blur",
]


@dataclass(frozen=True)
class MotionBlurResult:
    """Result of motion blur detection for a single image."""

    image_path: str
    is_blurry: bool
    blur_score: float          # Laplacian variance (higher = sharper)
    sobel_mean: float          # Mean Sobel gradient magnitude
    lap_mean: float            # Mean Laplacian magnitude
    edge_density: float        # Fraction of edge pixels (edges / total pixels)
    confidence: float          # Confidence in the blur assessment (0-1)
    reasons: list[str] = field(default_factory=list)


def _load_grayscale(path: str | Path) -> np.ndarray | None:
    """Load an image as grayscale. Returns None on failure."""
    try:
        img = Image.open(path)
        img.load()
        return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    except Exception:
        return None


def detect_motion_blur(image_path: str | Path,
                       blur_threshold: float = 100.0,
                       edge_threshold: float = 0.05,
                       sobel_threshold: float = 30.0) -> MotionBlurResult:
    """Detect motion blur in a single image.

    Uses Laplacian variance and Sobel gradient magnitude to detect motion blur.
    Motion-blurred images have reduced high-frequency content, resulting in
    lower Laplacian variance and lower Sobel gradient magnitudes.

    Args:
        image_path: Path to the image file.
        blur_threshold: Laplacian variance threshold; below this = blurry.
        edge_threshold: Minimum edge density required for reliable blur detection.
        sobel_threshold: Sobel gradient magnitude threshold; below this = blurry.

    Returns:
        MotionBlurResult with blur detection outcome and confidence.

    Raises:
        ValueError: If the image cannot be loaded.
    """
    gray = _load_grayscale(image_path)
    if gray is None:
        raise ValueError(f"Cannot load image: {image_path}")

    # Laplacian variance - primary blur metric
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())

    # Sobel gradient magnitude - secondary blur metric
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mean = float(sobel_mag.mean())

    # Edge density - fraction of pixels with significant gradient
    edge_mask = sobel_mag > sobel_threshold
    edge_density = float(edge_mask.mean())

    # Determine if blurry
    is_blurry = lap_var < blur_threshold or sobel_mean < sobel_threshold

    # Confidence: higher when both metrics agree and edge density is sufficient
    confidence = 0.5
    if lap_var < blur_threshold * 0.5:
        confidence = 0.9  # Very low Laplacian variance = very blurry
    elif lap_var < blur_threshold:
        confidence = 0.7  # Moderately low
    elif lap_var > blur_threshold * 2 and sobel_mean > sobel_threshold * 2:
        confidence = 0.8  # High values on both = sharp
    elif edge_density < edge_threshold:
        confidence = 0.3  # Too few edges to make a reliable judgment
    else:
        confidence = 0.6  # Moderate confidence

    reasons: list[str] = []
    if lap_var < blur_threshold:
        reasons.append(f"low Laplacian variance ({lap_var:.1f} < {blur_threshold:.1f})")
    if sobel_mean < sobel_threshold:
        reasons.append(f"low Sobel gradient magnitude ({sobel_mean:.1f} < {sobel_threshold:.1f})")
    if edge_density < edge_threshold:
        reasons.append(f"low edge density ({edge_density:.2%} < {edge_threshold:.2%})")
    if not reasons:
        reasons.append("sharp image")

    return MotionBlurResult(
        image_path=str(image_path),
        is_blurry=is_blurry,
        blur_score=lap_var,
        sobel_mean=sobel_mean,
        lap_mean=float(lap.mean()),
        edge_density=edge_density,
        confidence=confidence,
        reasons=reasons,
    )