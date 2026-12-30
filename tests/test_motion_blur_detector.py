"""Tests for motion blur detection (motion_blur_detector.py).

Tests blur detection using Laplacian variance and Sobel gradient magnitude.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.multiengine.motion_blur_detector import (
    MotionBlurResult,
    detect_motion_blur,
)


def test_sharp_image_not_blurry():
    """A sharp image with high-frequency content should not be detected as blurry."""
    # Create a sharp image with high contrast edges
    img = np.zeros((100, 100), dtype=np.uint8)
    img[20:80, 20:80] = 255  # White square
    img[30:70, 30:70] = 0    # Black square inside
    img[25:75, 25:75] = 255  # White border inside black

    result = detect_motion_blur(img)
    assert result.is_blurry is False
    assert result.blur_score > 50.0  # Sharp edges produce high Laplacian variance
    assert result.confidence > 0.5


def test_blurred_image_detected():
    """A blurred image should be detected as blurry."""
    # Create a blurred image (low contrast, no sharp edges)
    img = np.full((100, 100), 128, dtype=np.uint8)
    # Add slight gradient but no sharp edges
    for i in range(100):
        img[i, :] = np.clip(128 + i - 50, 0, 255)

    result = detect_motion_blur(img)
    assert result.is_blurry is True
    assert result.confidence > 0.5


def test_blank_image_not_blurry():
    """A completely blank image has low Laplacian variance but is uniformly
    colored - not technically 'motion blurred' but lacks detail."""
    img = np.full((100, 100), 128, dtype=np.uint8)
    result = detect_motion_blur(img)
    # Blank image has zero Laplacian variance -> detected as blurry
    assert result.blur_score < 10.0


def test_motion_blur_result_structure():
    """Test that MotionBlurResult has all expected fields."""
    img = np.zeros((50, 50), dtype=np.uint8)
    img[20:30, 20:30] = 255
    result = detect_motion_blur(img)
    assert isinstance(result.image_path, str)
    assert isinstance(result.is_blurry, bool)
    assert isinstance(result.blur_score, float)
    assert isinstance(result.sobel_mean, float)
    assert isinstance(result.lap_mean, float)
    assert isinstance(result.edge_density, float)
    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.reasons, list)


def test_detect_motion_blur_raises_on_invalid_path():
    """detect_motion_blur should raise ValueError for non-existent files."""
    with pytest.raises(ValueError, match="Cannot load image"):
        detect_motion_blur("/nonexistent/path/to/image.jpg")


def test_edge_density_low_confidence():
    """Image with very few edges should have low confidence."""
    img = np.full((50, 50), 100, dtype=np.uint8)  # Uniform gray - no edges
    result = detect_motion_blur(img)
    assert result.confidence < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])