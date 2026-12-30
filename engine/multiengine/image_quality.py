"""Reconstruction-input image quality assessment.

This module evaluates whether a set of images is suitable for photogrammetric
reconstruction BEFORE expensive processing begins.  It is intentionally
conservative: optional metadata (EXIF, focal length, GPS) is *never* a
requirement, and missing measurements are reported as ``unavailable`` rather
than fabricated.

All functions are pure-Python (PIL + NumPy + OpenCV) and have no GPU
dependency.  They operate on individual images or lists of images; callers
aggregate the per-image results into a dataset-level report.

Quality signals
---------------
- **Format validity**: file decodes as an image and is a supported format.
- **Resolution**: width x height; minimum threshold for reliable feature
  detection (default 640 px on the short side).
- **Blur**: Laplacian variance of the grayscale image.  Values below a
  configurable threshold indicate a blurry (likely unusable) image.
- **Exposure**: histogram spread.  Images that are mostly black (under-exposed)
  or mostly white (over-exposed) are flagged.
- **Duplicates**: perceptual hash (average-hash) with a Hamming-distance
  threshold.  Near-duplicates waste computation and can bias reconstruction.
- **EXIF**: camera model, focal length, orientation, GPS (all optional).
- **Orientation**: EXIF orientation tag (1-8) mapped to a rotation.

No accuracy claim is made; these are heuristics that flag *likely* problems.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ExifTags

__all__ = [
    "ImageQualityReport",
    "DatasetQualityReport",
    "assess_image",
    "assess_dataset",
    "perceptual_hash",
    "hamming_distance",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "TIFF", "BMP", "WEBP"})
_MIN_SHORT_SIDE = 640  # px
_BLUR_THRESHOLD = 100.0  # Laplacian variance; below = blurry
_OVEREXPOSED_RATIO = 0.95  # fraction of pixels near 255
_UNDEREXPOSED_RATIO = 0.95  # fraction of pixels near 0
_DUPLICATE_HAMMING_THRESHOLD = 8  # bits out of 64
_PHASH_SIZE = 8  # 8x8 = 64-bit hash


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ImageQualityReport:
    """Quality assessment for a single image."""

    path: str
    valid: bool = True
    format: str | None = None
    width: int = 0
    height: int = 0
    short_side_px: int = 0
    resolution_ok: bool = True
    blur_score: float = 0.0  # Laplacian variance (higher = sharper)
    is_blurry: bool = False
    exposure_mean: float = 0.0  # 0-255
    is_overexposed: bool = False
    is_underexposed: bool = False
    phash: int = 0  # 64-bit perceptual hash
    exif: dict[str, Any] = field(default_factory=dict)
    orientation: int = 1  # EXIF orientation tag (1 = normal)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DatasetQualityReport:
    """Aggregate quality assessment for a set of images."""

    n_images: int = 0
    n_valid: int = 0
    n_invalid: int = 0
    n_blurry: int = 0
    n_overexposed: int = 0
    n_underexposed: int = 0
    n_low_resolution: int = 0
    n_duplicates: int = 0
    duplicate_groups: list[list[str]] = field(default_factory=list)
    mean_blur_score: float = 0.0
    resolution_range: tuple[int, int] = (0, 0)  # (min, max) short side
    camera_models: list[str] = field(default_factory=list)
    focal_lengths: list[float] = field(default_factory=list)
    has_exif_focal_length: bool = False
    is_suitable_for_reconstruction: bool = False
    suitability_reasons: list[str] = field(default_factory=list)
    per_image: list[ImageQualityReport] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-image assessment
# ---------------------------------------------------------------------------


def _read_exif(img: Image.Image) -> dict[str, Any]:
    """Extract useful EXIF fields. Returns empty dict on failure."""
    result: dict[str, Any] = {}
    try:
        raw = img._getexif()
    except Exception:
        raw = None
    if not raw:
        return result
    tag_map = {v: k for k, v in ExifTags.TAGS.items()}
    for tag_id, value in raw.items():
        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
        if tag_name == "Model":
            result["camera_model"] = str(value).strip()
        elif tag_name == "FocalLength":
            try:
                result["focal_length_mm"] = float(value)
            except (TypeError, ValueError):
                pass
        elif tag_name == "Orientation":
            try:
                result["orientation"] = int(value)
            except (TypeError, ValueError):
                pass
        elif tag_name == "GPSInfo":
            result["has_gps"] = True
        elif tag_name == "Make":
            result["camera_make"] = str(value).strip()
        elif tag_name == "ExifImageWidth":
            result["exif_width"] = int(value) if isinstance(value, int) else None
        elif tag_name == "ExifImageHeight":
            result["exif_height"] = int(value) if isinstance(value, int) else None
    return result


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute Laplacian variance (blur metric). Higher = sharper."""
    try:
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())
    except Exception:
        return 0.0


def _exposure_stats(gray: np.ndarray) -> tuple[float, bool, bool]:
    """Return (mean, is_overexposed, is_underexposed)."""
    mean = float(gray.mean())
    total = gray.size
    if total == 0:
        return mean, False, False
    near_white = int((gray > 250).sum())
    near_black = int((gray < 5).sum())
    over = (near_white / total) > _OVEREXPOSED_RATIO
    under = (near_black / total) > _UNDEREXPOSED_RATIO
    return mean, over, under


def perceptual_hash(img: Image.Image, size: int = _PHASH_SIZE) -> int:
    """Compute an average-hash (aHash) perceptual hash.

    Returns a 64-bit integer. Two images with Hamming distance <=
    ``_DUPLICATE_HAMMING_THRESHOLD`` are considered near-duplicates.
    """
    try:
        small = img.convert("L").resize((size, size), Image.LANCZOS)
        pixels = np.asarray(small, dtype=np.float64)
        mean = pixels.mean()
        bits = (pixels > mean).flatten()
        h = 0
        for bit in bits:
            h = (h << 1) | int(bool(bit))
        return h
    except Exception:
        return 0


def hamming_distance(a: int, b: int) -> int:
    """Hamming distance between two integer hashes."""
    return bin(a ^ b).count("1")


def assess_image(path: str | Path) -> ImageQualityReport:
    """Assess a single image's suitability for reconstruction."""
    report = ImageQualityReport(path=str(path))
    p = Path(path)

    # --- Format validity ---
    if not p.is_file():
        report.valid = False
        report.errors.append("file not found")
        return report

    try:
        img = Image.open(p)
        img.load()  # force decode
    except Exception as exc:
        report.valid = False
        report.errors.append(f"cannot decode image: {exc}")
        return report

    fmt = img.format or ""
    report.format = fmt
    if fmt not in _SUPPORTED_FORMATS:
        report.warnings.append(f"unusual format: {fmt}")

    report.width, report.height = img.size
    report.short_side_px = min(img.size)

    # --- Resolution ---
    report.resolution_ok = report.short_side_px >= _MIN_SHORT_SIDE
    if not report.resolution_ok:
        report.warnings.append(
            f"low resolution: short side {report.short_side_px}px < {_MIN_SHORT_SIDE}px"
        )

    # --- EXIF ---
    exif = _read_exif(img)
    report.exif = exif
    report.orientation = exif.get("orientation", 1)

    # --- Blur + exposure (via OpenCV) ---
    try:
        # Convert PIL to OpenCV BGR
        cv_img = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        report.blur_score = _laplacian_variance(gray)
        report.is_blurry = report.blur_score < _BLUR_THRESHOLD
        mean, over, under = _exposure_stats(gray)
        report.exposure_mean = mean
        report.is_overexposed = over
        report.is_underexposed = under
    except Exception as exc:
        report.warnings.append(f"opencv analysis failed: {exc}")

    # --- Perceptual hash ---
    report.phash = perceptual_hash(img)

    if report.is_blurry:
        report.warnings.append(f"blurry image (laplacian variance {report.blur_score:.1f} < {_BLUR_THRESHOLD})")
    if report.is_overexposed:
        report.warnings.append("over-exposed image (>95% pixels near white)")
    if report.is_underexposed:
        report.warnings.append("under-exposed image (>95% pixels near black)")

    return report


# ---------------------------------------------------------------------------
# Dataset-level assessment
# ---------------------------------------------------------------------------


def _find_duplicates(reports: list[ImageQualityReport]) -> list[list[str]]:
    """Group near-duplicate images by perceptual hash."""
    groups: list[list[str]] = []
    seen: set[int] = set()
    for i, r in enumerate(reports):
        if i in seen or r.phash == 0:
            continue
        group = [r.path]
        for j in range(i + 1, len(reports)):
            if j in seen:
                continue
            if reports[j].phash == 0:
                continue
            if hamming_distance(r.phash, reports[j].phash) <= _DUPLICATE_HAMMING_THRESHOLD:
                group.append(reports[j].path)
                seen.add(j)
        if len(group) > 1:
            groups.append(group)
            seen.add(i)
    return groups


def assess_dataset(paths: list[str | Path]) -> DatasetQualityReport:
    """Assess a set of images for reconstruction suitability."""
    report = DatasetQualityReport()
    report.n_images = len(paths)

    per_image: list[ImageQualityReport] = []
    for p in paths:
        ir = assess_image(p)
        per_image.append(ir)

    report.per_image = per_image
    report.n_valid = sum(1 for r in per_image if r.valid)
    report.n_invalid = report.n_images - report.n_valid

    valid_reports = [r for r in per_image if r.valid]
    report.n_blurry = sum(1 for r in valid_reports if r.is_blurry)
    report.n_overexposed = sum(1 for r in valid_reports if r.is_overexposed)
    report.n_underexposed = sum(1 for r in valid_reports if r.is_underexposed)
    report.n_low_resolution = sum(1 for r in valid_reports if not r.resolution_ok)

    if valid_reports:
        report.mean_blur_score = float(np.mean([r.blur_score for r in valid_reports]))
        short_sides = [r.short_side_px for r in valid_reports]
        report.resolution_range = (min(short_sides), max(short_sides))

    # Duplicates
    dup_groups = _find_duplicates(valid_reports)
    report.duplicate_groups = dup_groups
    report.n_duplicates = sum(len(g) - 1 for g in dup_groups)

    # Camera models and focal lengths (from EXIF, optional)
    models = set()
    focals: list[float] = []
    for r in valid_reports:
        if "camera_model" in r.exif:
            models.add(r.exif["camera_model"])
        if "focal_length_mm" in r.exif:
            focals.append(r.exif["focal_length_mm"])
    report.camera_models = sorted(models)
    report.focal_lengths = focals
    report.has_exif_focal_length = len(focals) > 0

    # Suitability assessment
    reasons: list[str] = []
    suitable = True

    if report.n_valid < 3:
        suitable = False
        reasons.append(f"too few valid images: {report.n_valid} < 3")

    if report.n_valid > 0 and report.n_blurry / report.n_valid > 0.5:
        suitable = False
        reasons.append(f"too many blurry images: {report.n_blurry}/{report.n_valid}")

    if report.n_valid > 0 and report.n_low_resolution / report.n_valid > 0.5:
        suitable = False
        reasons.append(f"too many low-resolution images: {report.n_low_resolution}/{report.n_valid}")

    if not report.has_exif_focal_length:
        reasons.append("no EXIF focal length found (focal length will be estimated)")

    if report.n_duplicates > 0:
        reasons.append(f"{report.n_duplicates} near-duplicate images detected")

    if suitable and not reasons:
        reasons.append("dataset appears suitable for reconstruction")
    elif suitable:
        # Warnings but not blockers
        pass

    report.is_suitable_for_reconstruction = suitable
    report.suitability_reasons = reasons

    return report


# ---------------------------------------------------------------------------
# Convenience: sha256 of an image file
# ---------------------------------------------------------------------------


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
