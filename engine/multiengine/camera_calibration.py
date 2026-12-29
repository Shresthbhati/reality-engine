"""Camera intrinsic calibration validation.

Validates focal length, principal point, and distortion coefficients against
sensible physical bounds. Pure math: no GPU, no COLMAP, no neural inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

_RADIAL_LIMIT = 1.0
_TANGENTIAL_LIMIT = 0.1
_PRINCIPAL_POINT_TOL = 1.0


class CameraCalibrationError(ValueError):
    """Raised when ``validate_camera_intrinsics`` cannot interpret the input."""


@dataclass(frozen=True)
class CalibrationResult:
    valid: bool
    issues: list[str] = field(default_factory=list)
    confidence: float = 1.0


_REQUIRED = ("fx", "fy", "cx", "cy", "width", "height")
_DEFAULTS = {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "k3": 0.0}
_ALL = _REQUIRED + tuple(_DEFAULTS)


def _raw_fields(camera: Any) -> dict[str, float]:
    """Gather intrinsic fields from a CameraIntrinsics, PinholeCamera, dict, or object."""
    raw: dict[str, Any] = {}
    if isinstance(camera, dict):
        raw = dict(camera)
    else:
        intrinsics = getattr(camera, "intrinsics", None)
        if intrinsics is None:
            raw = {name: getattr(camera, name, None) for name in _ALL}
        elif isinstance(intrinsics, dict):
            raw = dict(intrinsics)
        elif hasattr(intrinsics, "to_dict"):
            raw = dict(intrinsics.to_dict())
        else:
            raw = {name: getattr(intrinsics, name, None) for name in _ALL}
    for name, default in _DEFAULTS.items():
        if raw.get(name) is None:
            raw[name] = default
    missing = [name for name in _REQUIRED if raw.get(name) is None]
    if missing:
        raise CameraCalibrationError(f"missing intrinsic field(s): {missing}")
    try:
        return {name: float(raw[name]) for name in _ALL}
    except (TypeError, ValueError) as exc:
        raise CameraCalibrationError(f"non-numeric intrinsic value: {exc}") from exc


def validate_camera_intrinsics(camera: Any) -> CalibrationResult:
    """Validate focal length, principal point, and distortion coefficients.

    Returns :class:`CalibrationResult`. Raises :class:`CameraCalibrationError` only on
    malformed input (missing or unrecognisable camera).
    """
    k = _raw_fields(camera)
    w, h = k["width"], k["height"]
    issues: list[str] = []

    def _fail(condition: bool, message: str) -> None:
        if not condition:
            issues.append(message)

    _fail(math.isfinite(k["fx"]) and k["fx"] > 0.0,
          f"focal length fx must be positive and finite, got {k['fx']}")
    _fail(math.isfinite(k["fy"]) and k["fy"] > 0.0,
          f"focal length fy must be positive and finite, got {k['fy']}")
    _fail(w > 0, f"image width must be positive, got {w}")
    _fail(h > 0, f"image height must be positive, got {h}")
    _fail(-_PRINCIPAL_POINT_TOL <= k["cx"] <= w + _PRINCIPAL_POINT_TOL,
          f"principal point cx={k['cx']} outside image width {w}")
    _fail(-_PRINCIPAL_POINT_TOL <= k["cy"] <= h + _PRINCIPAL_POINT_TOL,
          f"principal point cy={k['cy']} outside image height {h}")
    for name, limit in (("k1", _RADIAL_LIMIT), ("k2", _RADIAL_LIMIT), ("k3", _RADIAL_LIMIT),
                        ("p1", _TANGENTIAL_LIMIT), ("p2", _TANGENTIAL_LIMIT)):
        _fail(math.isfinite(k[name]) and abs(k[name]) <= limit,
              f"distortion coefficient {name}={k[name]} outside reasonable range [{-limit}, {limit}]")

    valid = len(issues) == 0
    confidence = 1.0 if valid else 0.0
    return CalibrationResult(valid=valid, issues=issues, confidence=confidence)
