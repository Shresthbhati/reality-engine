"""Lighting & Environmental Illuminance Engine (Block 36).

Implements 9-coefficient Spherical Harmonics (L <= 2) ambient irradiance estimation,
dominant directional light vector recovery, and de-lighting / albedo recovery from
shaded surface observations and normals.

Based on Ramamoorthi & Hanrahan (2001) "An Efficient Representation for Irradiance Environment Maps":
- 9 real Spherical Harmonics basis functions (order l=0, 1, 2)
- Lambertian cosine convolution kernel factors (A_0 = pi, A_1 = 2pi/3, A_2 = pi/4)
- Tikhonov-regularized least-squares solver across RGB channels
- Decomposition into ambient omnidirectional irradiance, primary directional light, and color temperature
- Texture de-lighting: computes intrinsic diffuse albedo a = c / (E(n) + epsilon)
- Canonical grounding into WorldIR.environment["lighting"]
- Sun direction from a photo's own capture time and location; unknown unless it records both
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from PIL import Image

from engine.core.exif import _rational_to_float
from world_ir.world_v1 import WorldIR

# Spherical Harmonics constants
C0 = 0.28209479177387814  # 0.5 * sqrt(1/pi)
C1 = 0.4886025119029199   # 0.5 * sqrt(3/pi)
C2_0 = 1.0925484305920792  # 0.5 * sqrt(15/pi)
C2_1 = 0.31539156525252005 # 0.25 * sqrt(5/pi)
C2_2 = 0.5462742152960396  # 0.25 * sqrt(15/pi)

# Lambertian diffuse reflection convolution factors A_l
# For irradiance E(n) = sum A_l * c_lm * Y_lm(n)
A0 = math.pi
A1 = (2.0 * math.pi) / 3.0
A2 = math.pi / 4.0


def compute_sh_basis_9(normals: np.ndarray) -> np.ndarray:
    """Computes the 9 real Spherical Harmonics basis functions for order L <= 2.

    Args:
        normals: (N, 3) unit normal vectors [x, y, z].

    Returns:
        (N, 9) basis matrix evaluated at each normal vector.
    """
    n = np.asarray(normals, dtype=np.float64)
    if n.ndim == 1:
        n = n.reshape(1, 3)

    # Normalize vectors
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    u = n / norms

    x = u[:, 0]
    y = u[:, 1]
    z = u[:, 2]

    num_pts = len(u)
    basis = np.zeros((num_pts, 9), dtype=np.float64)

    # l=0, m=0
    basis[:, 0] = C0

    # l=1
    basis[:, 1] = C1 * y  # m = -1
    basis[:, 2] = C1 * z  # m = 0
    basis[:, 3] = C1 * x  # m = +1

    # l=2
    basis[:, 4] = C2_0 * (x * y)          # m = -2
    basis[:, 5] = C2_0 * (y * z)          # m = -1
    basis[:, 6] = C2_1 * (3.0 * z**2 - 1.0)  # m = 0
    basis[:, 7] = C2_0 * (x * z)          # m = +1
    basis[:, 8] = C2_2 * (x**2 - y**2)    # m = +2

    return basis


def evaluate_sh_irradiance(
    sh_coeffs_9x3: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """Evaluates diffuse irradiance E(n) for a set of unit normals given 9x3 RGB SH coefficients.

    Multiplies basis functions with Lambertian convolution factors [A0, A1, A1, A1, A2, A2, A2, A2, A2].

    Args:
        sh_coeffs_9x3: (9, 3) RGB spherical harmonics coefficients.
        normals: (N, 3) unit normal vectors.

    Returns:
        (N, 3) RGB irradiance values (in linear photometric units).
    """
    basis = compute_sh_basis_9(normals)  # (N, 9)

    # Scale basis by Lambertian convolution kernel factors
    kernel = np.array([A0, A1, A1, A1, A2, A2, A2, A2, A2], dtype=np.float64)
    scaled_basis = basis * kernel  # (N, 9)

    irradiance = scaled_basis @ sh_coeffs_9x3  # (N, 3)
    return np.maximum(irradiance, 0.0)


@dataclass
class LightingDiagnostics:
    """Quantitative evaluation of lighting model fit."""

    rmse_rgb: tuple[float, float, float]
    total_rmse: float
    sample_count: int
    condition_number: float
    dominant_direction_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rmse_rgb": [round(float(c), 4) for c in self.rmse_rgb],
            "total_rmse": round(float(self.total_rmse), 4),
            "sample_count": self.sample_count,
            "condition_number": round(float(self.condition_number), 2),
            "dominant_direction_confidence": round(float(self.dominant_direction_confidence), 3),
        }


LIGHTING_SCHEMA_VERSION = "lighting_estimate.v1"
VALID_LIGHTING_BASES = frozenset({"measured", "inferred", "unknown"})


@dataclass
class LightingEstimate:
    """Complete ambient and directional lighting representation for a scene.

    ``basis`` records how the estimate was obtained: ``inferred`` for a
    spherical-harmonics fit under the uniform-diffuse-albedo assumption,
    ``measured`` only for a calibrated light probe/meter, ``unknown`` when no
    basis is established. The SH fit is never a radiometric measurement.
    """

    sh_coefficients: np.ndarray  # (9, 3)
    ambient_irradiance_rgb: tuple[float, float, float]
    dominant_light_direction: tuple[float, float, float]  # Unit vector pointing towards light
    directional_intensity_rgb: tuple[float, float, float]
    diagnostics: LightingDiagnostics
    basis: str = "inferred"

    def evaluate(self, normals: np.ndarray) -> np.ndarray:
        """Evaluates RGB irradiance at given surface normals."""
        return evaluate_sh_irradiance(self.sh_coefficients, normals)

    def delight(
        self,
        normals: np.ndarray,
        observed_linear_rgb: np.ndarray,
        epsilon: float = 0.05,
    ) -> np.ndarray:
        """Recovers intrinsic diffuse albedo by dividing observed color by computed irradiance.

        Args:
            normals: (N, 3) surface normal vectors.
            observed_linear_rgb: (N, 3) linear RGB surface colors.
            epsilon: Non-zero stabilizer to prevent division by zero in deep shadow.

        Returns:
            (N, 3) diffuse albedo in range [0.0, 1.0].
        """
        irradiance = self.evaluate(normals)  # (N, 3)
        ambient_mean = np.mean(self.ambient_irradiance_rgb)
        denom = irradiance + (epsilon * max(1e-3, ambient_mean))
        albedo = observed_linear_rgb / denom

        # Normalize relative to reference scale if needed
        return np.clip(albedo, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        basis = self.basis if self.basis in VALID_LIGHTING_BASES else "unknown"
        return {
            "schema_version": LIGHTING_SCHEMA_VERSION,
            "basis": basis,
            "estimated": basis != "measured",
            "sh_coefficients": self.sh_coefficients.tolist(),
            "ambient_irradiance_rgb": [round(float(c), 4) for c in self.ambient_irradiance_rgb],
            "dominant_light_direction": [round(float(d), 4) for d in self.dominant_light_direction],
            "directional_intensity_rgb": [round(float(i), 4) for i in self.directional_intensity_rgb],
            "diagnostics": self.diagnostics.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LightingEstimate":
        """Round-trip a serialized estimate. Validates shape and provenance first."""
        errors = validate_lighting_dict(data)
        if errors:
            raise ValueError("invalid lighting estimate: " + "; ".join(errors))
        d = data["diagnostics"]
        return cls(
            sh_coefficients=np.asarray(data["sh_coefficients"], dtype=np.float64),
            ambient_irradiance_rgb=tuple(float(c) for c in data["ambient_irradiance_rgb"]),
            dominant_light_direction=tuple(float(v) for v in data["dominant_light_direction"]),
            directional_intensity_rgb=tuple(float(v) for v in data["directional_intensity_rgb"]),
            diagnostics=LightingDiagnostics(
                rmse_rgb=tuple(float(v) for v in d["rmse_rgb"]),
                total_rmse=float(d["total_rmse"]),
                sample_count=int(d["sample_count"]),
                condition_number=float(d["condition_number"]),
                dominant_direction_confidence=float(d["dominant_direction_confidence"]),
            ),
            basis=str(data.get("basis", "unknown")),
        )


def validate_lighting_dict(data: Any) -> list[str]:
    """Return a list of schema violations for a serialized lighting estimate (empty = valid)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["lighting estimate must be a mapping"]
    basis = data.get("basis")
    if basis not in VALID_LIGHTING_BASES:
        errors.append(f"basis must be one of {sorted(VALID_LIGHTING_BASES)}, got {basis!r}")
    sh = data.get("sh_coefficients")
    try:
        arr = np.asarray(sh, dtype=np.float64)
        if arr.shape != (9, 3) or not np.all(np.isfinite(arr)):
            errors.append("sh_coefficients must be a finite 9x3 array")
    except (TypeError, ValueError):
        errors.append("sh_coefficients must be a finite 9x3 array")
    for key, non_negative in (("ambient_irradiance_rgb", True), ("directional_intensity_rgb", False)):
        val = data.get(key)
        if not (isinstance(val, (list, tuple)) and len(val) == 3
                and all(isinstance(c, (int, float)) and math.isfinite(float(c)) for c in val)):
            errors.append(f"{key} must be a finite 3-vector")
        elif non_negative and any(float(c) < 0.0 for c in val):
            errors.append(f"{key} must be non-negative")
    direction = data.get("dominant_light_direction")
    if direction is not None:
        if not (isinstance(direction, (list, tuple)) and len(direction) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in direction)):
            errors.append("dominant_light_direction must be null or a finite 3-vector")
        else:
            norm = math.sqrt(sum(float(v) ** 2 for v in direction))
            if abs(norm - 1.0) > 1e-3:
                errors.append("dominant_light_direction must be a unit vector")
    diag = data.get("diagnostics")
    required_diag = ("rmse_rgb", "total_rmse", "sample_count", "condition_number", "dominant_direction_confidence")
    if not isinstance(diag, dict) or any(k not in diag for k in required_diag):
        errors.append(f"diagnostics must map keys {list(required_diag)}")
    return errors


def fit_spherical_harmonics_lighting(
    normals: np.ndarray,
    observed_linear_rgb: np.ndarray,
    regularization_lambda: float = 1e-3,
) -> LightingEstimate:
    """Solves for 9-coefficient RGB spherical harmonics lighting from surface normals and observed colors.

    Args:
        normals: (N, 3) surface normal vectors.
        observed_linear_rgb: (N, 3) observed linear RGB color values.
        regularization_lambda: Ridge regression parameter to ensure numerical stability.

    Returns:
        LightingEstimate containing fitted SH coefficients, dominant light direction, and diagnostics.
    """
    n = np.asarray(normals, dtype=np.float64)
    c = np.asarray(observed_linear_rgb, dtype=np.float64)

    if len(n) < 9 or len(c) < 9:
        raise ValueError(f"Spherical harmonics fitting requires at least 9 samples; got {len(n)}")

    basis = compute_sh_basis_9(n)  # (N, 9)
    kernel = np.array([A0, A1, A1, A1, A2, A2, A2, A2, A2], dtype=np.float64)
    scaled_basis = basis * kernel  # (N, 9)

    # Ridge regression: (A^T A + lambda * I)^-1 A^T C
    ata = scaled_basis.T @ scaled_basis
    reg = regularization_lambda * np.eye(9)
    reg[0, 0] = 0.0  # Do not regularize ambient DC component

    cond = float(np.linalg.cond(ata + reg))
    sh_coeffs = np.linalg.solve(ata + reg, scaled_basis.T @ c)  # (9, 3)

    # Evaluate fitted irradiance and compute residuals
    fitted_irradiance = evaluate_sh_irradiance(sh_coeffs, n)
    residuals = c - fitted_irradiance
    rmse_per_channel = np.sqrt(np.mean(residuals**2, axis=0))
    total_rmse = float(np.sqrt(np.mean(residuals**2)))

    # Omnidirectional ambient irradiance (order 0)
    # E_ambient = A0 * c_00 * Y_00 = pi * c_00 * C0
    ambient_rgb = tuple(float(max(0.0, A0 * C0 * sh_coeffs[0, k])) for k in range(3))

    # Dominant directional vector from order 1 gradient
    # Basis: Y_1,-1 (y), Y_1,0 (z), Y_1,1 (x)
    # The gradient direction in world space is (c_1,1, c_1,-1, c_1,0)
    dir_x = float(np.mean(sh_coeffs[3, :]))
    dir_y = float(np.mean(sh_coeffs[1, :]))
    dir_z = float(np.mean(sh_coeffs[2, :]))
    dir_vec = np.array([dir_x, dir_y, dir_z], dtype=np.float64)
    dir_norm = float(np.linalg.norm(dir_vec))

    if dir_norm > 1e-6:
        dominant_direction = tuple(float(d) for d in (dir_vec / dir_norm))
        # Confidence scales with ratio of directional gradient to ambient
        amb_mean = max(1e-3, float(np.mean(ambient_rgb)))
        confidence = min(1.0, dir_norm / amb_mean)
    else:
        dominant_direction = (0.0, 0.0, 1.0)
        confidence = 0.0

    # Directional intensity per channel
    dir_intensity = tuple(
        float(np.sqrt(sh_coeffs[3, k] ** 2 + sh_coeffs[1, k] ** 2 + sh_coeffs[2, k] ** 2))
        for k in range(3)
    )

    diag = LightingDiagnostics(
        rmse_rgb=(float(rmse_per_channel[0]), float(rmse_per_channel[1]), float(rmse_per_channel[2])),
        total_rmse=total_rmse,
        sample_count=len(n),
        condition_number=cond,
        dominant_direction_confidence=confidence,
    )

    return LightingEstimate(
        sh_coefficients=sh_coeffs,
        ambient_irradiance_rgb=(ambient_rgb[0], ambient_rgb[1], ambient_rgb[2]),
        dominant_light_direction=(dominant_direction[0], dominant_direction[1], dominant_direction[2]),
        directional_intensity_rgb=dir_intensity,
        diagnostics=diag,
        basis="inferred",  # SH fit under uniform diffuse albedo; not a radiometric measurement
    )


def estimate_and_attach_world_lighting(
    world: WorldIR,
    normals: np.ndarray,
    observed_linear_rgb: np.ndarray,
) -> LightingEstimate:
    """Estimates lighting from observations and attaches the estimate to WorldIR.environment["lighting"]."""
    estimate = fit_spherical_harmonics_lighting(normals, observed_linear_rgb)
    payload = estimate.to_dict()
    errors = validate_lighting_dict(payload)
    if errors:
        raise ValueError("invalid lighting estimate: " + "; ".join(errors))
    world.environment["lighting"] = payload
    return estimate


def sun_direction(when: datetime, latitude_deg: float, longitude_deg: float) -> tuple[float, float, float]:
    """Unit vector towards the sun as (east, north, up).

    Astronomical Almanac low-precision solar coordinates (about 0.01 deg, 1950-2050).
    Geometric position: atmospheric refraction is not applied.
    """
    if when.utcoffset() is None:
        raise ValueError("when must carry a time zone")
    n = (when - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400.0
    g = math.radians(357.528 + 0.9856003 * n)
    ecliptic_lon = math.radians(280.460 + 0.9856474 * n + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    obliquity = math.radians(23.439 - 0.0000004 * n)
    right_ascension = math.atan2(math.cos(obliquity) * math.sin(ecliptic_lon), math.cos(ecliptic_lon))
    dec = math.asin(math.sin(obliquity) * math.sin(ecliptic_lon))
    sidereal_deg = 15.0 * (18.697374558 + 24.06570982441908 * n) + longitude_deg
    hour_angle = math.radians(sidereal_deg) - right_ascension
    lat = math.radians(latitude_deg)
    east = -math.cos(dec) * math.sin(hour_angle)
    north = math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(hour_angle)
    up = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(hour_angle)
    return east, north, up


def _gps_lat_lon(exif: Any) -> tuple[float | None, float | None]:
    """(latitude, longitude) in degrees from the EXIF GPS IFD, or (None, None).

    Hemisphere refs are required: a DMS triple without N/S/E/W is not a position.
    Raise-free: unreadable GPS metadata degrades to no location.
    """
    try:
        gps = exif.get_ifd(0x8825)
        lat_ref, lon_ref = gps.get(1), gps.get(3)
        if lat_ref not in ("N", "S") or lon_ref not in ("E", "W"):
            return None, None

        def _dms(raw: Any) -> float | None:
            if raw is None:
                return None
            parts = [_rational_to_float(c) for c in raw]
            if len(parts) != 3 or None in parts:
                return None
            return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0

        lat, lon = _dms(gps.get(2)), _dms(gps.get(4))
        if lat is None or lon is None:
            return None, None
        return (-lat if lat_ref == "S" else lat), (-lon if lon_ref == "W" else lon)
    except Exception:
        return None, None


def _capture_time_utc(exif: Any) -> tuple[datetime | None, str]:
    """(capture instant, where it came from) or (None, why not). A clock with no zone is not an instant."""
    gps = exif.get_ifd(0x8825)
    date, clock = gps.get(29), gps.get(7)  # GPSDateStamp, GPSTimeStamp: UTC by definition
    if isinstance(date, str) and clock is not None and len(clock) == 3:
        h, m, sec = (_rational_to_float(v) for v in clock)
        if None not in (h, m, sec):
            try:
                day = datetime.strptime(date.strip("\x00 "), "%Y:%m:%d").replace(tzinfo=timezone.utc)
                return day + timedelta(hours=h, minutes=m, seconds=sec), "gps_timestamp"
            except (ValueError, OverflowError):
                pass  # malformed GPS stamp: the camera clock with its offset is still tried
    sub = exif.get_ifd(0x8769)
    taken, offset = sub.get(0x9003), sub.get(0x9011)  # DateTimeOriginal, OffsetTimeOriginal
    if not isinstance(taken, str):
        return None, "no_capture_time"
    if not isinstance(offset, str):
        return None, "capture_time_has_no_time_zone"
    try:
        when = datetime.strptime(taken.strip("\x00 ") + offset.strip("\x00 "), "%Y:%m:%d %H:%M:%S%z")
    except ValueError:
        return None, "capture_time_unreadable"
    return when.astimezone(timezone.utc), "exif_datetime_original_with_offset"


def sun_from_photo(payload: bytes) -> dict[str, Any]:
    """Sun direction for one photo, only when the photo itself records capture time and location.

    This is where the sun was, not proof that it lit the scene (indoors, cloud, shadow).
    """
    try:
        exif = Image.open(io.BytesIO(payload)).getexif()
        when, time_source = _capture_time_utc(exif)
        lat, lon = _gps_lat_lon(exif)
    except Exception as exc:  # not an image PIL can read
        return {"status": "unknown", "reason": f"photo_unreadable: {type(exc).__name__}"}
    if when is None:
        return {"status": "unknown", "reason": time_source}
    if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180:
        return {"status": "unknown", "reason": "no_location"}
    east, north, up = sun_direction(when, lat, lon)
    return {
        "status": "computed",
        "method": "ephemeris_from_exif",
        "frame": "ENU",
        "direction_enu": [round(east, 6), round(north, 6), round(up, 6)],
        "azimuth_deg": round(math.degrees(math.atan2(east, north)) % 360.0, 3),
        "elevation_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, up)))), 3),
        "above_horizon": up > 0,
        "time_utc": when.isoformat(),
        "time_source": time_source,
        "latitude_deg": lat,
        "longitude_deg": lon,
    }
