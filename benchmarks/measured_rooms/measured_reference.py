"""Measured physical reference dataset (v2) for accuracy evaluation.

Every measurement carries its value, unit, method, instrument, uncertainty, timestamp,
reference frame and provenance. Nothing is inferred to fill a missing field; an incomplete
measurement is rejected with an actionable reason. `provenance_class == "measured"` is the
only class accepted as physical ground truth by `benchmarks/metrics/geometry.py`.

See `measured_reference.schema.v2.json` for the JSON Schema and `CAPTURE_CHECKLIST.md` for
the on-site capture and survey protocol.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_SPLITS = frozenset({"dev", "validation", "test", "blind_holdout"})
PROVENANCE_CLASSES = frozenset({"measured", "estimated", "synthetic"})
MEASURED_METHODS = frozenset({"laser", "tape", "survey"})
PROPERTY_UNITS: Mapping[str, str] = {
    "wall_length": "m", "room_length": "m", "room_width": "m", "ceiling_height": "m",
    "floor_area": "m2", "opening_width": "m", "opening_height": "m", "sill_height": "m",
    "object_width": "m", "object_height": "m", "object_depth": "m", "fixture_height": "m",
    "control_point_distance": "m",
}


class ReferenceError(ValueError):
    """A measured reference is malformed, incomplete or mislabelled."""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ReferenceError(f"{name}: expected a finite number, got {value!r}")
    return float(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReferenceError(f"{name}: expected a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class Measurement:
    id: str
    property: str
    entity_id: str
    value: float
    unit: str
    uncertainty: float
    method: str
    instrument: str
    timestamp_utc: str
    reference_frame: str
    provenance_class: str
    replicates: tuple[float, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        _text(self.id, "measurement.id")
        _text(self.entity_id, "measurement.entity_id")
        if self.property not in PROPERTY_UNITS:
            raise ReferenceError(f"{self.id}: unknown property {self.property!r}")
        if self.unit != PROPERTY_UNITS[self.property]:
            raise ReferenceError(f"{self.id}: {self.property} must be in {PROPERTY_UNITS[self.property]!r}, got {self.unit!r}")
        _finite(self.value, "measurement.value")
        if self.value <= 0:
            raise ReferenceError(f"{self.id}: positive physical value required")
        u = _finite(self.uncertainty, "measurement.uncertainty")
        if u <= 0:
            raise ReferenceError(f"{self.id}: uncertainty must be > 0 (0 is not a measurement)")
        _text(self.timestamp_utc, "measurement.timestamp_utc")
        _text(self.reference_frame, "measurement.reference_frame")
        if self.provenance_class not in PROVENANCE_CLASSES:
            raise ReferenceError(f"{self.id}: unknown provenance_class {self.provenance_class!r}")
        if self.provenance_class == "measured":
            if self.method not in MEASURED_METHODS:
                raise ReferenceError(f"{self.id}: measured provenance requires method in {sorted(MEASURED_METHODS)}")
            _text(self.instrument, "measurement.instrument")
        for i, rep in enumerate(self.replicates):
            _finite(rep, f"measurement.replicates[{i}]")
        if len(self.replicates) == 2:
            # Two independent measurements should agree within 2*sqrt(2)*sigma (difference of two normals).
            spread = abs(self.replicates[0] - self.replicates[1])
            if spread > 2 * math.sqrt(2) * self.uncertainty:
                raise ReferenceError(
                    f"{self.id}: replicate disagreement {spread:.6g} exceeds 2*sqrt(2)*uncertainty "
                    f"({2 * math.sqrt(2) * self.uncertainty:.6g})"
                )

    def as_dimension_item(self) -> dict[str, Any]:
        """Shape consumed by `benchmarks.metrics.geometry.dimension_errors`."""
        return {
            "name": f"{self.property}:{self.entity_id}",
            "value_m": self.value,
            "uncertainty_m": self.uncertainty,
            "provenance_class": self.provenance_class,
        }


@dataclass(frozen=True)
class PhotoRecord:
    path: str
    sha256: str
    timestamp_utc: str
    camera_id: str = ""

    def __post_init__(self) -> None:
        _text(self.path, "photo.path")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256.lower()):
            raise ReferenceError(f"{self.path}: photo sha256 must be 64 hex characters")
        _text(self.timestamp_utc, "photo.timestamp_utc")


@dataclass(frozen=True)
class ControlPoint:
    id: str
    xyz_m: tuple[float, float, float]
    uncertainty_m: float
    crs: str
    source: str
    timestamp_utc: str

    def __post_init__(self) -> None:
        _text(self.id, "control_point.id")
        if len(self.xyz_m) != 3:
            raise ReferenceError(f"{self.id}: xyz_m must have 3 coordinates")
        for c in self.xyz_m:
            _finite(c, "control_point.xyz_m")
        if _finite(self.uncertainty_m, "control_point.uncertainty_m") <= 0:
            raise ReferenceError(f"{self.id}: control point uncertainty must be > 0")
        _text(self.crs, "control_point.crs")
        _text(self.source, "control_point.source")
        _text(self.timestamp_utc, "control_point.timestamp_utc")


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    intrinsics_px: tuple[float, float, float, float]  # fx, fy, cx, cy
    uncertainty_px: float
    source: str
    distortion: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _text(self.camera_id, "camera_calibration.camera_id")
        if len(self.intrinsics_px) != 4:
            raise ReferenceError(f"{self.camera_id}: intrinsics_px must be [fx, fy, cx, cy]")
        fx, fy, cx, cy = (_finite(v, "intrinsics_px") for v in self.intrinsics_px)
        if fx <= 0 or fy <= 0:
            raise ReferenceError(f"{self.camera_id}: focal lengths must be > 0")
        if _finite(self.uncertainty_px, "uncertainty_px") <= 0:
            raise ReferenceError(f"{self.camera_id}: intrinsics uncertainty must be > 0")
        _text(self.source, "camera_calibration.source")


@dataclass(frozen=True)
class KnownCameraPose:
    photo_id: str
    camera_to_world: tuple[float, ...]  # row-major 16
    uncertainty_m: float
    source: str
    timestamp_utc: str

    def __post_init__(self) -> None:
        _text(self.photo_id, "known_camera_pose.photo_id")
        if len(self.camera_to_world) != 16:
            raise ReferenceError(f"{self.photo_id}: camera_to_world must be 16 row-major floats")
        r = [self.camera_to_world[0:3], self.camera_to_world[4:7], self.camera_to_world[8:11]]
        for row in r:
            for v in row:
                _finite(v, "camera_to_world rotation")
        det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
               - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
               + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
        if abs(det - 1.0) > 1e-3:
            raise ReferenceError(f"{self.photo_id}: rotation determinant {det:.6f} is not SO(3)")
        for v in self.camera_to_world[3:4] + self.camera_to_world[7:8] + self.camera_to_world[11:12] + self.camera_to_world[12:16]:
            _finite(v, "camera_to_world translation")
        if _finite(self.uncertainty_m, "uncertainty_m") <= 0:
            raise ReferenceError(f"{self.photo_id}: pose uncertainty must be > 0")
        _text(self.source, "known_camera_pose.source")
        _text(self.timestamp_utc, "known_camera_pose.timestamp_utc")


@dataclass(frozen=True)
class MeasuredReference:
    schema_version: str
    dataset_id: str
    version: str
    room_id: str
    split: str
    coordinate_frame: str
    synthetic: bool
    measurements: tuple[Measurement, ...]
    photos: tuple[PhotoRecord, ...] = ()
    control_points: tuple[ControlPoint, ...] = ()
    camera_calibration: tuple[CameraCalibration, ...] = ()
    known_camera_poses: tuple[KnownCameraPose, ...] = ()
    capture: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != "2.0.0":
            raise ReferenceError(f"unsupported schema_version {self.schema_version!r}")
        for name in ("dataset_id", "version", "room_id", "coordinate_frame"):
            _text(getattr(self, name), name)
        if self.split not in VALID_SPLITS:
            raise ReferenceError(f"unknown split {self.split!r}")
        if not self.measurements:
            raise ReferenceError("a measured reference needs at least one measurement")
        if not self.synthetic and not self.capture:
            raise ReferenceError("a real (non-synthetic) reference needs a capture/consent block")
        for m in self.measurements:
            if self.synthetic and m.provenance_class != "synthetic":
                raise ReferenceError(f"{m.id}: synthetic dataset cannot contain measured provenance")
            if not self.synthetic and m.provenance_class == "synthetic":
                raise ReferenceError(f"{m.id}: real dataset cannot contain synthetic measurements")

    @property
    def measured_dimensions(self) -> tuple[Measurement, ...]:
        return tuple(m for m in self.measurements if m.provenance_class == "measured")

    def dimension_items(self, *, measured_only: bool = True) -> list[dict[str, Any]]:
        items = self.measured_dimensions if measured_only else self.measurements
        return [m.as_dimension_item() for m in items]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "dataset_id": self.dataset_id,
            "version": self.version, "room_id": self.room_id, "split": self.split,
            "coordinate_frame": self.coordinate_frame, "synthetic": self.synthetic,
            "capture": dict(self.capture),
            "measurements": [vars(m) | {"replicates": list(m.replicates)} for m in self.measurements],
            "photos": [vars(p) for p in self.photos],
            "control_points": [vars(c) | {"xyz_m": list(c.xyz_m)} for c in self.control_points],
            "camera_calibration": [vars(c) | {"intrinsics_px": list(c.intrinsics_px), "distortion": list(c.distortion)}
                                   for c in self.camera_calibration],
            "known_camera_poses": [vars(p) | {"camera_to_world": list(p.camera_to_world)} for p in self.known_camera_poses],
        }


def from_dict(data: Mapping[str, Any]) -> MeasuredReference:
    """Validate and parse a v2 measured reference; never fills missing fields with defaults."""
    for key in ("schema_version", "dataset_id", "version", "room_id", "split", "coordinate_frame", "measurements"):
        if key not in data:
            raise ReferenceError(f"missing required field {key!r}")
    measurements = tuple(
        Measurement(
            id=_text(m.get("id"), "measurement.id"),
            property=_text(m.get("property"), "measurement.property"),
            entity_id=_text(m.get("entity_id"), "measurement.entity_id"),
            value=_finite(m.get("value"), "measurement.value"),
            unit=_text(m.get("unit"), "measurement.unit"),
            uncertainty=_finite(m.get("uncertainty"), "measurement.uncertainty"),
            method=_text(m.get("method"), "measurement.method"),
            instrument=_text(m.get("instrument"), "measurement.instrument"),
            timestamp_utc=_text(m.get("timestamp_utc"), "measurement.timestamp_utc"),
            reference_frame=_text(m.get("reference_frame"), "measurement.reference_frame"),
            provenance_class=_text(m.get("provenance_class"), "measurement.provenance_class"),
            replicates=tuple(m.get("replicates", ())),
            notes=str(m.get("notes", "")),
        )
        for m in data["measurements"]
    )
    photos = tuple(PhotoRecord(**p) for p in data.get("photos", ()))
    cps = tuple(
        ControlPoint(_text(c.get("id"), "control_point.id"), tuple(c["xyz_m"]),
                     _finite(c.get("uncertainty_m"), "control_point.uncertainty_m"),
                     _text(c.get("crs"), "control_point.crs"), _text(c.get("source"), "control_point.source"),
                     _text(c.get("timestamp_utc"), "control_point.timestamp_utc"))
        for c in data.get("control_points", ())
    )
    cals = tuple(
        CameraCalibration(_text(c.get("camera_id"), "camera_calibration.camera_id"),
                          tuple(c["intrinsics_px"]), _finite(c.get("uncertainty_px"), "uncertainty_px"),
                          _text(c.get("source"), "camera_calibration.source"), tuple(c.get("distortion", ())))
        for c in data.get("camera_calibration", ())
    )
    poses = tuple(KnownCameraPose(**p) for p in data.get("known_camera_poses", ()))
    return MeasuredReference(
        schema_version=data["schema_version"], dataset_id=data["dataset_id"], version=data["version"],
        room_id=data["room_id"], split=data["split"], coordinate_frame=data["coordinate_frame"],
        synthetic=bool(data.get("synthetic", False)), measurements=measurements, photos=photos,
        control_points=cps, camera_calibration=cals, known_camera_poses=poses,
        capture=dict(data.get("capture", {})),
    )


def load(path: str | Path) -> MeasuredReference:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def dataset_version(data: Mapping[str, Any]) -> str:
    """Hash of the canonical content, excluding the declared version tag itself."""
    body = {k: v for k, v in data.items() if k != "version"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
