"""Sim(3) re-expression of WorldIR quantities (issue #507, multi-session scale adoption).

Two independently reconstructed (relative-gauge) sessions differ by an unknown *scale* as well as a rigid pose, so
adopting one into the other needs a similarity ``p' = s R p + t`` -- not the rigid ``R p + t`` the adoption path used to
apply (and refuse on any mismatch). This module is the single place that knows how each kind of WorldIR quantity
transforms. (``reconstruction.spatial.frames.Sim3`` is the frame algebra between *named point frames*; world_ir may not
import the reconstruction layer, so this is the quantity-level layer that duck-types it via ``from_sim3``.)

=============  ==========================  =============================================================
kind           transform                   examples
=============  ==========================  =============================================================
POINT          ``s R p + t``               ``position``, ``start_xyz_m``, ``footprint_polygon_xyz_m``
DIRECTION      ``R d``                     ``normal``, ``up``  (unit vectors: scale-invariant)
LENGTH         ``s x``                     ``length_m``, ``thickness_m``, ``sill_height_m`` (an offset)
AREA           ``s^2 x``                   ``floor_area_m2``
VOLUME         ``s^3 x``                   ``volume_m3``
UP_COORDINATE  ``s x + t . up``            ``floor_height_m``, ``elevation_m`` (a point on the up axis)
INVARIANT      unchanged                   angles, ratios, counts, confidences (the *rotation* is composed elsewhere)
=============  ==========================  =============================================================

The classification is **declared**, never guessed: a numeric field that looks metric (a ``_m`` / ``_m2`` / ``_m3`` suffix,
or a bare name such as ``area`` / ``height``) but is not in the table raises :class:`SimilarityError`, so a candidate is
refused rather than adopted with a quantity left in the wrong gauge or rescaled on an assumption. Numeric fields with no
metric look and no declaration are *left alone and listed* in the report (``unclassified``), never silently.

Uncertainty propagates: a transformed value's sigma becomes ``sqrt((s^k sigma)^2 + (k s^(k-1) v sigma_s)^2)`` for a
dimension of exponent ``k``, so the scale's own standard error is carried into every quantity it touched. An unknown
sigma stays unknown (never zero).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

#: A similarity whose scale is within this of 1.0 is applied as rigid (the registration's own noise floor).
RIGID_EPS = 1e-9
#: A matrix is accepted as ``s R`` only if ``R`` is orthonormal to this tolerance.
ORTHO_TOL = 1e-6
#: Sanity bounds: a gauge ratio outside this range is far more likely a failed registration than two real gauges.
SCALE_MIN, SCALE_MAX = 0.05, 20.0


class SimilarityError(ValueError):
    """The similarity (or a quantity it must transform) cannot be applied exactly; callers must refuse, not approximate."""


class Kind(str, Enum):
    POINT = "point"
    POINTS = "points"
    VECTOR = "vector"  # a relative 3-vector: s R v (no translation)
    DIRECTION = "direction"
    LENGTH = "length"
    LENGTHS = "lengths"  # a list/tuple of lengths
    AREA = "area"
    VOLUME = "volume"
    UP_COORDINATE = "up_coordinate"
    INVARIANT = "invariant"  # angles, ratios, counts, confidences, ids: do not change under a similarity
    PLAN_2D = "plan_2d"  # 2D plan coordinates: need the plan basis (refused under any non-identity similarity)
    GEO_ABSOLUTE = "geo_absolute"  # georeferenced absolute position (lat/lon/alt): meaningless to rescale locally


# ------------------------------------------------------------------------------------------------ declared quantities
# Every key below is a *declared* quantity of the WorldIR custom-property schema, taken from the producers and
# validators in this repository (perception/architecture/*, world_ir/validation.py, engine/*). Adding a producer's new
# metric field means adding it here; until then a similarity refuses it (see ``transform_properties``).

_LENGTH_KEYS = frozenset("""
length_m width_m height_m thickness_m depth_m radius_m rise_m going_m span_m offset_m distance_m
sill_m sill_height_m height_above_floor_m base_height_above_floor_m ceiling_height_min_m ceiling_height_max_m
total_run_m total_rise_m projection_depth_m overlap_m cell_m measured_m extent_u_m extent_v_m floor_dimension_u_m floor_dimension_v_m
separation_lower_bound_m rms_residual_m rms_m max_residual_m max_diff_m max_gap_m plane_distance_m touch_tol_m tolerance_m accuracy_m
sigma_m uncertainty_m distance_to_wall_m bottom_m top_m effective_pitch_mm effective_gsd_mm rms_surface_residual_mm head_diameter_mm
""".split())
_LENGTH_LIST_KEYS = frozenset("""
wall_lengths_m opening_widths_m height_layers_m footprint_edge_heights_m dimensions_m plan_obb_size_m unobserved_spans_m
""".split())
_AREA_KEYS = frozenset({"area", "area_m2", "floor_area_m2", "bbox_floor_area_m2"})
_VOLUME_KEYS = frozenset({"volume_m3"})
#: a point on the up axis in the reconstruction frame (storey elevation): scales AND is translated along up.
_UP_COORDINATE_KEYS = frozenset({"floor_height_m", "elevation_m", "floor_elevation_m"})
_POINT_KEYS = frozenset({"position", "position_m", "center_m", "start_xyz_m", "end_xyz_m", "center_xyz_m"})
_POINT_LIST_KEYS = frozenset({"footprint_polygon_xyz_m", "polygon_xyz_m"})
_VECTOR_KEYS = frozenset({"display_offset"})  # a relative offset: scales and rotates, never translates
_DIRECTION_KEYS = frozenset({"up", "direction", "outward", "e1", "e2", "normal"})
_PLAN2D_KEYS = frozenset({"footprint_polygon_m", "polygon_m", "plan_obb_centre_m", "footprint"})
_GEO_KEYS = frozenset({"latitude_deg", "longitude_deg", "lat_deg", "lon_deg", "altitude_m", "alt_m"})
#: names whose frame/convention is not recorded (elevation vs offset depends on the producer): refused rather than assumed.
_AMBIGUOUS_KEYS = frozenset({"head_height_m"})
_ANGLE_SUFFIXES = ("_deg", "_rad")
_INVARIANT_KEYS = frozenset({"confidence", "score", "count", "index", "lod_level", "id"})
_INVARIANT_SUFFIXES = ("_ratio", "_fraction", "_count", "_score", "_confidence", "_index", "_id", "_ids", "_px", "_pct", "_prob")

#: names that read as metric quantities even without a unit suffix (issue #507: ``area`` / ``height`` / ``length_m``).
_METRIC_LOOKING = re.compile(
    r"(^|_)(area|height|width|length|depth|thickness|radius|diameter|distance|elevation|altitude|perimeter|volume|span|"
    r"offset|extent|size|dimension|dimensions|rise|run|going|clearance|spacing|gap|residual|tolerance|accuracy|sigma)(_|$)")
_UNIT_SUFFIX = re.compile(r"_(m|m2|m3|mm|cm|km|ft|in)$")

_UNIT_KIND: dict[str, Kind | None] = {
    "m": Kind.LENGTH, "meter": Kind.LENGTH, "metre": Kind.LENGTH, "model_units": Kind.LENGTH, "model_unit": Kind.LENGTH,
    "m2": Kind.AREA, "model_units2": Kind.AREA, "m3": Kind.VOLUME, "model_units3": Kind.VOLUME,
    "deg": Kind.INVARIANT, "rad": Kind.INVARIANT, "": None,
}


def classify(key: str) -> Kind | None:
    """The declared kind of a custom-property key, or None when the schema does not declare it."""
    if key in _POINT_KEYS:
        return Kind.POINT
    if key in _POINT_LIST_KEYS:
        return Kind.POINTS
    if key in _VECTOR_KEYS:
        return Kind.VECTOR
    if key in _DIRECTION_KEYS:
        return Kind.DIRECTION
    if key in _LENGTH_KEYS:
        return Kind.LENGTH
    if key in _LENGTH_LIST_KEYS:
        return Kind.LENGTHS
    if key in _AREA_KEYS:
        return Kind.AREA
    if key in _VOLUME_KEYS:
        return Kind.VOLUME
    if key in _UP_COORDINATE_KEYS:
        return Kind.UP_COORDINATE
    if key in _PLAN2D_KEYS:
        return Kind.PLAN_2D
    if key in _GEO_KEYS:
        return Kind.GEO_ABSOLUTE
    if key in _INVARIANT_KEYS or key.endswith(_INVARIANT_SUFFIXES) or key.endswith(_ANGLE_SUFFIXES):
        return Kind.INVARIANT
    return None


def looks_metric(key: str) -> bool:
    return bool(_UNIT_SUFFIX.search(key) or _METRIC_LOOKING.search(key))


# ------------------------------------------------------------------------------------------------ the similarity


@dataclass(frozen=True)
class Similarity:
    """``p_to = scale * rotation @ p_from + translation`` (a proper similarity: scale > 0, rotation in SO(3))."""

    scale: float
    rotation: np.ndarray = field(repr=False)
    translation: np.ndarray = field(repr=False)
    scale_std_error: float | None = None  # std error of ``scale`` as estimated by the registration; None = not estimated
    method: str = ""
    evidence_ref: str = ""  # id of the persisted registration record this was measured in

    def __post_init__(self) -> None:
        s = float(self.scale)
        if not math.isfinite(s) or s <= 0.0:
            raise SimilarityError(f"scale must be a positive finite number, got {self.scale!r}")
        if not (SCALE_MIN <= s <= SCALE_MAX):
            raise SimilarityError(f"scale {s:.4g} is outside the plausible gauge ratio [{SCALE_MIN}, {SCALE_MAX}]")
        r = np.asarray(self.rotation, dtype=np.float64)
        t = np.asarray(self.translation, dtype=np.float64).reshape(-1)
        if r.shape != (3, 3) or t.shape != (3,) or not (np.isfinite(r).all() and np.isfinite(t).all()):
            raise SimilarityError("rotation must be a finite 3x3 and translation a finite 3-vector")
        if not np.allclose(r @ r.T, np.eye(3), atol=ORTHO_TOL) or not math.isclose(float(np.linalg.det(r)), 1.0, abs_tol=ORTHO_TOL):
            raise SimilarityError("rotation is not a proper rotation (orthonormal, det +1): shear or reflection cannot be applied")
        if self.scale_std_error is not None and not (math.isfinite(self.scale_std_error) and self.scale_std_error >= 0.0):
            raise SimilarityError("scale_std_error must be a non-negative finite number or None")
        object.__setattr__(self, "scale", s)
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)

    @classmethod
    def from_matrix(cls, m: Any, *, scale_std_error: float | None = None, method: str = "", evidence_ref: str = "") -> Similarity:
        """Decompose a 4x4 ``[[sR, t], [0, 1]]``. Refuses anything that is not exactly a similarity (shear, reflection,
        anisotropic scale, perspective row)."""
        a = np.asarray(m, dtype=np.float64)
        if a.shape != (4, 4) or not np.isfinite(a).all():
            raise SimilarityError("the transform must be a finite 4x4 matrix")
        if not np.allclose(a[3], [0.0, 0.0, 0.0, 1.0], atol=ORTHO_TOL):
            raise SimilarityError("the transform's last row is not [0, 0, 0, 1]")
        lin = a[:3, :3]
        det = float(np.linalg.det(lin))
        if not det > 0.0:
            raise SimilarityError("the transform reflects (non-positive determinant); a mirrored session is not a gauge difference")
        s = det ** (1.0 / 3.0)
        r = lin / s
        if not np.allclose(r @ r.T, np.eye(3), atol=ORTHO_TOL):
            raise SimilarityError("the transform's linear part is not a uniform scale times a rotation (shear or anisotropic scale)")
        return cls(s, r, a[:3, 3], scale_std_error, method, evidence_ref)

    @classmethod
    def from_sim3(cls, sim3: Any, **kw: Any) -> Similarity:
        """From any object with ``scale`` / ``R`` / ``t`` (e.g. ``reconstruction.spatial.frames.Sim3``) without importing it."""
        return cls(sim3.scale, sim3.R, sim3.t, **kw)

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.scale * self.rotation, self.translation
        return m

    # point/vector algebra --------------------------------------------------------------------------------------
    def point(self, p: Any) -> list[float]:
        return [float(v) for v in self.scale * self.rotation @ np.asarray(p, dtype=np.float64) + self.translation]

    def direction(self, d: Any) -> list[float]:
        return [float(v) for v in self.rotation @ np.asarray(d, dtype=np.float64)]

    def length(self, x: float) -> float:
        return float(x) * self.scale

    def area(self, x: float) -> float:
        return float(x) * self.scale ** 2

    def volume(self, x: float) -> float:
        return float(x) * self.scale ** 3

    def power(self, exponent: int) -> float:
        return self.scale ** exponent

    # classification ---------------------------------------------------------------------------------------------
    @property
    def is_rigid(self) -> bool:
        return abs(self.scale - 1.0) <= RIGID_EPS

    @property
    def is_identity(self) -> bool:
        return self.is_rigid and bool(np.allclose(self.rotation, np.eye(3), atol=RIGID_EPS)) and bool(np.allclose(self.translation, 0.0, atol=RIGID_EPS))

    def up_translation(self, up: str) -> float:
        return float(self.translation[{"y": 1, "z": 2}[up]])

    def maps_up_to_up(self, up: str) -> bool:
        """True when the rotation keeps the chosen up axis pointing up (a rotation about it): the precondition for moving an
        up-axis *coordinate* by ``s x + t_up``."""
        i = {"y": 1, "z": 2}[up]
        return bool(np.isclose(self.rotation[i, i], 1.0, atol=1e-6))

    def propagate_sigma(self, value: float, sigma: float | None, exponent: int) -> float | None:
        """sigma of ``s**exponent * value`` given the value's sigma and the scale's std error (independent). None stays None."""
        if sigma is None:
            return None
        term = self.power(exponent) * float(sigma)
        if self.scale_std_error is None:
            return term
        d_scale = abs(exponent) * self.power(exponent) / self.scale * self.scale_std_error * abs(float(value))
        return math.hypot(term, d_scale)

    def to_dict(self) -> dict[str, Any]:
        return {"scale": self.scale, "scale_std_error": self.scale_std_error, "rotation": self.rotation.tolist(),
                "translation": self.translation.tolist(), "matrix": self.matrix().tolist(), "method": self.method,
                "evidence_ref": self.evidence_ref}


# ------------------------------------------------------------------------------------------------ the report


@dataclass
class TransformReport:
    """What a similarity changed -- the transformation history an auditor reads. Counts are per Kind; ``unclassified`` lists
    numeric non-metric-looking fields that were left alone (never rescaled on an assumption)."""

    transformed: dict[str, int] = field(default_factory=dict)
    invariant: int = 0
    unclassified: list[str] = field(default_factory=list)

    def note(self, kind: Kind) -> None:
        self.transformed[kind.value] = self.transformed.get(kind.value, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {"transformed": dict(sorted(self.transformed.items())), "invariant_fields": self.invariant,
                "unclassified_numeric_fields": sorted(set(self.unclassified))[:200]}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num3(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_num(i) for i in v)


def _refuse(where: str, why: str) -> SimilarityError:
    return SimilarityError(f"cannot re-express {where} under a similarity: {why}")


def _scale_dimension_dict(d: dict, sim: Similarity, where: str, report: TransformReport) -> bool:
    """A ``{"value", "unit", ...}`` dimension / Measurement dict (world_ir.measure.make_dimension, schema_v1.Measurement).
    Returns True when ``d`` was such a dict and has been handled."""
    if "value" not in d or "unit" not in d or not _is_num(d["value"]):
        return False
    unit = str(d["unit"]).strip().lower()
    if unit not in _UNIT_KIND:
        raise _refuse(where, f"unit {d['unit']!r} is not a declared length/area/volume unit")
    kind = _UNIT_KIND[unit]
    if kind is None:
        raise _refuse(where, "a value with no recorded unit cannot be classified as length, area or dimensionless")
    if kind is Kind.INVARIANT:
        report.invariant += 1
        return True
    exp = {Kind.LENGTH: 1, Kind.AREA: 2, Kind.VOLUME: 3}[kind]
    value = float(d["value"])
    d["value"] = value * sim.power(exp)
    for k in ("sigma", "precision"):  # in the value's own unit
        if k in d and _is_num(d[k]):
            d[k] = sim.propagate_sigma(value, float(d[k]), exp)
    if "uncertainty_m" in d and _is_num(d["uncertainty_m"]):  # always a length
        d["uncertainty_m"] = sim.propagate_sigma(value, float(d["uncertainty_m"]), 1)
    unc = d.get("uncertain")
    if isinstance(unc, dict) and _is_num(unc.get("value")):
        v0, s0 = float(unc["value"]), unc.get("sigma")
        unc["value"] = v0 * sim.power(exp)
        unc["sigma"] = sim.propagate_sigma(v0, float(s0), exp) if _is_num(s0) else s0
    report.note(kind)
    return True


def plan_basis_of(basis: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalised ``(e1, e2)`` plan basis from a recorded ``footprint_basis``, or None when absent/invalid.

    A 2D plan coordinate ``(a, b)`` means the world point ``a e1 + b e2`` (origin at the world origin). Under a similarity
    ``p' = s R p + t`` and the basis rotates with the world (``e1' = R e1``, ``e2' = R e2``), so the plan coordinates become
    ``(s a + t . e1', s b + t . e2')``. That is exact only for an orthonormal basis, so a malformed basis is refused.
    """
    if basis is None:
        return None
    try:
        e1 = np.asarray(basis.get("e1"), dtype=np.float64) if isinstance(basis, dict) else np.asarray(basis[0], dtype=np.float64)
        e2 = np.asarray(basis.get("e2"), dtype=np.float64) if isinstance(basis, dict) else np.asarray(basis[1], dtype=np.float64)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if e1.shape != (3,) or e2.shape != (3,) or not (np.isfinite(e1).all() and np.isfinite(e2).all()):
        return None
    if abs(float(np.linalg.norm(e1)) - 1.0) > 1e-6 or abs(float(np.linalg.norm(e2)) - 1.0) > 1e-6 or abs(float(e1 @ e2)) > 1e-6:
        return None
    if isinstance(basis, dict) and basis.get("up") is not None:
        up = np.asarray(basis["up"], dtype=np.float64)
        if up.shape != (3,) or not np.isfinite(up).all() or abs(float(e1 @ up)) > 1e-6 or abs(float(e2 @ up)) > 1e-6:
            return None
    return e1, e2


def _scale_dimension_fusion(record: dict, sim: Similarity, up: str, where: str, report: TransformReport,
                            plan_basis_vectors: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """B14's ``custom_properties['dimension_fusion']``: per-axis fused width/height/depth records.

    Each axis is a declared length: its ``value`` is a length (x s), its ``sigma`` is a length (scale-error propagated
    when the similarity carries one; an unknown sigma stays None), and the ``used`` / ``rejected`` observation ids are
    identifiers (invariant). Any other field follows the strict property rules. Fail closed on an unexpected shape.
    """
    for axis, entry in record.items():
        here = f"{where}.{axis}"
        if classify(axis) is not Kind.LENGTH:
            raise _refuse(here, f"dimension_fusion axis {axis!r} is not a declared length")
        if not isinstance(entry, dict):
            raise _refuse(here, "a dimension_fusion entry is not a record")
        value = entry.get("value")
        if not _is_num(value):
            raise _refuse(here, f"dimension_fusion value must be a number, got {value!r}")
        sigma = entry.get("sigma")
        if sigma is not None and not _is_num(sigma):
            raise _refuse(here, f"dimension_fusion sigma must be a number or null, got {sigma!r}")
        for id_key in ("used", "rejected"):
            if id_key in entry and not isinstance(entry[id_key], (list, tuple)):
                raise _refuse(here, f"dimension_fusion {id_key} must be a list of observation ids")
        if sigma is not None:
            entry["sigma"] = sim.propagate_sigma(float(value), float(sigma), 1)
        entry["value"] = sim.length(float(value))
        report.note(Kind.LENGTH)
        extra = {k: x for k, x in entry.items() if k not in ("value", "sigma", "used", "rejected")}
        if extra:
            transform_properties(extra, sim, up, where=here, report=report, plan_basis=plan_basis_vectors)
            entry.update(extra)


def _scale_value(key: str, kind: Kind, v: Any, sim: Similarity, up: str, where: str, report: TransformReport,
                 plan_basis_vectors: tuple[np.ndarray, np.ndarray] | None = None) -> Any:
    if kind is Kind.INVARIANT:
        report.invariant += 1
        return v
    if kind is Kind.GEO_ABSOLUTE:
        raise _refuse(where, f"{key} is a georeferenced absolute position; a gauge change would detach it from its anchor")
    if kind is Kind.PLAN_2D:
        if plan_basis_vectors is None:
            raise _refuse(where, f"2D plan field {key} needs the footprint basis, which is not recorded")
        e1, e2 = plan_basis_vectors
        t = np.asarray(sim.translation, dtype=np.float64)
        shift = [float(t @ (sim.rotation @ e1)), float(t @ (sim.rotation @ e2))]
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v):
            report.note(kind)
            return [sim.scale * float(v[0]) + shift[0], sim.scale * float(v[1]) + shift[1]]
        if isinstance(v, (list, tuple)) and all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_num(x) for x in p) for p in v
        ):
            report.note(kind)
            return [[sim.scale * float(p[0]) + shift[0], sim.scale * float(p[1]) + shift[1]] for p in v]
        raise _refuse(where, f"{key} is a declared 2D plan field but is not a 2-point or a list of 2-points")
    if kind in (Kind.LENGTH, Kind.AREA, Kind.VOLUME, Kind.UP_COORDINATE):
        if not _is_num(v):
            raise _refuse(where, f"{key} is a declared {kind.value} but holds {type(v).__name__}")
        if kind is Kind.UP_COORDINATE:
            if not sim.maps_up_to_up(up):
                raise _refuse(where, f"{key} is an up-axis coordinate and the rotation does not preserve the {up.upper()} axis")
            report.note(kind)
            return sim.length(v) + sim.up_translation(up)
        report.note(kind)
        return float(v) * sim.power({Kind.LENGTH: 1, Kind.AREA: 2, Kind.VOLUME: 3}[kind])
    if kind is Kind.LENGTHS:
        if isinstance(v, (list, tuple)) and all(_is_num(i) for i in v):
            report.note(kind)
            return [sim.length(i) for i in v]
        if isinstance(v, (list, tuple)) and all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_num(i) for i in p) for p in v
        ):
            report.note(kind)  # spans: a list of [start, end] pairs of lengths
            return [[sim.length(i) for i in p] for p in v]
        raise _refuse(where, f"{key} is a declared list of lengths but holds something else")
    if kind is Kind.DIRECTION:
        if not _num3(v):
            raise _refuse(where, f"{key} is a declared direction but is not a 3-vector")
        report.note(kind)
        return sim.direction(v)
    if kind is Kind.VECTOR:
        if not _num3(v):
            raise _refuse(where, f"{key} is a declared vector but is not a 3-vector")
        report.note(kind)
        return [float(x) for x in sim.scale * sim.rotation @ np.asarray(v, dtype=np.float64)]
    if kind is Kind.POINT:
        if not _num3(v):
            raise _refuse(where, f"{key} is a declared point but is not a 3-vector")
        report.note(kind)
        return sim.point(v)
    if kind is Kind.POINTS:
        if not (isinstance(v, (list, tuple)) and all(_num3(p) for p in v)):
            raise _refuse(where, f"{key} is a declared point list but holds something else")
        report.note(kind)
        return [sim.point(p) for p in v]
    raise _refuse(where, f"{key} has no transformation rule")  # pragma: no cover - all Kinds handled above


def _numericish(v: Any) -> bool:
    """True for a number, a list of numbers (or 2-point/nested numeric lists), or a dimension dict with a numeric value."""
    if _is_num(v):
        return True
    if isinstance(v, dict) and _is_num(v.get("value")):
        return True
    if isinstance(v, (list, tuple)) and v:
        if all(_is_num(i) for i in v):
            return True
        if all(isinstance(i, (list, tuple)) and i and all(_is_num(x) for x in i) for i in v):
            return True
    return False


def transform_properties(props: dict, sim: Similarity, up: str, *, where: str, report: TransformReport,
                         plan_basis: Any = None) -> None:
    """Re-express one ``custom_properties``-like dict (recursively) under ``sim``, in place.

    Refuses (SimilarityError) on a metric-looking field the schema does not declare, a declared field whose value has the
    wrong shape, and anything whose transformation needs information the data does not carry. ``plan_basis`` is a recorded
    ``footprint_basis`` (``e1``/``e2``/``up``) that lets 2D plan coordinates be re-expressed exactly; without it a plan field
    is refused. The identity transforms nothing.
    """
    if sim.is_identity:
        return
    basis = plan_basis if (isinstance(plan_basis, tuple) and len(plan_basis) == 2 and all(isinstance(x, np.ndarray) for x in plan_basis)) else plan_basis_of(plan_basis)
    for key in list(props):
        v = props[key]
        here = f"{where}.{key}"
        if key in ("bounds_min", "bounds_max") or key.endswith(("_hash", "_uri")):
            continue  # AABBs are re-expressed as a pair below; hashes/uris are not quantities
        if key == "evidence" and isinstance(v, dict):
            # ``determinations`` is re-expressed by transform_entity_evidence; every other field follows the same strict rules
            rest = {k: x for k, x in v.items() if k != "determinations"}
            transform_properties(rest, sim, up, where=here, report=report, plan_basis=basis)
            v.update(rest)
            continue
        if isinstance(v, dict) and isinstance(v.get("x"), (int, float)) and {"x", "y", "z"} <= set(v) and classify(key) in (Kind.POINT, Kind.DIRECTION, Kind.VECTOR):
            xyz = [v["x"], v["y"], v["z"]]
            if not _num3(xyz):
                raise _refuse(here, f"{key} is a declared point/direction/vector with non-numeric components")
            ck = classify(key)
            if ck is Kind.POINT:
                out = sim.point(xyz)
            elif ck is Kind.DIRECTION:
                out = sim.direction(xyz)
            else:
                out = [float(x) for x in sim.scale * sim.rotation @ np.asarray(xyz, dtype=np.float64)]
            props[key] = {**v, "x": out[0], "y": out[1], "z": out[2]}
            report.note(ck)
            continue
        if key == "dimension_fusion" and isinstance(v, dict):
            _scale_dimension_fusion(v, sim, up, here, report, basis)
            continue
        if key in _AMBIGUOUS_KEYS and (_is_num(v) or _num3(v)):
            raise _refuse(here, f"{key} is an elevation or an offset depending on the producer; its frame is not recorded")
        dimension_dict = isinstance(v, dict) and "value" in v and "unit" in v
        if not dimension_dict and classify(key) is None and looks_metric(key) and _numericish(v):
            raise _refuse(here, f"{key} looks like a metric quantity but is not a schema-declared length, area, volume or "
                                "coordinate (declare it in world_ir.similarity before adopting across gauges)")
        if isinstance(v, dict):
            if _scale_dimension_dict(v, sim, here, report):
                continue
            transform_properties(v, sim, up, where=here, report=report, plan_basis=basis)
            continue
        if isinstance(v, list) and v and all(isinstance(i, dict) for i in v):
            for n, item in enumerate(v):
                transform_properties(item, sim, up, where=f"{here}[{n}]", report=report, plan_basis=basis)
            continue
        if key in _AMBIGUOUS_KEYS and (_is_num(v) or _num3(v)):
            raise _refuse(here, f"{key} is an elevation or an offset depending on the producer; its frame is not recorded")
        kind = classify(key)
        numeric = _is_num(v) or (isinstance(v, (list, tuple)) and len(v) > 0 and all(_is_num(i) for i in v))
        if kind is None:
            if numeric:
                report.unclassified.append(here)
            continue
        props[key] = _scale_value(key, kind, v, sim, up, here, report, basis)
    if _num3(props.get("bounds_min")) and _num3(props.get("bounds_max")):
        props["bounds_min"], props["bounds_max"] = aabb(props["bounds_min"], props["bounds_max"], sim)
        report.note(Kind.POINTS)


def aabb(lo: Any, hi: Any, sim: Similarity) -> tuple[list[float], list[float]]:
    """The enclosing axis-aligned box of a box's image. Exact under scale+translation; under a rotation the exact image is not
    axis-aligned, so the result is the (looser) enclosing box -- callers record that."""
    lo_a, hi_a = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    corners = np.array([[x, y, z] for x in (lo_a[0], hi_a[0]) for y in (lo_a[1], hi_a[1]) for z in (lo_a[2], hi_a[2])])
    moved = corners @ (sim.scale * sim.rotation).T + sim.translation
    return [float(v) for v in moved.min(axis=0)], [float(v) for v in moved.max(axis=0)]


def refuse_if_metric_scale_contradicted(metadata: dict, sim: Similarity) -> None:
    """A candidate that declares ``metadata['scale']['state'] == 'metric'`` was measured against a physical reference; rescaling it
    by a non-unit similarity would contradict that declaration, so it is refused (two metric sessions must already share a gauge)."""
    scale = metadata.get("scale") if isinstance(metadata, dict) else None
    if isinstance(scale, dict) and str(scale.get("state", "")).lower() == "metric" and not sim.is_rigid:
        raise SimilarityError("the candidate declares a metric scale; applying a non-unit similarity would contradict it")


# ------------------------------------------------------------------------------------------------ evidence-world shapes
# The reconstruction the adoption path actually receives (apps/api/evidence_world_stage.py, engine/multiengine/surfaces.py)
# carries its metric content in these declared structures. They follow the same rules as world_scale.apply_calibration (the
# gauge->metric calibration), but re-express under a full similarity and never relabel the scale state.

_GAUGE_LABEL_KEYS = frozenset({"scale_state", "units", "frame_id", "frame", "calibration_id", "scale", "pre_calibration",
                               "pre_adoption", "method", "bounds_reframing", "bounds_after_rotation"})


def _unc(unc: Any, sim: Similarity, extent: Any = None, *, position: bool = False) -> Any:
    """1-sigma uncertainty after the similarity. ``extent`` (the dimension itself) enables the scale-error term; without it the
    value is scaled and flagged ``not_propagated`` -- never dropped, never invented."""
    if unc is None:
        return None
    s = sim.scale
    if _is_num(unc):
        return sim.propagate_sigma(extent, float(unc), 1) if _is_num(extent) else {"sigma": s * float(unc), "scale_term": "not_propagated"}
    if isinstance(unc, (list, tuple)) and len(unc) == 3 and all(_is_num(u) for u in unc):
        if position and not np.allclose(sim.rotation, np.eye(3), atol=1e-9):  # per-axis sigmas of a rotated frame are a covariance, not a rotated list
            cov = sim.rotation @ np.diag([(s * float(u)) ** 2 for u in unc]) @ sim.rotation.T
            return {"covariance": cov.tolist(), "scaled_by": s, "scale_term": "not_propagated", "rotated_from_axis_sigmas": True}
        ext = list(extent) if isinstance(extent, (list, tuple)) and len(extent) == 3 and all(_is_num(e) for e in extent) else None
        if ext is None:
            return [{"sigma": s * float(u), "scale_term": "not_propagated"} for u in unc]
        return [sim.propagate_sigma(e, float(u), 1) for u, e in zip(unc, ext, strict=True)]
    if isinstance(unc, dict) and isinstance(unc.get("covariance"), list):
        cov, r = np.asarray(unc["covariance"], dtype=np.float64), sim.rotation
        if cov.shape != (3, 3):
            return {"original": unc, "scale_term": "unrecognised_shape_not_propagated"}
        return {**unc, "covariance": (s * s * r @ cov @ r.T).tolist(), "scaled_by": s, "scale_term": "not_propagated"}
    return {"original": unc, "scale_term": "unrecognised_shape_not_propagated"}


def _transform_determinations(dets: dict, sim: Similarity, where: str, report: TransformReport) -> dict:
    """``custom_properties['evidence']['determinations']``: cached position / dimensions (value, candidates, uncertainty). Originals are
    kept under ``pre_adoption`` so a reader of ``determinations`` and a reader of ``transform`` never disagree about what changed."""
    out = {k: v for k, v in dets.items()}
    for q in ("position", "dimensions"):
        d = out.get(q)
        if not isinstance(d, dict):
            continue
        import copy
        d = copy.deepcopy(d)
        d["pre_adoption"] = {"value": copy.deepcopy(dets[q].get("value")), "uncertainty": copy.deepcopy(dets[q].get("uncertainty")),
                             "frame": dets[q].get("frame")}

        def conv(v: Any, _q: str = q) -> Any:
            if v is None:
                return v
            if not _num3(v):
                raise _refuse(where, f"determinations.{_q} holds a value that is not a 3-vector")
            return sim.point(v) if _q == "position" else [sim.length(x) for x in v]

        d["value"] = conv(d.get("value"))
        d["candidates"] = [{**c, "value": conv(c.get("value"))} if isinstance(c, dict) else c for c in d.get("candidates") or []]
        d["uncertainty"] = _unc(d.get("uncertainty"), sim, dets[q].get("value") if q == "dimensions" else None, position=q == "position")
        out[q] = d
        report.note(Kind.POINT if q == "position" else Kind.LENGTHS)
    return out


def transform_quality_metrics(qm: dict | None, sim: Similarity, up: str, *, where: str, report: TransformReport,
                              extent: Any = None) -> dict | None:
    """A Geometry's ``quality_metrics`` under ``sim``: plane equation, observed hull / area / residual, ``dimensions_m``, ``*_gauge`` and
    ``*_gauge2`` scalars, and the evidence-world ``uncertainty`` block. Scale-state *labels* are left exactly as recorded (adoption moves
    data into the target's gauge; it does not decide that the data became metric). Unknown metric-looking numerics refuse."""
    if not qm or sim.is_identity:
        return qm
    out = dict(qm)
    rigid = sim.is_rigid  # a rigid move changes only plane equations and hulls; lengths/areas/uncertainty are untouched (and never reclassified)
    for key in ("observed_area", "rms_residual", "dimension_m"):
        if key in out and not rigid and not _is_num(out[key]):
            raise _refuse(f"{where}.{key}", f"{key} is declared numeric but holds {type(out[key]).__name__}")
    if "dimensions_m" in out and not rigid and not (isinstance(out["dimensions_m"], (list, tuple)) and all(_is_num(x) for x in out["dimensions_m"])):
        raise _refuse(f"{where}.dimensions_m", "dimensions_m is declared a list of lengths")
    for key in [k for k in out if k.endswith(("_gauge", "_gauge2"))]:
        if not rigid and not _is_num(out[key]):
            raise _refuse(f"{where}.{key}", f"{key} is declared numeric but holds {type(out[key]).__name__}")
    for key in list(out):
        v, here = out[key], f"{where}.{key}"
        if key in _GAUGE_LABEL_KEYS:
            continue
        if rigid and key not in ("plane", "observed_hull"):
            continue
        if key == "plane" and isinstance(v, dict):
            if not (_num3(v.get("normal")) and _is_num(v.get("offset"))):
                raise _refuse(here, "a plane needs a 3-vector normal and a numeric offset")
            n2 = sim.direction(v["normal"])
            out[key] = {**v, "normal": n2, "offset": float(sim.scale * v["offset"] + np.asarray(n2) @ sim.translation)}
            report.note(Kind.DIRECTION)
        elif key == "observed_hull":
            if not (isinstance(v, (list, tuple)) and all(_num3(p) for p in v)):
                raise _refuse(here, "observed_hull is not a list of 3-points")
            out[key] = [sim.point(p) for p in v]
            report.note(Kind.POINTS)
        elif key == "observed_area":
            out[key] = sim.area(v)
            report.note(Kind.AREA)
        elif key in ("rms_residual", "dimension_m") or key.endswith("_gauge"):
            out[key] = sim.length(v)
            report.note(Kind.LENGTH)
        elif key == "dimensions_m":
            out[key] = [sim.length(x) for x in v]
            report.note(Kind.LENGTHS)
        elif key.endswith("_gauge2"):
            out[key] = sim.area(v)
            report.note(Kind.AREA)
        elif key == "uncertainty" and isinstance(v, dict):
            dims = extent
            out[key] = {**v, "position": _unc(v.get("position"), sim, position=True), "dimensions": _unc(v.get("dimensions"), sim, dims),
                        "propagated_from_adoption_scale": sim.scale}
            report.note(Kind.LENGTH)
        elif isinstance(v, dict):
            sub: dict = dict(v)
            transform_properties(sub, sim, up, where=here, report=report)
            out[key] = sub
        elif classify(key) is not None or _is_num(v) or _num3(v):
            tmp = {key: v}
            transform_properties(tmp, sim, up, where=where, report=report)
            out[key] = tmp[key]
    return out


def transform_entity_evidence(custom_properties: dict, sim: Similarity, *, where: str, report: TransformReport) -> None:
    """In place: the evidence block's cached determinations (declared shape) follow the entity's geometry."""
    ev = custom_properties.get("evidence") if isinstance(custom_properties, dict) else None
    if isinstance(ev, dict) and isinstance(ev.get("determinations"), dict) and not sim.is_identity:
        ev["determinations"] = _transform_determinations(ev["determinations"], sim, where, report)


def rebase_up_coordinates(props: dict, sim: Similarity, up: str, *, where: str, report: TransformReport) -> None:
    """Rigid (scale 1) re-framing: only the declared up-axis *coordinates* (``floor_height_m`` ...) change -- by the up translation.
    They used to be left in the old frame whenever the registration translated along up. Refuses when the rotation tilts the up axis."""
    for key in [k for k in props if k in _UP_COORDINATE_KEYS and _is_num(props[k])]:
        if not sim.maps_up_to_up(up):
            raise _refuse(f"{where}.{key}", f"{key} is an up-axis coordinate and the rotation does not preserve the {up.upper()} axis")
        props[key] = sim.length(props[key]) + sim.up_translation(up)
        report.note(Kind.UP_COORDINATE)
