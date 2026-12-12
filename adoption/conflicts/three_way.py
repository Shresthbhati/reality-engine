"""Field-level three-way comparison of one entity: ancestor (or None), ours (HEAD), theirs (candidate).

Entities are duck-typed (``type, name, transform, custom_properties, confidence, provenance``) so production code
never imports ``world_ir``. Compared fields: type, name, transform, confidence, provenance, and every
``custom_properties`` key as its own field (``custom_properties.<key>``).

Per field (``classify``):
* only one side changed versus the ancestor -> take that side;
* both changed to equal values -> ``same`` (nothing to do);
* both changed differently -> ``conflict``;
* no ancestor: any difference is a ``conflict`` (we cannot tell who changed it). ``three_way_entity`` can be told
  to ``trust_theirs`` (ours is untouched by a user and Phase 4 classed the pair matched/updated): differences are
  then taken from theirs, except ``type`` (never trusted) and keys theirs merely lacks (a reconstruction not
  knowing a key is not a deletion; ours is kept).
* ``protect_ours`` (Rule 18, a user-edited ours): nothing is taken from theirs automatically; a theirs-only
  change becomes a conflict that needs an explicit resolution.

Equality tolerances: positions (``transform.position`` and the ``position_m``/``position``/``start_xyz_m`` custom
keys) are equal within ``POSITION_TOL_M`` (0.02 m, the Phase 4 "same place" band). Rotation-like transform keys
(``rot*``, ``quaternion``) are equal when every component differs by at most ``ROTATION_TOL`` in the unit the
transform stores (radians or quaternion components; 1e-3 is about 0.06 degrees). Confidence uses 1e-9.
"""

from __future__ import annotations

import enum
import json
import math
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dc_fields
from typing import Any

POSITION_TOL_M = 0.02
ROTATION_TOL = 1e-3
CONFIDENCE_TOL = 1e-9
FIELDS = ("type", "name", "transform", "custom_properties", "confidence", "provenance")
CP = "custom_properties."
_POSITION_KEYS = ("position_m", "position", "start_xyz_m")


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


#: a field/key that is absent (distinct from a present ``None``)
MISSING = _Missing()


@dataclass(frozen=True)
class FieldConflict:
    field: str
    ancestor: Any
    ours: Any
    theirs: Any


@dataclass(frozen=True)
class EntityMerge:
    #: fields to copy from theirs onto ours
    take: tuple[str, ...]
    conflicts: tuple[FieldConflict, ...]


@dataclass(frozen=True)
class MergeOp:
    """One explicit step of a merge plan.

    kind: ``add`` (copy candidate ``source_id`` into the result under ``target_id``), ``replace`` (copy ``fields`` of
    candidate ``source_id`` onto the existing HEAD entity ``target_id``; the HEAD id is kept), ``keep`` (explicitly
    retain HEAD entity), ``remove`` (delete HEAD entity), ``drop`` (explicitly discard a candidate entity).
    """

    kind: str
    target_id: str
    source_id: str | None = None
    fields: tuple[str, ...] = ()
    origin: str = "auto"  # "auto" | "resolution" | "policy:<name>"
    protected: bool = False


def norm(v: Any) -> Any:
    """Plain, JSON-able form: enums by value, containers recursively."""
    if isinstance(v, enum.Enum):
        return norm(v.value)
    if isinstance(v, dict):
        return {str(k): norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    return v


def to_jsonable(v: Any) -> Any:
    if v is MISSING:
        return "<missing>"
    if is_dataclass(v) and not isinstance(v, type):
        return {f.name: to_jsonable(getattr(v, f.name)) for f in dc_fields(v)}
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    return norm(v)


def dumps(v: Any) -> str:
    """Canonical JSON (sorted keys): equal values give equal bytes."""
    return json.dumps(to_jsonable(v), sort_keys=True, separators=(",", ":"), default=str)


def flatten(entity: Any) -> dict[str, Any]:
    out = {
        "type": norm(entity.type),
        "name": entity.name,
        "transform": norm(entity.transform),
        "confidence": entity.confidence,
        "provenance": norm(entity.provenance),
    }
    for k, v in (entity.custom_properties or {}).items():
        out[CP + str(k)] = norm(v)
    return out


def _pos(p: Any) -> tuple[float, float, float] | None:
    if isinstance(p, dict) and {"x", "y", "z"} <= p.keys():
        return (float(p["x"]), float(p["y"]), float(p["z"]))
    if isinstance(p, (list, tuple)) and len(p) >= 3 and all(isinstance(c, (int, float)) for c in p[:3]):
        return (float(p[0]), float(p[1]), float(p[2]))
    return None


def _pos_eq(x: Any, y: Any) -> bool:
    px, py = _pos(x), _pos(y)
    return math.dist(px, py) <= POSITION_TOL_M if px and py else x == y


def _close(a: Any, b: Any, tol: float) -> bool:
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    return a == b


def _transform_eq(a: Any, b: Any) -> bool:
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return a == b
    for k in a.keys() | b.keys():
        x, y = a.get(k, MISSING), b.get(k, MISSING)
        if k == "position":
            ok = _pos_eq(x, y)
        elif k.startswith("rot") or k == "quaternion":
            ok = _close(x, y, ROTATION_TOL)
        else:
            ok = x == y
        if not ok:
            return False
    return True


def values_equal(field: str, a: Any, b: Any) -> bool:
    if a is MISSING or b is MISSING:
        return a is b
    if field == "transform":
        return _transform_eq(a, b)
    if field == "confidence":
        return a == b if a is None or b is None else abs(a - b) <= CONFIDENCE_TOL
    if field.startswith(CP) and field[len(CP):] in _POSITION_KEYS:
        return _pos_eq(a, b)
    return a == b


def classify(field: str, anc: Any, ours: Any, theirs: Any, has_ancestor: bool) -> str:
    """One of ``unchanged | ours | theirs | same | conflict`` (see module docstring)."""
    if values_equal(field, ours, theirs):
        return "unchanged" if not has_ancestor or values_equal(field, anc, ours) else "same"
    if not has_ancestor:
        return "conflict"
    if values_equal(field, anc, ours):
        return "theirs"
    if values_equal(field, anc, theirs):
        return "ours"
    return "conflict"


def three_way_entity(
    ancestor: Any | None,
    ours: Any,
    theirs: Any,
    *,
    trust_theirs: bool = False,
    protect_ours: bool = False,
) -> EntityMerge:
    has_anc = ancestor is not None
    fa = flatten(ancestor) if has_anc else {}
    fo, ft = flatten(ours), flatten(theirs)
    take: list[str] = []
    conflicts: list[FieldConflict] = []
    for f in sorted(fa.keys() | fo.keys() | ft.keys()):
        a, o, t = fa.get(f, MISSING), fo.get(f, MISSING), ft.get(f, MISSING)
        out = classify(f, a, o, t, has_anc)
        if out == "conflict" and trust_theirs and f != "type":
            out = "ours" if t is MISSING else "theirs"
        if out == "theirs" and protect_ours:
            out = "conflict"
        if out == "theirs":
            take.append(f)
        elif out == "conflict":
            conflicts.append(FieldConflict(f, a if has_anc else MISSING, o, t))
    return EntityMerge(tuple(take), tuple(conflicts))


def entities_equal(a: Any, b: Any) -> bool:
    fa, fb = flatten(a), flatten(b)
    return all(values_equal(f, fa.get(f, MISSING), fb.get(f, MISSING)) for f in fa.keys() | fb.keys())
