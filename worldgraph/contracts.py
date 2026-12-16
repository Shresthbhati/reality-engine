"""Typed, frozen contracts for the adoption / world-graph lane.

Design rules:
  - Every evidence figure carries its provenance. There is deliberately NO default or assumed
    value: a figure is either measured, caller supplied, or unmeasured (value None).
  - ``RegistrationEvidence.confidence()`` reproduces the Decision 027 formula used by
    ``apps/api/routes_adoptions.py`` but returns None (never an invented number) when any figure
    is missing.
  - ``from_dict`` rejects unknown keys, wrong types and bad enum values with ``ContractError``.

Imports stdlib only (see tests/test_import_boundaries.py).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

SCHEMA_VERSION = 1

# Decision 027 section 4 (kept identical to apps/api/routes_adoptions.py).
W_OVERLAP, W_FEATURE, W_SCALE = 0.45, 0.35, 0.20
SCALE_TOLERANCE = 0.02
TIER_HIGH, TIER_MODERATE = 0.85, 0.60


class ContractError(ValueError):
    """Raised for any invalid or unknown contract input."""


class EvidenceSource(str, Enum):
    MEASURED = "measured"
    CALLER_SUPPLIED = "caller_supplied"


class EvidenceStatus(str, Enum):
    ACCEPTED = "accepted"
    REFUSED = "refused"
    UNKNOWN = "unknown"


class CandidateSource(str, Enum):
    CALLER_SUPPLIED = "caller_supplied"
    SESSION_RECONSTRUCTION = "session_reconstruction"


class ProposalStatus(str, Enum):
    PROPOSED = "PROPOSED"
    ADOPTED = "ADOPTED"
    REJECTED = "REJECTED"
    STALE = "STALE"


class RefKind(str, Enum):
    BRANCH = "branch"
    TAG = "tag"
    HEAD = "head"


def _fields(d: Any, name: str, required: set[str], optional: set[str] = frozenset()) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise ContractError(f"{name}: expected an object, got {type(d).__name__}")
    unknown = set(d) - required - optional - {"schema_version"}
    if unknown:
        raise ContractError(f"{name}: unknown field(s) {sorted(unknown)}")
    missing = required - set(d)
    if missing:
        raise ContractError(f"{name}: missing field(s) {sorted(missing)}")
    if d.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ContractError(f"{name}: unsupported schema_version {d['schema_version']!r}")
    return d


def _enum(cls: type[Enum], v: Any, name: str) -> Any:
    try:
        return cls(v)
    except ValueError:
        raise ContractError(f"{name}: invalid value {v!r}; expected one of {[e.value for e in cls]}") from None


def _str(v: Any, name: str, *, empty_ok: bool = False) -> str:
    if not isinstance(v, str) or (not v and not empty_ok):
        raise ContractError(f"{name}: expected a non-empty string, got {v!r}")
    return v


def _str_tuple(v: Any, name: str) -> tuple[str, ...]:
    if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)):
        raise ContractError(f"{name}: expected a list of strings")
    return tuple(_str(x, f"{name}[]") for x in v)


@dataclass(frozen=True)
class RegistrationFigure:
    """One numeric registration figure plus where it came from. value None == not measured."""

    value: float | None = None
    source: EvidenceSource | None = None
    method: str | None = None
    produced_by: str | None = None
    session_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.value is None:
            if self.source is not None:
                raise ContractError("figure: source given without a value")
            return
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise ContractError(f"figure: value must be a finite number, got {self.value!r}")
        if self.source is None:
            raise ContractError("figure: a value requires an explicit source (no default/assumed values)")
        if self.source is EvidenceSource.MEASURED and not (self.method and self.produced_by):
            raise ContractError("figure: a MEASURED figure must carry method and produced_by")

    @property
    def known(self) -> bool:
        return self.value is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source.value if self.source else None,
            "method": self.method,
            "produced_by": self.produced_by,
            "session_ids": list(self.session_ids),
        }

    @classmethod
    def from_dict(cls, d: Any) -> RegistrationFigure:
        d = _fields(d, "figure", {"value"}, {"source", "method", "produced_by", "session_ids"})
        src = d.get("source")
        return cls(
            value=d["value"],
            source=_enum(EvidenceSource, src, "figure.source") if src is not None else None,
            method=d.get("method"),
            produced_by=d.get("produced_by"),
            session_ids=_str_tuple(d.get("session_ids", ()), "figure.session_ids"),
        )


def _figure(d: Any, name: str) -> RegistrationFigure:
    try:
        return RegistrationFigure.from_dict(d)
    except ContractError as exc:
        raise ContractError(f"{name}: {exc}") from None


@dataclass(frozen=True)
class RegistrationEvidence:
    overlap_ratio: RegistrationFigure = field(default_factory=RegistrationFigure)
    feature_inlier_ratio: RegistrationFigure = field(default_factory=RegistrationFigure)
    scale_factor: RegistrationFigure = field(default_factory=RegistrationFigure)
    transform_ref: str | None = None  # id of the persisted transform this evidence justifies
    status: EvidenceStatus = EvidenceStatus.UNKNOWN

    def __post_init__(self) -> None:
        for name in ("overlap_ratio", "feature_inlier_ratio"):
            v = getattr(self, name).value
            if v is not None and not 0.0 <= v <= 1.0:
                raise ContractError(f"{name}: must be within [0, 1], got {v}")
        if self.scale_factor.value is not None and self.scale_factor.value <= 0:
            raise ContractError(f"scale_factor: must be positive, got {self.scale_factor.value}")

    def confidence(self) -> float | None:
        """Decision 027 C_align; None unless ALL three figures have values."""
        o, f, s = self.overlap_ratio.value, self.feature_inlier_ratio.value, self.scale_factor.value
        if o is None or f is None or s is None:
            return None
        scale_score = max(0.0, 1.0 - abs(1.0 - s) / SCALE_TOLERANCE)
        return round(W_OVERLAP * o + W_FEATURE * f + W_SCALE * scale_score, 4)

    def tier(self) -> str:
        c = self.confidence()
        if c is None:
            return "UNKNOWN"
        return "HIGH" if c >= TIER_HIGH else "MODERATE" if c >= TIER_MODERATE else "LOW"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "overlap_ratio": self.overlap_ratio.to_dict(),
            "feature_inlier_ratio": self.feature_inlier_ratio.to_dict(),
            "scale_factor": self.scale_factor.to_dict(),
            "transform_ref": self.transform_ref,
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, d: Any) -> RegistrationEvidence:
        d = _fields(d, "evidence", {"overlap_ratio", "feature_inlier_ratio", "scale_factor", "status"}, {"transform_ref"})
        ref = d.get("transform_ref")
        return cls(
            overlap_ratio=_figure(d["overlap_ratio"], "overlap_ratio"),
            feature_inlier_ratio=_figure(d["feature_inlier_ratio"], "feature_inlier_ratio"),
            scale_factor=_figure(d["scale_factor"], "scale_factor"),
            transform_ref=_str(ref, "transform_ref") if ref is not None else None,
            status=_enum(EvidenceStatus, d["status"], "evidence.status"),
        )


@dataclass(frozen=True)
class ConflictRecord:
    entity_id: str
    kind: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"entity_id": self.entity_id, "kind": self.kind, "detail": self.detail}

    @classmethod
    def from_dict(cls, d: Any) -> ConflictRecord:
        d = _fields(d, "conflict", {"entity_id", "kind"}, {"detail"})
        return cls(_str(d["entity_id"], "entity_id"), _str(d["kind"], "kind"), _str(d.get("detail", ""), "detail", empty_ok=True))


@dataclass(frozen=True)
class ChangeSet:
    matched: tuple[str, ...] = ()
    new: tuple[str, ...] = ()
    updated: tuple[str, ...] = ()
    uncertain: tuple[str, ...] = ()
    conflicting: tuple[ConflictRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "matched": list(self.matched),
            "new": list(self.new),
            "updated": list(self.updated),
            "uncertain": list(self.uncertain),
            "conflicting": [c.to_dict() for c in self.conflicting],
        }

    @classmethod
    def from_dict(cls, d: Any) -> ChangeSet:
        d = _fields(d, "change_set", {"matched", "new", "updated", "uncertain", "conflicting"})
        if not isinstance(d["conflicting"], (list, tuple)):
            raise ContractError("change_set.conflicting: expected a list")
        return cls(
            matched=_str_tuple(d["matched"], "matched"),
            new=_str_tuple(d["new"], "new"),
            updated=_str_tuple(d["updated"], "updated"),
            uncertain=_str_tuple(d["uncertain"], "uncertain"),
            conflicting=tuple(ConflictRecord.from_dict(c) for c in d["conflicting"]),
        )


@dataclass(frozen=True)
class VersionRef:
    name: str
    version_id: str
    kind: RefKind

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "name": self.name, "version_id": self.version_id, "kind": self.kind.value}

    @classmethod
    def from_dict(cls, d: Any) -> VersionRef:
        d = _fields(d, "version_ref", {"name", "version_id", "kind"})
        return cls(_str(d["name"], "name"), _str(d["version_id"], "version_id"), _enum(RefKind, d["kind"], "version_ref.kind"))


def _utc_iso(v: Any) -> str:
    try:
        ts = datetime.fromisoformat(_str(v, "created_at"))
    except ValueError:
        raise ContractError(f"created_at: not ISO-8601: {v!r}") from None
    if ts.utcoffset() != timedelta(0):
        raise ContractError(f"created_at: must be an explicit UTC timestamp, got {v!r}")
    return v


@dataclass(frozen=True)
class ProposalRecord:
    adoption_id: str
    world_id: str
    session_id: str
    parent_version_id: str
    candidate_source: CandidateSource
    candidate_version_id: str | None
    evidence: RegistrationEvidence
    change_set: ChangeSet
    status: ProposalStatus
    created_at: str  # ISO-8601 UTC

    def __post_init__(self) -> None:
        _utc_iso(self.created_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "adoption_id": self.adoption_id,
            "world_id": self.world_id,
            "session_id": self.session_id,
            "parent_version_id": self.parent_version_id,
            "candidate_source": self.candidate_source.value,
            "candidate_version_id": self.candidate_version_id,
            "evidence": self.evidence.to_dict(),
            "change_set": self.change_set.to_dict(),
            "status": self.status.value,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: Any) -> ProposalRecord:
        req = {"adoption_id", "world_id", "session_id", "parent_version_id", "candidate_source", "evidence", "change_set", "status", "created_at"}
        d = _fields(d, "proposal", req, {"candidate_version_id"})
        cand = d.get("candidate_version_id")
        return cls(
            adoption_id=_str(d["adoption_id"], "adoption_id"),
            world_id=_str(d["world_id"], "world_id"),
            session_id=_str(d["session_id"], "session_id"),
            parent_version_id=_str(d["parent_version_id"], "parent_version_id"),
            candidate_source=_enum(CandidateSource, d["candidate_source"], "candidate_source"),
            candidate_version_id=_str(cand, "candidate_version_id") if cand is not None else None,
            evidence=RegistrationEvidence.from_dict(d["evidence"]),
            change_set=ChangeSet.from_dict(d["change_set"]),
            status=_enum(ProposalStatus, d["status"], "proposal.status"),
            created_at=d["created_at"],
        )
