"""Immutable, versioned, citable per-entity adoption provenance records (stdlib + worldgraph.contracts only).

One record answers, for ONE entity of an adopted version: which adoption produced it, from which session and
candidate version, matched to which base entity, under which registration evidence, resolved by whom, on which
parent version. Nothing is defaulted: a registration reference is either a real content-addressed record id or
absent WITH a reason, and "measured" is unrepresentable without a reference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from worldgraph.contracts import CandidateSource, ContractError, EvidenceSource

SCHEMA_VERSION = 1
OPS = ("add", "replace", "keep", "drop")
ACTOR_KINDS = ("user", "system")
MATCH_METHODS = ("id", "spatial", "none")  # the vocabulary of adoption.proposals.entity_matching.EntityMatch
BASES = (*(e.value for e in EvidenceSource), "none")
_RECORD_ID = re.compile(r"^[0-9a-f]{64}$")  # sha256 hex, as produced by adoption.registration.store


class ProvenanceError(ContractError):
    """Invalid or unknown provenance input."""


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _str(v: Any, name: str) -> str:
    if not isinstance(v, str) or not v:
        raise ProvenanceError(f"{name}: expected a non-empty string, got {v!r}")
    return v


def _opt_str(v: Any, name: str) -> str | None:
    return None if v is None else _str(v, name)


def _in(v: Any, allowed: tuple[str, ...], name: str) -> str:
    if v not in allowed:
        raise ProvenanceError(f"{name}: {v!r} is not one of {list(allowed)}")
    return v


def _load(d: Any, name: str, required: set[str], optional: set[str] = frozenset(), *, top: bool = False) -> Mapping:
    if not isinstance(d, Mapping):
        raise ProvenanceError(f"{name}: expected an object, got {type(d).__name__}")
    unknown = set(d) - required - optional - ({"schema_version"} if top else set())
    if unknown:
        raise ProvenanceError(f"{name}: unknown field(s) {sorted(unknown)}")
    missing = required - set(d)
    if missing:
        raise ProvenanceError(f"{name}: missing field(s) {sorted(missing)}")
    if top and d.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ProvenanceError(f"{name}: unsupported schema_version {d['schema_version']!r}")
    return d


@dataclass(frozen=True)
class Match:
    """Which base entity a candidate entity was paired with, and how (mirrors ``EntityMatch``)."""

    candidate_id: str
    base_id: str | None
    method: str
    distance_m: float | None = None
    ambiguous: bool = False

    def __post_init__(self) -> None:
        _str(self.candidate_id, "match.candidate_id")
        _opt_str(self.base_id, "match.base_id")
        _in(self.method, MATCH_METHODS, "match.method")
        if (self.method == "none") != (self.base_id is None):
            raise ProvenanceError("match: base_id is set exactly when method is 'id' or 'spatial'")
        d = self.distance_m
        if d is not None and (isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or d < 0):
            raise ProvenanceError(f"match.distance_m: expected a finite non-negative number, got {d!r}")
        if not isinstance(self.ambiguous, bool):
            raise ProvenanceError("match.ambiguous: expected a bool")

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "base_id": self.base_id, "method": self.method,
                "distance_m": self.distance_m, "ambiguous": self.ambiguous}

    @classmethod
    def from_dict(cls, d: Any) -> Match:
        d = _load(d, "match", {"candidate_id", "base_id", "method"}, {"distance_m", "ambiguous"})
        return cls(d["candidate_id"], d["base_id"], d["method"], d.get("distance_m"), d.get("ambiguous", False))


def _utc(v: Any, name: str) -> str:
    try:
        ts = datetime.fromisoformat(_str(v, name))
    except ValueError:
        raise ProvenanceError(f"{name}: not ISO-8601: {v!r}") from None
    if ts.utcoffset() != timedelta(0):
        raise ProvenanceError(f"{name}: must be an explicit UTC timestamp, got {v!r}")
    return v


@dataclass(frozen=True)
class Resolution:
    """How a conflict on this entity was resolved, and by whom."""

    action: str
    actor_id: str
    actor_kind: str
    timestamp: str  # ISO-8601 UTC

    def __post_init__(self) -> None:
        _str(self.action, "resolution.action")
        _str(self.actor_id, "resolution.actor_id")
        _in(self.actor_kind, ACTOR_KINDS, "resolution.actor_kind")
        _utc(self.timestamp, "resolution.timestamp")

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "actor_id": self.actor_id, "actor_kind": self.actor_kind, "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, d: Any) -> Resolution:
        d = _load(d, "resolution", {"action", "actor_id", "actor_kind", "timestamp"})
        return cls(d["action"], d["actor_id"], d["actor_kind"], d["timestamp"])


@dataclass(frozen=True)
class AdoptionProvenance:
    entity_id: str  # the entity's id IN THE WORLD (the base/target id for a spatial replace)
    adoption_id: str
    source_session_id: str
    candidate_source: CandidateSource
    candidate_version_id: str | None
    base_parent_version_id: str
    new_version_id: str
    op: str
    registration_basis: str  # "measured" | "caller_supplied" | "none"
    match: Match | None = None
    registration_evidence_ref: str | None = None  # content-addressed id from adoption.registration.store
    reason: str | None = None  # why there is no ref; required exactly when the ref is absent
    resolution: Resolution | None = None

    def __post_init__(self) -> None:
        for n in ("entity_id", "adoption_id", "source_session_id", "base_parent_version_id", "new_version_id"):
            _str(getattr(self, n), n)
        _opt_str(self.candidate_version_id, "candidate_version_id")
        if not isinstance(self.candidate_source, CandidateSource):
            raise ProvenanceError(f"candidate_source: expected CandidateSource, got {self.candidate_source!r}")
        _in(self.op, OPS, "op")
        _in(self.registration_basis, BASES, "registration_basis")
        ref = self.registration_evidence_ref
        if ref is None:
            _str(self.reason, "reason (required when registration_evidence_ref is absent)")
            if self.registration_basis == "measured":
                raise ProvenanceError("registration_basis 'measured' requires a registration_evidence_ref")
        else:
            if not isinstance(ref, str) or not _RECORD_ID.match(ref):
                raise ProvenanceError(f"registration_evidence_ref: not a sha256 record id: {ref!r}")
            if self.reason is not None:
                raise ProvenanceError("reason is only for an absent registration_evidence_ref")
            if self.registration_basis == "none":
                raise ProvenanceError("registration_basis 'none' contradicts a registration_evidence_ref")
        if self.match is not None and not isinstance(self.match, Match):
            raise ProvenanceError("match: expected Match")
        if self.resolution is not None and not isinstance(self.resolution, Resolution):
            raise ProvenanceError("resolution: expected Resolution")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "entity_id": self.entity_id,
            "adoption_id": self.adoption_id,
            "source_session_id": self.source_session_id,
            "candidate_source": self.candidate_source.value,
            "candidate_version_id": self.candidate_version_id,
            "base_parent_version_id": self.base_parent_version_id,
            "new_version_id": self.new_version_id,
            "op": self.op,
            "registration_basis": self.registration_basis,
            "match": self.match.to_dict() if self.match else None,
            "registration_evidence_ref": self.registration_evidence_ref,
            "reason": self.reason,
            "resolution": self.resolution.to_dict() if self.resolution else None,
        }

    @classmethod
    def from_dict(cls, d: Any) -> AdoptionProvenance:
        req = {"entity_id", "adoption_id", "source_session_id", "candidate_source", "base_parent_version_id",
               "new_version_id", "op", "registration_basis"}
        d = _load(d, "adoption_provenance", req, {"candidate_version_id", "match", "registration_evidence_ref",
                                                  "reason", "resolution"}, top=True)
        try:
            source = CandidateSource(d["candidate_source"])
        except ValueError:
            raise ProvenanceError(f"candidate_source: invalid value {d['candidate_source']!r}") from None
        return cls(
            entity_id=d["entity_id"], adoption_id=d["adoption_id"], source_session_id=d["source_session_id"],
            candidate_source=source, candidate_version_id=d.get("candidate_version_id"),
            base_parent_version_id=d["base_parent_version_id"], new_version_id=d["new_version_id"], op=d["op"],
            registration_basis=d["registration_basis"],
            match=Match.from_dict(d["match"]) if d.get("match") is not None else None,
            registration_evidence_ref=d.get("registration_evidence_ref"), reason=d.get("reason"),
            resolution=Resolution.from_dict(d["resolution"]) if d.get("resolution") is not None else None,
        )

    def content_hash(self) -> str:
        """sha256 of the canonical JSON: a stable, immutable citation for this record."""
        return hashlib.sha256(canonical_bytes(self.to_dict())).hexdigest()
