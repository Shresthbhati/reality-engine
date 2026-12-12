"""Pure attribution of a merge plan to per-entity ``AdoptionProvenance`` records.

Nothing here imports adoption.* or touches a store: ops, proposals, matches and resolutions are duck-typed
(Protocols), so any Phase-5 plan that exposes the four op attributes can be attributed. Every op yields exactly one
record; entities the plan did not touch yield none; nothing is guessed (a replace/keep/drop that names a candidate
needs that candidate's recorded match, or the call raises).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple, Protocol

from worldgraph.contracts import EvidenceSource, RegistrationEvidence

from .records import OPS, AdoptionProvenance, Match, ProvenanceError, Resolution

CUSTOM_KEY = "adoption_provenance"
DEFAULT_CAP = 16


class PlanOp(Protocol):
    kind: str  # "add" | "replace" | "keep" | "drop"
    target_id: str  # the entity's id in the resulting world
    candidate_id: str | None
    base_id: str | None


class MatchLike(Protocol):  # adoption.proposals.entity_matching.EntityMatch satisfies this
    candidate_id: str
    base_id: str | None
    method: str
    distance_m: float | None
    ambiguous: bool


class ProposalLike(Protocol):  # worldgraph.contracts.ProposalRecord satisfies this
    adoption_id: str
    session_id: str
    parent_version_id: str
    candidate_source: Any
    candidate_version_id: str | None
    evidence: RegistrationEvidence


class ResolutionLike(Protocol):
    action: str
    timestamp: str  # ISO-8601 UTC; actor_id / actor_kind are optional attributes (default: the committing actor)


class Actor(NamedTuple):
    actor_id: str
    actor_kind: str  # "user" | "system"


def registration_basis(evidence: RegistrationEvidence) -> str:
    """Weakest source among the figures that have a value; "none" when no figure was measured or supplied."""
    figures = (evidence.overlap_ratio, evidence.feature_inlier_ratio, evidence.scale_factor)
    sources = {f.source for f in figures if f.value is not None}
    if not sources:
        return "none"
    return EvidenceSource.CALLER_SUPPLIED.value if EvidenceSource.CALLER_SUPPLIED in sources else EvidenceSource.MEASURED.value


def attribute_plan(
    plan_ops: Iterable[PlanOp],
    proposal: ProposalLike,
    evidence_ref: str | None,
    resolutions: Mapping[str, ResolutionLike],
    actor: Actor,
    new_version_id: str,
    *,
    matches: Iterable[MatchLike] | None = None,
) -> list[AdoptionProvenance]:
    """One record per op, in plan order.

    ``evidence_ref`` is the content-addressed id of the stored registration record (registration is pair-level, so
    one ref covers the whole proposal) or None. ``resolutions`` is keyed by candidate id, falling back to target id.
    ``matches`` defaults to ``proposal.matches`` when the proposal carries them.
    """
    basis = registration_basis(proposal.evidence)
    reason = None if evidence_ref else "no stored registration record was supplied for this proposal"
    by_cand = {m.candidate_id: m for m in (matches if matches is not None else getattr(proposal, "matches", ()))}
    seen: set[str] = set()
    out: list[AdoptionProvenance] = []
    for op in plan_ops:
        if op.kind not in OPS:
            raise ProvenanceError(f"op {op.target_id!r}: unknown kind {op.kind!r}")
        if op.target_id in seen:
            raise ProvenanceError(f"plan touches entity {op.target_id!r} more than once")
        seen.add(op.target_id)
        if op.kind == "add":
            if op.candidate_id is None or op.base_id is not None:
                raise ProvenanceError(f"add {op.target_id!r}: needs a candidate and no base entity")
        elif op.base_id != op.target_id:
            raise ProvenanceError(f"{op.kind} {op.target_id!r}: base_id {op.base_id!r} must be the target entity")
        elif op.kind == "replace" and op.candidate_id is None:
            raise ProvenanceError(f"replace {op.target_id!r}: needs a candidate")
        out.append(AdoptionProvenance(
            entity_id=op.target_id, adoption_id=proposal.adoption_id, source_session_id=proposal.session_id,
            candidate_source=proposal.candidate_source, candidate_version_id=proposal.candidate_version_id,
            base_parent_version_id=proposal.parent_version_id, new_version_id=new_version_id, op=op.kind,
            registration_basis=basis, match=_match(op, by_cand), registration_evidence_ref=evidence_ref,
            reason=reason, resolution=_resolution(op, resolutions, actor),
        ))
    return out


def _match(op: PlanOp, by_cand: Mapping[str, MatchLike]) -> Match | None:
    if op.candidate_id is None:
        return None
    m = by_cand.get(op.candidate_id)
    if m is None:
        if op.base_id is not None:
            raise ProvenanceError(f"{op.kind} {op.target_id!r}: no recorded match for candidate {op.candidate_id!r}")
        return Match(op.candidate_id, None, "none")
    if m.base_id is not None and m.base_id != op.base_id:
        raise ProvenanceError(f"{op.kind} {op.target_id!r}: candidate {m.candidate_id!r} was matched to {m.base_id!r}")
    return Match(m.candidate_id, m.base_id, m.method, m.distance_m, bool(m.ambiguous))


def _resolution(op: PlanOp, resolutions: Mapping[str, ResolutionLike], actor: Actor) -> Resolution | None:
    r = resolutions.get(op.candidate_id) if op.candidate_id is not None else None
    if r is None:
        r = resolutions.get(op.target_id)
    if r is None:
        return None
    return Resolution(r.action, getattr(r, "actor_id", None) or actor.actor_id,
                      getattr(r, "actor_kind", None) or actor.actor_kind, r.timestamp)


def stamp_entity(entity: Mapping[str, Any], record: AdoptionProvenance, *, cap: int = DEFAULT_CAP) -> dict[str, Any]:
    """New entity mapping whose ``custom_properties["adoption_provenance"]`` also holds ``record``.

    The list is capped; the oldest records are evicted first and counted in ``evicted_count`` so a trimmed history is
    never mistaken for a short one. Stamping the same record twice is a no-op. The input is not modified.
    """
    if cap < 1:
        raise ProvenanceError("cap must be at least 1")
    if entity.get("id") not in (None, record.entity_id):
        raise ProvenanceError(f"record is for {record.entity_id!r}, entity is {entity.get('id')!r}")
    props = dict(entity.get("custom_properties") or {})
    cur = props.get(CUSTOM_KEY) or {}
    records = list(cur.get("records", ()))
    evicted = int(cur.get("evicted_count", 0))
    d = record.to_dict()
    if d not in records:
        records.append(d)
    if len(records) > cap:
        evicted += len(records) - cap
        records = records[-cap:]
    props[CUSTOM_KEY] = {"records": records, "evicted_count": evicted}
    return {**entity, "custom_properties": props}


def read_stamped(entity: Mapping[str, Any] | None) -> tuple[tuple[AdoptionProvenance, ...], int]:
    """(records, evicted_count) stamped on an entity snapshot; ProvenanceError when a stored record is invalid."""
    cur = ((entity or {}).get("custom_properties") or {}).get(CUSTOM_KEY)
    if not cur:
        return (), 0
    if not isinstance(cur, Mapping) or not isinstance(cur.get("records"), list):
        raise ProvenanceError("custom_properties['adoption_provenance'] is malformed")
    return tuple(AdoptionProvenance.from_dict(r) for r in cur["records"]), int(cur.get("evicted_count", 0))
